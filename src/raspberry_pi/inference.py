import numpy as np
import cv2
import time
from hailo_platform import (
    HEF, VDevice, HailoStreamInterface,
    InferVStreams, ConfigureParams, InputVStreamParams, OutputVStreamParams,
    FormatType
)

# Presets de classes por dataset
KITTI_CLASSES = {
    0: 'car', 1: 'van', 2: 'truck', 3: 'pedestrian',
    4: 'Person_sitting', 5: 'cyclist', 6: 'tram', 7: 'misc'
}

VISDRONE_CLASSES = {
    0: 'pedestrian', 1: 'people', 2: 'bicycle', 3: 'car', 4: 'van',
    5: 'truck', 6: 'tricycle', 7: 'awning-tricycle', 8: 'bus', 9: 'motor'
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(np.clip(-x, -88, 88)))


def letterbox(img, size=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    pad_w = (size - new_w) // 2
    pad_h = (size - new_h) // 2
    padded = np.full((size, size, 3), color, dtype=np.uint8)
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    return padded, scale, pad_w, pad_h


def dfl_decode(reg_tensor, reg_channels=64):
    """
    DFL (Distribution Focal Loss) decoder para YOLOv8.
    reg_tensor: shape (N, reg_channels) onde reg_channels = 16 bins × 4 coords = 64
    Devolve: shape (N, 4) com coordenadas l, t, r, b
    """
    bins = reg_channels // 4  # 16
    # Reshape para (N, 4, bins)
    reg = reg_tensor.reshape(-1, 4, bins)
    # Softmax por bins
    reg_exp = np.exp(reg - reg.max(axis=2, keepdims=True))
    reg_softmax = reg_exp / reg_exp.sum(axis=2, keepdims=True)
    # Dot product com [0, 1, ..., bins-1]
    proj = np.arange(bins, dtype=np.float32)
    coords = (reg_softmax * proj).sum(axis=2)  # (N, 4)
    return coords


class HailoInference:
    def __init__(self, hef_path, classes, conf_threshold=0.25, iou_threshold=0.45):
        """
        classes: dict {id: nome} — define o número de classes do modelo.
                 Usar KITTI_CLASSES ou VISDRONE_CLASSES.

        Suporta automaticamente:
          - YOLO26n: reg_channels=4 (regressão directa l,t,r,b)
          - YOLOv8n: reg_channels=64 (DFL com 16 bins × 4 coords)
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes
        self.num_classes = len(classes)

        self.hef = HEF(hef_path)
        self.target = VDevice()
        configure_params = ConfigureParams.create_from_hef(
            self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_group = self.target.configure(self.hef, configure_params)[0]
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.in_params = InputVStreamParams.make(self.network_group)
        self.out_params = OutputVStreamParams.make(
            self.network_group, format_type=FormatType.FLOAT32
        )

        # Detectar arquitectura automaticamente a partir dos outputs do HEF
        # YOLO26n: reg=4 canais | YOLOv8n: reg=64 canais (DFL)
        self._detect_architecture()

    def _detect_architecture(self):
        """
        Detecta automaticamente se é YOLO26n (reg=4) ou YOLOv8n (reg=64)
        inspeccionando os shapes dos output vstreams do HEF.
        """
        nc = self.num_classes
        out_infos = self.hef.get_output_vstream_infos()

        # Recolher shapes únicos de canais de saída
        channel_depths = set()
        for info in out_infos:
            shape = info.shape  # (H, W, C) ou (C, H, W) dependendo do HailoRT
            # Último elemento é sempre os canais
            channel_depths.add(shape[-1])

        # Se tiver 64 canais → YOLOv8n com DFL
        if 64 in channel_depths:
            self.arch = 'yolov8n'
            self.reg_channels = 64
        else:
            self.arch = 'yolo26n'
            self.reg_channels = 4

        # Construir shape_map para este modelo
        self.shape_map = {
            (1, 80, 80, nc):                  'cls_80',
            (1, 40, 40, nc):                  'cls_40',
            (1, 20, 20, nc):                  'cls_20',
            (1, 80, 80, self.reg_channels):   'reg_80',
            (1, 40, 40, self.reg_channels):   'reg_40',
            (1, 20, 20, self.reg_channels):   'reg_20',
        }

    def preprocess(self, image_bgr):
        img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        padded, scale, pad_w, pad_h = letterbox(img)
        return np.expand_dims(padded, axis=0).astype(np.uint8), scale, pad_w, pad_h

    def infer(self, input_tensor):
        with InferVStreams(self.network_group, self.in_params, self.out_params) as pipeline:
            with self.network_group.activate():
                return pipeline.infer({self.input_info.name: input_tensor})

    def postprocess(self, outputs, orig_shape, scale, pad_w, pad_h):
        tensors = {}
        for val in outputs.values():
            shape = val.shape
            if shape in self.shape_map:
                tensors[self.shape_map[shape]] = val[0]

        oh, ow = orig_shape[:2]
        logit_threshold = -np.log(1.0 / self.conf_threshold - 1.0)
        strides = {'80': 8, '40': 16, '20': 32}

        all_boxes, all_scores, all_class_ids = [], [], []

        for g in ['80', '40', '20']:
            if f'cls_{g}' not in tensors or f'reg_{g}' not in tensors:
                continue

            cls_flat = tensors[f'cls_{g}'].reshape(-1, self.num_classes)
            reg_raw  = tensors[f'reg_{g}'].reshape(-1, self.reg_channels)
            stride   = strides[g]
            grid     = int(g)

            # Filtrar por confiança
            max_logits = cls_flat.max(axis=1)
            class_ids  = cls_flat.argmax(axis=1)
            mask = max_logits > logit_threshold
            if not mask.any():
                continue

            idx    = np.where(mask)[0]
            scores = sigmoid(max_logits[idx])
            cls    = class_ids[idx]
            rows   = idx // grid
            cols   = idx % grid

            # Decoder de regressão: YOLO26n (directo) vs YOLOv8n (DFL)
            if self.arch == 'yolov8n':
                reg_decoded = dfl_decode(reg_raw[idx], self.reg_channels)
            else:
                reg_decoded = reg_raw[idx]  # já são l, t, r, b directos

            l = reg_decoded[:, 0]
            t = reg_decoded[:, 1]
            r = reg_decoded[:, 2]
            b = reg_decoded[:, 3]

            x1 = (cols + 0.5 - l) * stride
            y1 = (rows + 0.5 - t) * stride
            x2 = (cols + 0.5 + r) * stride
            y2 = (rows + 0.5 + b) * stride

            # Reverter letterbox → espaço original
            x1 = np.clip((x1 - pad_w) / scale, 0, ow)
            y1 = np.clip((y1 - pad_h) / scale, 0, oh)
            x2 = np.clip((x2 - pad_w) / scale, 0, ow)
            y2 = np.clip((y2 - pad_h) / scale, 0, oh)

            all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
            all_scores.append(scores)
            all_class_ids.append(cls)

        if not all_boxes:
            return np.array([]), np.array([]), np.array([])

        boxes     = np.concatenate(all_boxes)
        scores    = np.concatenate(all_scores)
        class_ids = np.concatenate(all_class_ids)

        # cv2.dnn.NMSBoxes espera [x, y, largura, altura]
        boxes_xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(), scores.tolist(),
            self.conf_threshold, self.iou_threshold
        )
        if len(indices) == 0:
            return np.array([]), np.array([]), np.array([])

        indices = indices.flatten()
        return boxes[indices], scores[indices], class_ids[indices]

    def run(self, image_bgr):
        t0 = time.perf_counter()
        input_tensor, scale, pad_w, pad_h = self.preprocess(image_bgr)
        t1 = time.perf_counter()
        outputs = self.infer(input_tensor)
        t2 = time.perf_counter()
        boxes, scores, class_ids = self.postprocess(
            outputs, image_bgr.shape, scale, pad_w, pad_h
        )
        t3 = time.perf_counter()

        return boxes, scores, class_ids, {
            'preprocess_ms':  (t1 - t0) * 1000,
            'infer_ms':       (t2 - t1) * 1000,
            'postprocess_ms': (t3 - t2) * 1000,
            'total_ms':       (t3 - t0) * 1000,
        }

    def close(self):
        del self.target
