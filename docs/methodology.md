# Methodology

## Data

| Dataset | Train | Validation | Test | Split |
|---|---|---|---|---|
| KITTI | 5,236 | 1,122 | 1,123 | Own 70/15/15 split, stratified by dominant class, seed 42 |
| VisDrone2019-DET | 6,471 | 548 | 1,610 | Official split |

KITTI has no public labels for its official test set, so its labelled images were split instead. Regions that VisDrone marks as ignored were removed.

## Training

All models started from COCO weights and were trained separately on each dataset.

| Setting | YOLO26n and YOLOv8n | SSDLite |
|---|---|---|
| Input size | 640x640 | 320x320 |
| Maximum epochs | 100 | 100 |
| Early stopping patience | 20 | 20 |
| Batch size | 4 | 4 |
| Optimizer | SGD, lr 0.01, momentum 0.937, weight decay 0.0005 | Same |
| Scheduler | Cosine decay with warm-up | CosineAnnealingLR |
| Mixed precision | Off | Off |
| Seed | 42 | 42 |

## Compilation for the Hailo-8

1. Export to ONNX with opset 11.
2. Parse to HAR with the Hailo Dataflow Compiler 3.33.1.
3. Quantize to INT8 with 1,024 calibration images from the training set and 4 epochs of quantization-aware fine-tuning (lr 1e-4).
4. Compile to HEF for the Hailo-8.

SSDLite was not compiled: its anchor decoding and NMS are fused into the ONNX graph, which the Hailo parser could not translate.

## Measurement

- **Raspberry Pi 5:** test set, after a warm-up period. Latency covers pre-processing, inference and post-processing.
- **ARM CPU:** ONNX Runtime 1.26.0 with four threads.
- **PC speed:** measured with synthetic images, so it is not directly comparable with the Raspberry Pi figures.
- **Accuracy on the Raspberry Pi:** mAP with a minimum confidence of 0.001, to cover the full precision-recall curve.

## Tracking parameters

| Parameter | Value |
|---|---|
| Maximum matching distance | 90 px |
| Frames tolerated without a detection | 20 |
| Votes needed for a stable class | 3, with at least 70% agreement |
| Minimum track age before counting | 5 frames |
| Re-identification window | 175 frames, 50 px radius |
