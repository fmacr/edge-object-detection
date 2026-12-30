import cv2
import numpy as np
import os
import sys
import time
import json
import signal

from picamera2 import Picamera2
from collections import defaultdict, Counter, deque
from datetime import datetime
from scipy.optimize import linear_sum_assignment

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from inference import HailoInference, KITTI_CLASSES, VISDRONE_CLASSES

# ============================================================================
# PRESETS DE MODELOS
# Cada preset define o caminho do .hef e o dicionário de classes correspondente.
# Para adicionar um modelo novo, basta acrescentar uma entrada aqui.
# ============================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(ROOT, "models")

PRESETS = {
    "KITTI": {
        "hef": os.path.join(MODELS_DIR, "yolo26n_kitti.hef"),
        "classes": KITTI_CLASSES,
    },
    "VisDrone": {
        "hef": os.path.join(MODELS_DIR, "yolo26n_visdrone.hef"),
        "classes": VISDRONE_CLASSES,
    },
}

# ============================================================================
# GRUPOS DE COMPATIBILIDADE DE CLASSES PARA MATCHING
# Classes no mesmo grupo podem fazer match entre si no tracker.
# Classes de grupos diferentes nunca fazem match — evita que um peão
# herde o ID de um carro durante oclusão parcial.
# ============================================================================
CLASS_GROUPS = {
    "KITTI": {
        # Grupo 0 — veículos pesados/médios
        0: 0,  # car
        1: 0,  # van
        2: 0,  # truck
        6: 0,  # tram
        7: 0,  # misc
        # Grupo 1 — pessoas
        3: 1,  # pedestrian
        4: 1,  # Person_sitting
        5: 1,  # cyclist
    },
    "VisDrone": {
        # Grupo 0 — veículos pesados/médios
        3: 0,  # car
        4: 0,  # van
        5: 0,  # truck
        8: 0,  # bus
        # Grupo 1 — pessoas
        0: 1,  # pedestrian
        1: 1,  # people
        # Grupo 2 — veículos leves
        2: 2,  # bicycle
        6: 2,  # tricycle
        7: 2,  # awning-tricycle
        9: 2,  # motor
    },
}

COLORS = [
    (0, 255, 255), (255, 0, 255), (128, 255, 0), (0, 128, 255),
    (255, 128, 0), (128, 0, 255)
]

# --- Parâmetros de tracking ---
MAX_MATCH_DISTANCE = 90
MAX_MISSED_FRAMES = 20
MIN_BOX_AREA = 32
MIN_STABLE_VOTES = 3
MIN_STABLE_RATIO = 0.7
MIN_TRACK_AGE = 5

# Re-identificacao por posicao: ressuscita tracks mortos recentemente
# se uma nova detecao aparecer perto do ultimo centro conhecido
REIDENT_MAX_DIST = 50       # distancia maxima (px) para considerar o mesmo objeto
REIDENT_MAX_AGE  = 175      # frames maximos desde a morte para ressuscitar (~3.5s a 50fps)
DEBUG_DRAW_RAW = True

CAM_W, CAM_H = 640, 480
DURATION = 60          # default do trackbar de duracao (segundos); 0 no trackbar = infinito
FPS_OUT = 25.0
CONF_THRESHOLD = 0.15

# ============================================================================
# FASE 1 — JANELA DE SETUP
# Preview ao vivo com trackbars para escolher modelo, brilho e linha.
# ============================================================================

SETUP_WIN = "Setup - configurar antes de gravar"


def nothing(x):
    pass


def run_setup(picam2):
    """
    Mostra preview ao vivo com trackbars. Devolve (preset_name, brightness, line_x_frac, duration)
    quando o utilizador carrega em 'r' (record) ou None se carregar 'q' (sair).
    duration: None = gravar ate Ctrl+C; senao numero de segundos.
    """
    preset_names = list(PRESETS.keys())

    cv2.namedWindow(SETUP_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(SETUP_WIN, CAM_W, CAM_H + 120)

    # Trackbar modelo: índice no preset_names
    cv2.createTrackbar("Modelo", SETUP_WIN, 0, len(preset_names) - 1, nothing)
    # Trackbar brilho: 0-200 -> -1.0..+1.0 (100 = neutro 0.0)
    cv2.createTrackbar("Brilho", SETUP_WIN, 100, 200, nothing)
    # Trackbar posicao da linha: 0-100 (% da largura)
    cv2.createTrackbar("Linha X %", SETUP_WIN, 50, 100, nothing)
    # Trackbar duracao: 0 = infinito (ate Ctrl+C), senao 30..300 s
    cv2.createTrackbar("Duracao s (0=inf)", SETUP_WIN, DURATION, 300, nothing)

    last_brightness = None

    # --- Estado do modo de teste de inferência ---
    test_mode = False          # ligado/desligado pela tecla 't'
    test_model = None          # instância HailoInference (carregada on-demand)
    test_model_preset = None   # nome do preset carregado (para detetar mudança)

    # --- FPS do modo de teste (média móvel) ---
    test_timings = deque(maxlen=30)

    print("=" * 60)
    print("SETUP — ajusta os parametros e carrega 'r' para gravar")
    print("  Modelo    : escolhe entre KITTI / VisDrone")
    print("  Brilho    : 100 = neutro, <100 escurece, >100 clareia")
    print("  Linha X % : posicao horizontal da linha de contagem")
    print("  Duracao   : 0 = grava ate Ctrl+C; senao 30-300 s (valores <30 sao tratados como 30)")
    print("  't' = ligar/desligar TESTE de inferencia ao vivo")
    print("  'r' = iniciar gravacao   |   'q' = sair")
    print("=" * 60)

    while True:
        frame = picam2.capture_array()

        model_idx = cv2.getTrackbarPos("Modelo", SETUP_WIN)
        brightness_raw = cv2.getTrackbarPos("Brilho", SETUP_WIN)
        line_pct = cv2.getTrackbarPos("Linha X %", SETUP_WIN)
        duration_raw = cv2.getTrackbarPos("Duracao s (0=inf)", SETUP_WIN)

        preset_name = preset_names[model_idx]
        brightness = (brightness_raw - 100) / 100.0   # -1.0 .. +1.0

        # Aplicar brilho à câmara apenas quando muda (evita chamadas redundantes)
        if brightness != last_brightness:
            picam2.set_controls({"Brightness": brightness})
            last_brightness = brightness

        disp = frame.copy()
        line_x = int(CAM_W * line_pct / 100)

        # --- Modo de teste: correr inferência e desenhar deteções ---
        if test_mode:
            # (Re)carregar o modelo se mudou o preset ou ainda não há modelo
            if test_model is None or test_model_preset != preset_name:
                if test_model is not None:
                    test_model.close()
                    test_model = None
                preset = PRESETS[preset_name]
                if os.path.exists(preset["hef"]):
                    print(f"[teste] A carregar modelo {preset_name}...")
                    test_model = HailoInference(preset["hef"], classes=preset["classes"],
                                                conf_threshold=CONF_THRESHOLD)
                    test_model_preset = preset_name
                    print("[teste] Modelo carregado.")
                else:
                    print(f"[teste] ERRO: HEF nao encontrado: {preset['hef']}")
                    test_mode = False

            if test_model is not None:
                CLASSES = PRESETS[preset_name]["classes"]
                boxes, scores, class_ids, timing = test_model.run(frame)
                test_timings.append(timing["total_ms"])
                for box, score, cls in zip(boxes, scores, class_ids):
                    x1, y1, x2, y2 = np.array(box).astype(int).tolist()
                    color = COLORS[int(cls) % len(COLORS)]
                    cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(disp, f"{CLASSES[int(cls)]} {score:.2f}",
                                (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        else:
            test_timings.clear()

        cv2.line(disp, (line_x, 0), (line_x, CAM_H), (0, 200, 255), 2)

        # --- FPS no canto superior direito da imagem da camera ---
        if test_mode and test_timings:
            fps_txt = f"FPS: {1000.0 / np.mean(test_timings):.1f}"
        else:
            fps_txt = "FPS: --"
        (tw, th), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        fx = CAM_W - tw - 12
        cv2.putText(disp, fps_txt, (fx, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # --- Painel informativo ABAIXO da imagem (nao sobrepoe a camera) ---
        PANEL_H = 120
        panel = np.zeros((PANEL_H, CAM_W, 3), dtype=np.uint8)
        dur_txt = "infinito (Ctrl+C)" if duration_raw == 0 else f"{max(30, duration_raw)}s"
        test_label = "TESTE: ON" if test_mode else "TESTE: OFF"
        test_color = (0, 255, 0) if test_mode else (120, 120, 120)

        cv2.putText(panel, f"Modelo: {preset_name}  ({len(PRESETS[preset_name]['classes'])} classes)",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(panel, f"Brilho: {brightness:+.2f}   Linha: {line_pct}%   Duracao: {dur_txt}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(panel, test_label,
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.55, test_color, 1)
        cv2.putText(panel, "'t' teste   'r' gravar   'q' sair",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 1)

        # Juntar imagem da camera + painel num unico frame
        combined = np.vstack([disp, panel])
        cv2.imshow(SETUP_WIN, combined)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('t'):
            test_mode = not test_mode
            if not test_mode and test_model is not None:
                # Libertar o modelo ao desligar o teste, para a gravação
                # poder reabrir o device sem conflitos.
                test_model.close()
                test_model = None
                test_model_preset = None
                print("[teste] Modo de teste desligado, modelo libertado.")

        if key == ord('r'):
            # Libertar o modelo de teste antes de gravar (evita conflito no device)
            if test_model is not None:
                test_model.close()
                test_model = None
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)
            # duration_raw == 0 -> infinito (None); senao minimo 30s
            duration = None if duration_raw == 0 else max(30, duration_raw)
            return preset_name, brightness, line_pct / 100.0, duration

        if key == ord('q'):
            if test_model is not None:
                test_model.close()
                test_model = None
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)
            return None


# ============================================================================
# FASE 2 — GRAVAÇÃO (sem janela, máximo desempenho)
# ============================================================================

def get_center(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def get_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def is_class_stable(track, min_votes=MIN_STABLE_VOTES, min_ratio=MIN_STABLE_RATIO):
    total = sum(track["class_votes"].values())
    if total < min_votes:
        return False
    top_votes = track["class_votes"].most_common(1)[0][1]
    return (top_votes / total) >= min_ratio


def compute_stable_cache(tracks):
    return {tid: is_class_stable(t) for tid, t in tracks.items()}


def match_detections_to_tracks(tracks, detections, class_groups):
    track_ids = list(tracks.keys())
    n_tracks = len(track_ids)
    n_dets = len(detections)

    if n_tracks == 0:
        return [], set(range(n_dets))
    if n_dets == 0:
        return [], set()

    centers_tracks = np.array([tracks[tid]["center"] for tid in track_ids], dtype=float)
    centers_dets = np.array([d["center"] for d in detections], dtype=float)
    diff = centers_tracks[:, np.newaxis, :] - centers_dets[np.newaxis, :, :]
    dist_matrix = np.hypot(diff[:, :, 0], diff[:, :, 1])
    dist_matrix[dist_matrix > MAX_MATCH_DISTANCE] = 1e9

    # Penalizar matches entre classes de grupos diferentes
    for i, tid in enumerate(track_ids):
        track_group = class_groups.get(tracks[tid]["stable_cls"], -1)
        for j, det in enumerate(detections):
            det_group = class_groups.get(det["cls"], -2)
            if track_group != det_group:
                dist_matrix[i, j] = 1e9

    row_ind, col_ind = linear_sum_assignment(dist_matrix)

    matched_pairs = []
    unmatched_det_indices = set(range(n_dets))
    for r, c in zip(row_ind, col_ind):
        if dist_matrix[r, c] < 1e9:
            matched_pairs.append((track_ids[r], c))
            unmatched_det_indices.discard(c)

    return matched_pairs, unmatched_det_indices


def run_recording(picam2, preset_name, line_x_frac, duration):
    """duration: None = grava ate Ctrl+C; senao numero de segundos."""
    preset = PRESETS[preset_name]
    hef_path = preset["hef"]
    CLASSES = preset["classes"]
    CLS_GROUPS = CLASS_GROUPS.get(preset_name, {})

    if not os.path.exists(hef_path):
        print(f"ERRO: HEF nao encontrado: {hef_path}")
        return

    results_dir = os.path.join(ROOT, "runs", "live", preset_name.lower())
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = os.path.join(results_dir, f"record_{preset_name.lower()}_{timestamp}.mp4")
    stats_path = os.path.join(results_dir, f"record_{preset_name.lower()}_{timestamp}.json")

    print(f"A carregar modelo {preset_name}: {hef_path}")
    model = HailoInference(hef_path, classes=CLASSES, conf_threshold=CONF_THRESHOLD)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, FPS_OUT, (CAM_W, CAM_H))

    timings_deque = deque(maxlen=30)
    timings_all = []

    start_time = time.time()
    running = {"flag": True}
    frame_idx = 0

    peak_counts = defaultdict(int)
    cross_counts = defaultdict(int)
    cross_lr_counts = defaultdict(int)
    cross_rl_counts = defaultdict(int)

    tracks = {}
    next_track_id = 0
    all_track_stable_class = {}

    # Cemiterio de tracks: guarda tracks mortos para re-identificacao
    # {tid: {"center": (cx,cy), "frame_died": int, "track": dict_completo}}
    graveyard = {}

    def stop_recording(sig=None, frame=None):
        running["flag"] = False

    signal.signal(signal.SIGINT, stop_recording)

    if duration is None:
        print(f"A gravar SEM limite de tempo para {video_path}  (Ctrl+C para parar)")
    else:
        print(f"A gravar {duration}s para {video_path}  (Ctrl+C para parar antes)")

    while running["flag"] and (duration is None or (time.time() - start_time < duration)):
        frame = picam2.capture_array()
        h, w = frame.shape[:2]
        line_x = int(w * line_x_frac)
        frame_idx += 1

        boxes, scores, class_ids, timing = model.run(frame)
        timings_deque.append(timing["total_ms"])
        timings_all.append(timing["total_ms"])

        detections = []
        for box, score, cls in zip(boxes, scores, class_ids):
            box = np.array(box).astype(int)
            x1, y1, x2, y2 = box.tolist()
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            clean_box = np.array([x1, y1, x2, y2], dtype=int)
            area = get_area(clean_box)
            if area < MIN_BOX_AREA:
                continue
            detections.append({
                "box": clean_box, "score": float(score), "cls": int(cls),
                "center": get_center(clean_box), "area": area
            })

        matched_pairs, unmatched_det_indices = match_detections_to_tracks(tracks, detections, CLS_GROUPS)
        matched_tids = set()

        for tid, det_idx in matched_pairs:
            det = detections[det_idx]
            track = tracks[tid]
            track["prev_center"] = track["center"]
            track["center"] = det["center"]
            track["box"] = det["box"]
            track["score"] = det["score"]
            track["area"] = det["area"]
            track["cls"] = det["cls"]
            track["class_votes"][det["cls"]] += 1
            track["stable_cls"] = track["class_votes"].most_common(1)[0][0]
            track["last_seen"] = frame_idx
            track["missed"] = 0
            track["age"] = track.get("age", 0) + 1
            matched_tids.add(tid)
            all_track_stable_class[tid] = track["stable_cls"]

        stable_cache = compute_stable_cache(tracks)

        for tid, det_idx in matched_pairs:
            track = tracks[tid]
            prev_x = track["prev_center"][0]
            curr_x = track["center"][0]
            if not track["counted"] and stable_cache.get(tid, False):
                if prev_x < line_x <= curr_x:
                    cross_counts[track["stable_cls"]] += 1
                    cross_lr_counts[track["stable_cls"]] += 1
                    track["counted"] = True
                    track["direction"] = "LR"
                elif prev_x > line_x >= curr_x:
                    cross_counts[track["stable_cls"]] += 1
                    cross_rl_counts[track["stable_cls"]] += 1
                    track["counted"] = True
                    track["direction"] = "RL"

        for det_idx in unmatched_det_indices:
            det = detections[det_idx]
            cx, cy = det["center"]

            # --- Tentar ressuscitar track do cemiterio ---
            best_tid = None
            best_dist = REIDENT_MAX_DIST

            for dead_tid, entry in graveyard.items():
                if (frame_idx - entry["frame_died"]) > REIDENT_MAX_AGE:
                    continue
                # Só ressuscitar se a classe da deteção for compatível
                # com a classe estavel do track morto
                if det["cls"] != entry["track"]["stable_cls"]:
                    continue
                dx = cx - entry["center"][0]
                dy = cy - entry["center"][1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_tid = dead_tid

            if best_tid is not None:
                # Ressuscitar: restaurar o track com o ID original
                old_track = graveyard.pop(best_tid)["track"]
                old_track["center"] = det["center"]
                old_track["prev_center"] = det["center"]
                old_track["box"] = det["box"]
                old_track["score"] = det["score"]
                old_track["area"] = det["area"]
                old_track["cls"] = det["cls"]
                old_track["class_votes"][det["cls"]] += 1
                old_track["stable_cls"] = old_track["class_votes"].most_common(1)[0][0]
                old_track["last_seen"] = frame_idx
                old_track["missed"] = 0
                old_track["age"] = old_track.get("age", 0) + 1
                tracks[best_tid] = old_track
                all_track_stable_class[best_tid] = old_track["stable_cls"]
            else:
                # Criar track novo
                tracks[next_track_id] = {
                    "id": next_track_id, "cls": det["cls"], "stable_cls": det["cls"],
                    "class_votes": Counter([det["cls"]]), "box": det["box"],
                    "score": det["score"], "area": det["area"], "center": det["center"],
                    "prev_center": det["center"], "last_seen": frame_idx, "missed": 0,
                    "age": 1, "counted": False, "direction": None
                }
                all_track_stable_class[next_track_id] = det["cls"]
                next_track_id += 1

        for tid in list(tracks.keys()):
            if tid not in matched_tids:
                tracks[tid]["missed"] += 1
            if tracks[tid]["missed"] > MAX_MISSED_FRAMES:
                dying_track = tracks[tid]
                dying_center = dying_track["center"]
                dying_cls = dying_track["stable_cls"]

                # Verificar se ja existe no cemiterio um candidato da mesma classe
                # perto das mesmas coordenadas — se sim, manter o mais antigo (ID original)
                already_covered = False
                for entry in graveyard.values():
                    if entry["track"]["stable_cls"] != dying_cls:
                        continue
                    dx = dying_center[0] - entry["center"][0]
                    dy = dying_center[1] - entry["center"][1]
                    if (dx * dx + dy * dy) ** 0.5 < REIDENT_MAX_DIST:
                        already_covered = True
                        break

                if not already_covered:
                    graveyard[tid] = {
                        "center": dying_center,
                        "frame_died": frame_idx,
                        "track": dying_track
                    }
                del tracks[tid]

        # Limpar cemiterio de entradas antigas
        for dead_tid in [t for t, e in graveyard.items()
                         if (frame_idx - e["frame_died"]) > REIDENT_MAX_AGE]:
            del graveyard[dead_tid]

        stable_cache = compute_stable_cache(tracks)

        frame_counts = defaultdict(int)
        for tid, track in tracks.items():
            if track["missed"] == 0 and stable_cache.get(tid, False) and track.get("age", 0) >= MIN_TRACK_AGE:
                frame_counts[track["stable_cls"]] += 1
        for cls_id, count in frame_counts.items():
            if count > peak_counts[cls_id]:
                peak_counts[cls_id] = count

        # --- Desenho ---
        cv2.line(frame, (line_x, 0), (line_x, h), (0, 200, 255), 2)

        if DEBUG_DRAW_RAW:
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                cls = det["cls"]
                color = COLORS[cls % len(COLORS)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                cv2.putText(frame, f"{CLASSES[cls]} {det['score']:.2f}",
                            (x1, max(15, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        for tid, track in tracks.items():
            if track["missed"] > 0:
                continue
            x1, y1, x2, y2 = track["box"]
            cls = track["stable_cls"]
            cx, cy = track["center"]
            px, py = track["prev_center"]
            color = COLORS[cls % len(COLORS)]
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.line(frame, (px, py), (cx, cy), color, 1)
            label = f"ID{tid} {CLASSES[cls]} {track['score']:.2f}"
            if not stable_cache.get(tid, False):
                label += " ?"
            if track["counted"]:
                label += f" {track['direction']}"
            cv2.putText(frame, label, (x1, min(h - 8, y2 + 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        elapsed = time.time() - start_time
        avg_fps = 1000.0 / np.mean(timings_deque) if timings_deque else 0.0
        visible_tracks = sum(1 for t in tracks.values() if t["missed"] == 0)
        stable_visible = sum(1 for tid, t in tracks.items() if t["missed"] == 0 and stable_cache.get(tid, False))

        panel_w, panel_h = 260, 126
        roi = frame[6:6 + panel_h, 6:6 + panel_w]
        black = np.zeros_like(roi)
        frame[6:6 + panel_h, 6:6 + panel_w] = cv2.addWeighted(black, 0.32, roi, 0.68, 0)

        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
        cv2.putText(frame, f"Modelo: {preset_name}", (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"Tempo: {elapsed:.0f}s", (14, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"Det: {len(detections)}", (14, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"Tracks: {visible_tracks}", (130, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"Estaveis: {stable_visible}", (14, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"Count: {sum(cross_counts.values())}", (14, 114),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1)

        out.write(frame)

    # --- Finalização ---
    out.release()
    model.close()

    elapsed = time.time() - start_time
    avg_total_fps = (1000.0 / np.mean(timings_all)) if timings_all else 0.0

    final_unique = defaultdict(set)
    for tid, stable_cls in all_track_stable_class.items():
        final_unique[stable_cls].add(tid)

    stats = {
        "timestamp": datetime.now().isoformat(),
        "model": preset_name,
        "hef": hef_path,
        "video_path": video_path,
        "duration_s": round(elapsed, 1),
        "total_frames": frame_idx,
        "avg_fps": round(avg_total_fps, 2),
        "avg_latency_ms": round(float(np.mean(timings_all)), 2) if timings_all else 0.0,
        "p50_latency_ms": round(float(np.percentile(timings_all, 50)), 2) if timings_all else 0.0,
        "p95_latency_ms": round(float(np.percentile(timings_all, 95)), 2) if timings_all else 0.0,
        "line_x_frac": round(line_x_frac, 3),
        "stable_class_config": {
            "min_votes": MIN_STABLE_VOTES, "min_ratio": MIN_STABLE_RATIO,
            "min_track_age": MIN_TRACK_AGE
        },
        "unique_tracks_named": {CLASSES[k]: len(v) for k, v in final_unique.items()},
        "cross_total_named": {CLASSES[k]: int(v) for k, v in cross_counts.items()},
        "cross_lr_named": {CLASSES[k]: int(v) for k, v in cross_lr_counts.items()},
        "cross_rl_named": {CLASSES[k]: int(v) for k, v in cross_rl_counts.items()},
        "peak_simultaneous_named": {CLASSES[k]: int(v) for k, v in peak_counts.items()}
    }

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nFPS medio: {avg_total_fps:.1f}")
    print(f"Objetos unicos observados: {len(all_track_stable_class)}")
    print(f"Contagem total: {sum(cross_counts.values())}")
    for cls_id, name in CLASSES.items():
        unique_cls = stats["unique_tracks_named"].get(name, 0)
        total_cls = stats["cross_total_named"].get(name, 0)
        peak = stats["peak_simultaneous_named"].get(name, 0)
        if unique_cls > 0 or total_cls > 0 or peak > 0:
            lr = stats["cross_lr_named"].get(name, 0)
            rl = stats["cross_rl_named"].get(name, 0)
            print(f"  {name:16s}: unique {unique_cls:3d} | crossed {total_cls:3d} | LR {lr:3d} | RL {rl:3d} | pico {peak:3d}")

    print(f"Video guardado: {video_path}")
    print(f"Stats guardadas: {stats_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    picam2 = Picamera2()
    picam2.configure(
        picam2.create_preview_configuration(
            main={"size": (CAM_W, CAM_H), "format": "RGB888"}
        )
    )
    picam2.start()
    time.sleep(1)

    try:
        setup_result = run_setup(picam2)
        if setup_result is None:
            print("Cancelado pelo utilizador.")
            return
        preset_name, brightness, line_x_frac, duration = setup_result
        # O brilho escolhido no setup mantém-se aplicado à câmara durante a gravação.
        run_recording(picam2, preset_name, line_x_frac, duration)
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
