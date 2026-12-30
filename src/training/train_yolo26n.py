"""
train_yolo26n.py
================
Script de treino production-ready do YOLO26n (Ultralytics) nos datasets
KITTI e VisDrone, para dissertação de mestrado.

Artefactos gerados por treino:
  - Curvas de loss (treino + validação) por época
  - mAP@50 e mAP@50-95 por época
  - Precision, Recall e F1 por época
  - PR curve e F1 curve finais
  - Confusion matrix (absoluta e normalizada)
  - Labels distribution
  - best.pt e last.pt
  - training_log.txt  (época de early stopping, tempo total, métricas finais)

Artefactos globais:
  - results_summary.csv   (métricas finais de todos os treinos)
  - inference_benchmark.csv (FPS/latência CPU e GPU, tamanho, nparams)
  - training_config.json  (todos os hiperparâmetros)

Hiperparâmetros fixos (dissertação):
  seed=42, epochs=100, patience=20, imgsz=640, batch=4
  SGD lr0=0.01 momentum=0.937 weight_decay=0.0005
  amp=False, pesos pré-treinados COCO (yolo26n.pt oficial)

Requisitos:
  pip install ultralytics torch torchvision numpy pandas
"""

import os
import sys
import json
import time
import random
import logging
import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Ultralytics — importação com supressão do verbose inicial
# ---------------------------------------------------------------------------
from ultralytics import YOLO
from ultralytics.utils import LOGGER as ULT_LOGGER

# ===========================================================================
# CONFIGURAÇÃO GLOBAL
# ===========================================================================

# Hiperparâmetros obrigatórios (dissertação)
HYPERPARAMS = {
    "seed":          42,
    "epochs":        100,
    "patience":      20,          # early stopping sobre mAP@0.5 val
    "imgsz":         640,
    "batch":         4,
    "optimizer":     "SGD",
    "lr0":           0.01,
    "momentum":      0.937,
    "weight_decay":  0.0005,
    "amp":           False,
    "warmup_epochs": 3,           # Ultralytics default
    "cos_lr":        True,        # cosine LR decay
    "plots":         True,
    "save_period":   5,
}

# Pesos base pré-treinados COCO (YOLO26n oficial Ultralytics)
# Download automático na primeira execução (~5 MB)
PRETRAINED_WEIGHTS = "yolo26n.pt"

# Datasets — ajuste os paths ao teu ambiente
DATASETS = {
    "KITTI": {
        "yaml":    "datasets/kitti_split/kitti.yaml",  # split 70/15/15
        "nc":      8,
        "names":   ["car", "van", "truck", "pedestrian",
                    "Person_sitting", "cyclist", "tram", "misc"],
    },
    "VisDrone": {
        "yaml":    "datasets/VisDrone/visdrone.yaml",
        "nc":      10,
        "names":   ["pedestrian", "people", "bicycle", "car", "van",
                    "truck", "tricycle", "awning-tricycle", "bus", "motor"],
    },
}

# Benchmark de inferência
BENCHMARK_WARMUP    = 50     # iterações de warm-up (descartar)
BENCHMARK_ITERS     = 200    # iterações de medição
BENCHMARK_IMGSZ     = 640

# Directório raiz de resultados
RESULTS_ROOT = Path("results")

# ===========================================================================
# UTILITÁRIOS
# ===========================================================================

def setup_logging(log_path: Path) -> logging.Logger:
    """Logger com output simultâneo para ficheiro e stdout."""
    logger = logging.getLogger("train_yolo26n")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # Handler stdout
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    # Handler ficheiro
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def set_seed(seed: int):
    """Reprodutibilidade total."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_run_dir(model_name: str, dataset_name: str) -> Path:
    """Pasta única por combinação modelo/dataset/data."""
    date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir  = RESULTS_ROOT / f"{model_name}_{dataset_name}_{date_str}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def count_parameters(model: YOLO) -> float:
    """Devolve número de parâmetros em milhões."""
    total = sum(p.numel() for p in model.model.parameters())
    return round(total / 1e6, 3)


def model_disk_size_mb(pt_path: Path) -> float:
    """Tamanho do ficheiro .pt em MB."""
    return round(pt_path.stat().st_size / (1024 ** 2), 3)


def save_training_config(run_dir: Path, dataset_name: str):
    """Serializa todos os hiperparâmetros para JSON."""
    cfg = {
        "model":        "YOLO26n",
        "pretrained":   PRETRAINED_WEIGHTS,
        "dataset":      dataset_name,
        "hyperparams":  HYPERPARAMS,
        "framework":    "Ultralytics",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "device":       "cuda" if torch.cuda.is_available() else "cpu",
        "timestamp":    datetime.datetime.now().isoformat(),
    }
    out = run_dir / "training_config.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return out


def extract_per_epoch_metrics(results_dir: Path, logger: logging.Logger) -> pd.DataFrame:
    """
    Lê o results.csv gerado pelo Ultralytics e extrai métricas por época.
    Retorna DataFrame com: epoch, train_loss, val_loss, precision, recall,
                           map50, map50_95, f1
    """
    csv_path = results_dir / "results.csv"
    if not csv_path.exists():
        logger.warning(f"results.csv não encontrado em {results_dir}")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    # Normalizar nomes das colunas (Ultralytics usa espaços à volta)
    df.columns = [c.strip() for c in df.columns]

    # Mapeamento robusto das colunas Ultralytics
    col_map = {
        "epoch":        ["epoch"],
        "train_box":    ["train/box_loss"],
        "train_cls":    ["train/cls_loss"],
        "train_dfl":    ["train/dfl_loss"],
        "val_box":      ["val/box_loss"],
        "val_cls":      ["val/cls_loss"],
        "val_dfl":      ["val/dfl_loss"],
        "precision":    ["metrics/precision(B)"],
        "recall":       ["metrics/recall(B)"],
        "map50":        ["metrics/mAP50(B)"],
        "map50_95":     ["metrics/mAP50-95(B)"],
    }

    out = {}
    for key, candidates in col_map.items():
        for c in candidates:
            if c in df.columns:
                out[key] = df[c].values
                break
        if key not in out:
            logger.debug(f"Coluna '{key}' não encontrada em results.csv")

    if "precision" in out and "recall" in out:
        # F1 = 2 * P * R / (P + R)
        p = out["precision"]
        r = out["recall"]
        out["f1"] = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)

    return pd.DataFrame(out)


def save_epoch_curves(metrics_df: pd.DataFrame, run_dir: Path, logger: logging.Logger):
    """
    Guarda CSVs das curvas por época para posterior plotting na dissertação.
    O Ultralytics já gera os PNGs com plots=True; aqui guardamos os dados raw.
    """
    if metrics_df.empty:
        return

    # Loss curves
    loss_cols = [c for c in ["epoch", "train_box", "train_cls", "train_dfl",
                              "val_box",   "val_cls",   "val_dfl"] if c in metrics_df]
    if loss_cols:
        metrics_df[loss_cols].to_csv(run_dir / "loss_curves.csv", index=False)
        logger.info("  → loss_curves.csv guardado")

    # mAP curves
    map_cols = [c for c in ["epoch", "map50", "map50_95"] if c in metrics_df]
    if map_cols:
        metrics_df[map_cols].to_csv(run_dir / "map_curves.csv", index=False)
        logger.info("  → map_curves.csv guardado")

    # Precision / Recall / F1 curves
    prf_cols = [c for c in ["epoch", "precision", "recall", "f1"] if c in metrics_df]
    if prf_cols:
        metrics_df[prf_cols].to_csv(run_dir / "prf_curves.csv", index=False)
        logger.info("  → prf_curves.csv guardado")


def write_training_log(run_dir: Path, train_result, metrics_df: pd.DataFrame,
                       elapsed_s: float, early_stop_epoch: int,
                       logger: logging.Logger):
    """
    Escreve training_log.txt com:
      - época de early stopping
      - tempo total de treino
      - métricas finais (mAP@50, mAP@50-95, Precision, Recall, F1)
    """
    log_path = run_dir / "training_log.txt"

    # Métricas finais do melhor checkpoint (extraídas do results_dict do Ultralytics)
    try:
        res = train_result.results_dict  # dict com métricas do último val
        final_map50    = res.get("metrics/mAP50(B)",    float("nan"))
        final_map5095  = res.get("metrics/mAP50-95(B)", float("nan"))
        final_prec     = res.get("metrics/precision(B)", float("nan"))
        final_recall   = res.get("metrics/recall(B)",    float("nan"))
    except Exception:
        # Fallback: última linha do DataFrame
        if not metrics_df.empty:
            last = metrics_df.iloc[-1]
            final_map50   = last.get("map50",     float("nan"))
            final_map5095 = last.get("map50_95",  float("nan"))
            final_prec    = last.get("precision", float("nan"))
            final_recall  = last.get("recall",    float("nan"))
        else:
            final_map50 = final_map5095 = final_prec = final_recall = float("nan")

    final_f1 = (2 * final_prec * final_recall / (final_prec + final_recall)
                if (final_prec + final_recall) > 0 else float("nan"))

    h, rem = divmod(int(elapsed_s), 3600)
    m, s   = divmod(rem, 60)

    lines = [
        "=" * 60,
        "YOLO26n — TRAINING LOG",
        f"Timestamp     : {datetime.datetime.now().isoformat()}",
        "=" * 60,
        f"Early stop epoch: {early_stop_epoch}",
        f"Tempo total      : {h:02d}h {m:02d}m {s:02d}s  ({elapsed_s:.1f}s)",
        "-" * 60,
        "MÉTRICAS FINAIS (melhor checkpoint val mAP@0.5):",
        f"  mAP@0.5      : {final_map50:.4f}",
        f"  mAP@0.5:0.95 : {final_map5095:.4f}",
        f"  Precision    : {final_prec:.4f}",
        f"  Recall       : {final_recall:.4f}",
        f"  F1           : {final_f1:.4f}",
        "=" * 60,
    ]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    logger.info("  → training_log.txt guardado")
    return {
        "map50": final_map50,
        "map50_95": final_map5095,
        "precision": final_prec,
        "recall": final_recall,
        "f1": final_f1,
        "early_stop_epoch": early_stop_epoch,
        "train_time_s": round(elapsed_s, 1),
    }


# ===========================================================================
# BENCHMARK DE INFERÊNCIA
# ===========================================================================

def benchmark_inference(model: YOLO, run_dir: Path, logger: logging.Logger) -> dict:
    """
    Mede FPS e latência em CPU e GPU separadamente.
      - 50 iterações de warm-up (descartadas)
      - 200 iterações de medição
      - Reporta: FPS médio, latência média (ms), desvio padrão (ms)
      - Tamanho em disco (best.pt) e número de parâmetros

    Devolve dict com todas as métricas para o CSV final.
    """
    logger.info("── Benchmark de inferência ──────────────────────────────")

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        # Fallback: procurar no diretório de treino Ultralytics
        candidates = list(run_dir.glob("**/best.pt"))
        best_pt    = candidates[0] if candidates else None

    disk_mb  = model_disk_size_mb(best_pt) if best_pt else float("nan")
    n_params = count_parameters(model)

    logger.info(f"  Tamanho best.pt : {disk_mb} MB")
    logger.info(f"  Parâmetros      : {n_params}M")

    # Imagem dummy (batch=1, RGB, 640×640)
    dummy_np  = np.random.randint(0, 256, (BENCHMARK_IMGSZ, BENCHMARK_IMGSZ, 3),
                                   dtype=np.uint8)

    results = {
        "model":   "YOLO26n",
        "disk_mb": disk_mb,
        "params_M": n_params,
    }

    for device_label in ["cpu", "gpu"]:
        if device_label == "gpu" and not torch.cuda.is_available():
            logger.info("  GPU não disponível — a ignorar benchmark GPU")
            results.update({
                "gpu_fps_mean":  float("nan"),
                "gpu_lat_mean_ms": float("nan"),
                "gpu_lat_std_ms":  float("nan"),
            })
            continue

        device_str = "0" if device_label == "gpu" else "cpu"
        logger.info(f"  A carregar modelo em {device_label.upper()}...")

        # Recarregar o modelo no dispositivo correcto
        bench_model = YOLO(best_pt if best_pt else PRETRAINED_WEIGHTS)

        # ── Warm-up ──────────────────────────────────────────────
        logger.info(f"  Warm-up ({BENCHMARK_WARMUP} iter)...")
        for _ in range(BENCHMARK_WARMUP):
            bench_model.predict(
                source=dummy_np,
                device=device_str,
                imgsz=BENCHMARK_IMGSZ,
                verbose=False,
                conf=0.25,
            )

        # ── Sincronização CUDA antes de medir ────────────────────
        if device_label == "gpu":
            torch.cuda.synchronize()

        # ── Medição ──────────────────────────────────────────────
        logger.info(f"  Medição ({BENCHMARK_ITERS} iter)...")
        latencies = []

        for _ in range(BENCHMARK_ITERS):
            if device_label == "gpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            bench_model.predict(
                source=dummy_np,
                device=device_str,
                imgsz=BENCHMARK_IMGSZ,
                verbose=False,
                conf=0.25,
            )

            if device_label == "gpu":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # ms

        lat_arr  = np.array(latencies)
        lat_mean = float(np.mean(lat_arr))
        lat_std  = float(np.std(lat_arr))
        fps_mean = 1000.0 / lat_mean

        logger.info(f"  [{device_label.upper()}] FPS: {fps_mean:.1f} | "
                    f"Latência: {lat_mean:.2f}±{lat_std:.2f} ms")

        results.update({
            f"{device_label}_fps_mean":    round(fps_mean,  2),
            f"{device_label}_lat_mean_ms": round(lat_mean,  3),
            f"{device_label}_lat_std_ms":  round(lat_std,   3),
        })

        # Libertar memória GPU entre os dois benchmarks
        del bench_model
        if device_label == "gpu":
            torch.cuda.empty_cache()

    return results


# ===========================================================================
# TREINO DE UM DATASET
# ===========================================================================

def train_single(dataset_name: str, logger: logging.Logger) -> dict:
    """
    Treina YOLO26n num dataset com os hiperparâmetros da dissertação.
    Devolve dict com métricas finais + benchmark.
    """
    cfg    = DATASETS[dataset_name]
    run_dir = get_run_dir("YOLO26n", dataset_name)

    logger.info("=" * 65)
    logger.info(f"  YOLO26n × {dataset_name}")
    logger.info(f"  Output: {run_dir}")
    logger.info("=" * 65)

    # ── Guardar configuração JSON ─────────────────────────────────
    save_training_config(run_dir, dataset_name)
    logger.info("  → training_config.json guardado")

    # ── Inicializar modelo ────────────────────────────────────────
    set_seed(HYPERPARAMS["seed"])
    model = YOLO(PRETRAINED_WEIGHTS)

    # ── Treino ───────────────────────────────────────────────────
    t_start = time.time()
    logger.info("  A iniciar treino...")

    try:
        train_result = model.train(
            # Dataset
            data      = cfg["yaml"],
            # Dimensão e batch
            imgsz     = HYPERPARAMS["imgsz"],
            batch     = HYPERPARAMS["batch"],
            # Épocas e early stopping
            epochs    = HYPERPARAMS["epochs"],
            patience  = HYPERPARAMS["patience"],
            # Optimizador
            optimizer     = HYPERPARAMS["optimizer"],
            lr0           = HYPERPARAMS["lr0"],
            momentum      = HYPERPARAMS["momentum"],
            weight_decay  = HYPERPARAMS["weight_decay"],
            # Scheduler
            cos_lr        = HYPERPARAMS["cos_lr"],
            warmup_epochs = HYPERPARAMS["warmup_epochs"],
            # Misc
            amp        = HYPERPARAMS["amp"],
            seed       = HYPERPARAMS["seed"],
            plots      = HYPERPARAMS["plots"],
            save_period= HYPERPARAMS["save_period"],
            # Output
            project    = str(run_dir.parent),
            name       = run_dir.name,
            exist_ok   = True,
            # Verbosidade
            verbose    = True,
        )
    except Exception as e:
        logger.error(f"Treino falhou: {e}")
        raise

    elapsed = time.time() - t_start

    # ── Detectar época de early stopping ─────────────────────────
    # O Ultralytics interrompe quando mAP não melhora por `patience` épocas.
    # O número real de épocas treinadas está em train_result.
    try:
        actual_epochs = int(train_result.epoch) + 1   # 0-indexed
    except AttributeError:
        # Fallback: contar checkpoints periódicos
        ckpts = sorted(run_dir.glob("weights/epoch*.pt"))
        actual_epochs = (int(ckpts[-1].stem.replace("epoch", "")) + 1
                         if ckpts else HYPERPARAMS["epochs"])

    logger.info(f"  Épocas treinadas: {actual_epochs} / {HYPERPARAMS['epochs']}")
    logger.info(f"  Tempo total treino: {elapsed:.1f}s")

    # ── Métricas por época ────────────────────────────────────────
    # O Ultralytics guarda results.csv no diretório de output do treino
    # que pode ser o run_dir ou um subdirectório criado automaticamente
    possible_results_dirs = [run_dir] + list(run_dir.glob("*/"))
    metrics_df = pd.DataFrame()
    for d in possible_results_dirs:
        if (d / "results.csv").exists():
            metrics_df = extract_per_epoch_metrics(d, logger)
            # Copiar results.csv para run_dir raiz
            if d != run_dir:
                import shutil
                shutil.copy2(d / "results.csv", run_dir / "results.csv")
            break

    save_epoch_curves(metrics_df, run_dir, logger)

    # ── Log de treino ─────────────────────────────────────────────
    train_metrics = write_training_log(
        run_dir, train_result, metrics_df, elapsed, actual_epochs, logger
    )

    # ── Benchmark de inferência ───────────────────────────────────
    bench = benchmark_inference(model, run_dir, logger)
    bench["dataset"] = dataset_name

    # ── Resultado consolidado ─────────────────────────────────────
    summary = {
        "model":          "YOLO26n",
        "dataset":        dataset_name,
        "run_dir":        str(run_dir),
        **train_metrics,
        "disk_mb":        bench.get("disk_mb"),
        "params_M":       bench.get("params_M"),
        "cpu_fps":        bench.get("cpu_fps_mean"),
        "cpu_lat_ms":     bench.get("cpu_lat_mean_ms"),
        "cpu_lat_std_ms": bench.get("cpu_lat_std_ms"),
        "gpu_fps":        bench.get("gpu_fps_mean"),
        "gpu_lat_ms":     bench.get("gpu_lat_mean_ms"),
        "gpu_lat_std_ms": bench.get("gpu_lat_std_ms"),
    }

    logger.info(f"  Treino {dataset_name} concluído.")
    logger.info(f"  mAP@50={train_metrics['map50']:.4f}  "
                f"mAP@50-95={train_metrics['map50_95']:.4f}")

    return summary, bench


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Treino YOLO26n (KITTI + VisDrone) — dissertação mestrado"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        choices=["KITTI", "VisDrone", "all"],
        default=["all"],
        help="Dataset(s) a treinar. 'all' treina ambos sequencialmente."
    )
    parser.add_argument(
        "--skip-benchmark", action="store_true",
        help="Ignorar benchmark de inferência (útil para debug rápido)."
    )
    args = parser.parse_args()

    datasets_to_run = (list(DATASETS.keys())
                       if "all" in args.datasets else args.datasets)

    # ── Setup global ──────────────────────────────────────────────
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    global_log = RESULTS_ROOT / "train_yolo26n_global.log"
    logger     = setup_logging(global_log)

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║         YOLO26n — Treino dissertação de mestrado         ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info(f"Datasets: {datasets_to_run}")
    logger.info(f"Device  : {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"PyTorch : {torch.__version__}")

    all_summaries  = []
    all_benchmarks = []

    for ds in datasets_to_run:
        try:
            summary, bench = train_single(ds, logger)
            all_summaries.append(summary)
            all_benchmarks.append(bench)
        except Exception as e:
            logger.error(f"Erro no dataset {ds}: {e}", exc_info=True)

    # ── results_summary.csv ───────────────────────────────────────
    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)
        summary_path = RESULTS_ROOT / "results_summary.csv"
        # Append se o ficheiro já existir (para quando se correm os 3 modelos)
        if summary_path.exists():
            existing = pd.read_csv(summary_path)
            summary_df = pd.concat([existing, summary_df], ignore_index=True)
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"\n→ results_summary.csv guardado em {summary_path}")
        logger.info("\n" + summary_df.to_string(index=False))

    # ── inference_benchmark.csv ───────────────────────────────────
    if all_benchmarks and not args.skip_benchmark:
        bench_rows = []
        for b in all_benchmarks:
            bench_rows.append({
                "model":          "YOLO26n",
                "dataset":        b.get("dataset"),
                "disk_mb":        b.get("disk_mb"),
                "params_M":       b.get("params_M"),
                "cpu_fps_mean":   b.get("cpu_fps_mean"),
                "cpu_lat_mean_ms":b.get("cpu_lat_mean_ms"),
                "cpu_lat_std_ms": b.get("cpu_lat_std_ms"),
                "gpu_fps_mean":   b.get("gpu_fps_mean"),
                "gpu_lat_mean_ms":b.get("gpu_lat_mean_ms"),
                "gpu_lat_std_ms": b.get("gpu_lat_std_ms"),
            })
        bench_df   = pd.DataFrame(bench_rows)
        bench_path = RESULTS_ROOT / "inference_benchmark.csv"
        if bench_path.exists():
            existing_b = pd.read_csv(bench_path)
            bench_df   = pd.concat([existing_b, bench_df], ignore_index=True)
        bench_df.to_csv(bench_path, index=False)
        logger.info(f"→ inference_benchmark.csv guardado em {bench_path}")

    logger.info("\n✓ Pipeline YOLO26n concluído.")


if __name__ == "__main__":
    main()
