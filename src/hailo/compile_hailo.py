"""
compile_hailo.py
================
Compila os 4 modelos novos para HEF (Hailo-8).

Modelos:
  - YOLO26n  × KITTI    → yolo26n_kitti.hef
  - YOLO26n  × VisDrone → yolo26n_visdrone.hef
  - YOLOv8n  × KITTI    → yolov8n_kitti.hef
  - YOLOv8n  × VisDrone → yolov8n_visdrone.hef

Pipeline por modelo:
  1. Tradução ONNX → HAR
  2. Quantização (fine-tuning pós-quantização, 4 épocas)
  3. Layer Noise Analysis (SNR)
  4. Compilação HAR → HEF

Requisitos:
  - Hailo DFC v3.33.1
  - calib_kitti.npy    (1024 imagens KITTI 640x640 float32 0-1)
  - calib_visdrone.npy (1024 imagens VisDrone 640x640 float32 0-1)

Uso:
  CUDA_VISIBLE_DEVICES="0" python compile_hailo.py
  CUDA_VISIBLE_DEVICES="0" python compile_hailo.py --model yolov8n_kitti
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# ===========================================================================
# CONFIGURAÇÃO DOS 4 MODELOS
# ===========================================================================

MODELS = {
    "yolo26n_kitti": {
        "onnx":      "models/yolo26n_kitti.onnx",
        "calib":     "calib_files/calib_kitti_1024.npy",
        "nc":        8,
        "end_nodes": [
            "/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv",
            "/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv",
            "/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv",
            "/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv",
            "/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv",
            "/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv",
        ],
        "hef_out":   "yolo26n_kitti.hef",
    },
    "yolo26n_visdrone": {
        "onnx":      "models/yolo26n_visdrone.onnx",
        "calib":     "calib_files/calib_visdrone_1024.npy",
        "nc":        10,
        "end_nodes": [
            "/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv",
            "/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv",
            "/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv",
            "/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv",
            "/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv",
            "/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv",
        ],
        "hef_out":   "yolo26n_visdrone.hef",
    },
    "yolov8n_kitti": {
        "onnx":      "models/yolov8n_kitti.onnx",
        "calib":     "calib_files/calib_kitti_1024.npy",
        "nc":        8,
        "end_nodes": [
            "/model.22/cv2.0/cv2.0.2/Conv",
            "/model.22/cv3.0/cv3.0.2/Conv",
            "/model.22/cv2.1/cv2.1.2/Conv",
            "/model.22/cv3.1/cv3.1.2/Conv",
            "/model.22/cv2.2/cv2.2.2/Conv",
            "/model.22/cv3.2/cv3.2.2/Conv",
        ],
        "hef_out":   "yolov8n_kitti.hef",
    },
    "yolov8n_visdrone": {
        "onnx":      "models/yolov8n_visdrone.onnx",
        "calib":     "calib_files/calib_visdrone_1024.npy",
        "nc":        10,
        "end_nodes": [
            "/model.22/cv2.0/cv2.0.2/Conv",
            "/model.22/cv3.0/cv3.0.2/Conv",
            "/model.22/cv2.1/cv2.1.2/Conv",
            "/model.22/cv3.1/cv3.1.2/Conv",
            "/model.22/cv2.2/cv2.2.2/Conv",
            "/model.22/cv3.2/cv3.2.2/Conv",
        ],
        "hef_out":   "yolov8n_visdrone.hef",
    },
}

# ===========================================================================
# MODEL SCRIPT DO DFC
# ===========================================================================

MODEL_SCRIPT = """performance_param(compiler_optimization_level=max)
post_quantization_optimization(finetune, policy=enabled, learning_rate=0.0001, epochs=4)
"""

# ===========================================================================
# COMPILAÇÃO
# ===========================================================================

def compile_model(name: str, cfg: dict):
    from hailo_sdk_client import ClientRunner

    print(f"\n{'='*60}")
    print(f"  A compilar: {name}")
    print(f"  ONNX : {cfg['onnx']}")
    print(f"  HEF  : {cfg['hef_out']}")
    print(f"{'='*60}")

    onnx_path  = cfg["onnx"]
    calib_path = cfg["calib"]
    hef_out    = cfg["hef_out"]
    har_path   = hef_out.replace(".hef", "_quantized.har")

    # ── Verificações ──────────────────────────────────────────
    if not Path(onnx_path).exists():
        print(f"[ERRO] ONNX não encontrado: {onnx_path}")
        return False

    if not Path(calib_path).exists():
        print(f"[ERRO] Dados de calibração não encontrados: {calib_path}")
        return False

    # ── Carregar dados de calibração ──────────────────────────
    print(f"\n[1/4] A carregar calibração ({calib_path})...")
    calib_data = np.load(calib_path)
    print(f"  Shape: {calib_data.shape}  dtype: {calib_data.dtype}")
    print(f"  min/max original: {calib_data.min()} / {calib_data.max()}")

    # Converter para [0,1] float32 (mesma normalização usada no treino)
    if calib_data.dtype == np.uint8 or calib_data.max() > 1.0:
        calib_data = (calib_data.astype(np.float32)) / 255.0
        print(f"  Convertido para [0,1] float32: min/max {calib_data.min():.3f} / {calib_data.max():.3f}")

    # ── Tradução ONNX → HAR ───────────────────────────────────
    # Se já existir HAR quantizado, saltar directamente para compilação
    if Path(har_path).exists():
        print(f"\n[2/4] HAR quantizado já existe — a saltar quantização")
        print(f"  → {har_path}")
        runner = ClientRunner(har=har_path, hw_arch="hailo8")
    else:
        print(f"\n[2/4] Tradução ONNX → HAR...")
        runner = ClientRunner(hw_arch="hailo8")
        hn, npz = runner.translate_onnx_model(
            onnx_path,
            name,
            end_node_names=cfg["end_nodes"],
        )
        runner.save_har(hef_out.replace(".hef", ".har"))
        print(f"  → {hef_out.replace('.hef', '.har')}")

        # ── Quantização ───────────────────────────────────────
        print(f"\n[3/4] Quantização (fine-tuning pós-quantização, 4 épocas)...")
        # O DFC requer model script em ficheiro .alls, não string directa
        alls_path = hef_out.replace(".hef", ".alls")
        with open(alls_path, "w") as f:
            f.write(MODEL_SCRIPT)
        runner.load_model_script(alls_path)
        runner.optimize(calib_data)
        runner.save_har(har_path)
        print(f"  → {har_path}")

        # SNR
        try:
            print("\n  SNR por camada de saída:")
            for layer, snr in runner.get_layer_noise_analysis().items():
                print(f"    {layer}: {snr:.2f} dB")
        except Exception as e:
            print(f"  [AVISO] SNR não disponível: {e}")

    # ── Compilação HAR → HEF ──────────────────────────────────
    print(f"\n[4/4] Compilação HAR → HEF...")
    runner.compile()
    with open(hef_out, "wb") as f:
        f.write(runner.hef)
    size_mb = Path(hef_out).stat().st_size / (1024**2)
    print(f"  → {hef_out}  ({size_mb:.1f} MB)")
    print(f"\n✓ {name} compilado com sucesso!")
    return True


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compilação HEF dos 4 modelos"
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["all"] + list(MODELS.keys()),
        help="Modelo a compilar (default: all)"
    )
    args = parser.parse_args()

    models_to_run = (list(MODELS.keys())
                     if args.model == "all"
                     else [args.model])

    print(f"Modelos a compilar: {models_to_run}")

    results = {}
    for name in models_to_run:
        try:
            ok = compile_model(name, MODELS[name])
            results[name] = "✓ OK" if ok else "✗ FALHOU"
        except Exception as e:
            print(f"\n[ERRO] {name}: {e}")
            results[name] = f"✗ ERRO: {e}"

    print("\n" + "="*60)
    print("RESUMO:")
    for name, status in results.items():
        print(f"  {name:<25} {status}")
    print("="*60)


if __name__ == "__main__":
    main()
