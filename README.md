# Real-Time Object Detection on the Edge

**Can lightweight detectors run in real time on a Raspberry Pi 5, and what does it cost in accuracy?**

I trained three detectors on two datasets, compiled the two YOLO models for a Hailo-8 accelerator, benchmarked them, and built a live traffic-counting system on top.

![Live detection and counting on a Raspberry Pi 5](assets/live_demo.jpg)

*Live output on the Raspberry Pi 5: detection, tracking IDs and a virtual counting line, at about 52 FPS.*

> MSc dissertation in Electrical and Computer Engineering, FEUP (University of Porto), 2026. Graded 19/20.
> The work is finished: this repository presents the method, main code and results, and is not maintained.

## Key results

- **Real time on the edge:** 45 to 56 FPS on the Hailo-8 NPU, against 6.5 to 7.7 FPS on the Pi's own CPU (6.6x to 8.4x faster).
- **The cost is accuracy:** mAP@50 on the Hailo-8 was 35 to 46% lower than on the PC, which the dissertation attributes mainly to the INT8 compilation pipeline.
- **It works live:** 52.45 FPS on average with a 20.41 ms p95 latency, across independent camera sessions.
- **Newer is not always better:** YOLO26n, designed for the edge, lost 48% of its mAP@50 at 50% pruning. YOLOv8n lost 11%.

![FPS on the Raspberry Pi 5](assets/speed_raspberry_pi5.png)

![mAP@50 on PC and Hailo-8](assets/accuracy_pc_vs_hailo.png)

## Pipeline

```mermaid
flowchart LR
    A["Training<br/>PyTorch, Ultralytics"] --> B["PC evaluation<br/>GPU and CPU"]
    B --> C["ONNX export<br/>opset 11"]
    C --> D["Hailo compiler<br/>INT8, QAT"]
    D --> E["Raspberry Pi 5<br/>Hailo-8 NPU"]
    C --> F["Raspberry Pi 5<br/>ARM CPU"]
    E --> G["Live system<br/>tracking and counting"]
```

| | |
|---|---|
| **Models** | YOLO26n, YOLOv8n, SSDLite320-MobileNetV3-Large (PC baseline only) |
| **Datasets** | KITTI (street level, 8 classes), VisDrone (aerial, 10 classes) |
| **Edge hardware** | Raspberry Pi 5, Hailo-8 AI HAT+ (26 TOPS), Camera Module 3 |
| **Training hardware** | NVIDIA RTX 2060, Ryzen 7 4800H |
| **Tools** | Python, PyTorch, Ultralytics, ONNX Runtime, Hailo Dataflow Compiler, HailoRT, OpenCV |

## Live tracking and counting

- **Tracking:** detections are matched to existing tracks by centroid distance, using the Hungarian algorithm.
- **Re-identification:** a lost track can be recovered for up to 175 frames within a 50 px radius.
- **Stable classes:** each track votes on its class over time, which removes frame-to-frame flickering.
- **Counting:** an object counts once when it crosses the line, by class and direction, and only after its track is stable.

<img src="assets/setup_gui.png" alt="Setup window with model, brightness, line position and duration controls" width="480">

To build and run it, see the [hardware setup guide](docs/setup.md).

## Accuracy on the test sets (PC)

| Dataset | Model | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|
| KITTI | YOLO26n | 0.837 | 0.594 | 0.840 | 0.765 |
| KITTI | **YOLOv8n** | **0.858** | **0.616** | **0.875** | **0.774** |
| KITTI | SSDLite | 0.454 | 0.216 | 0.672 | 0.607 |
| VisDrone | YOLO26n | 0.277 | 0.154 | 0.391 | **0.304** |
| VisDrone | **YOLOv8n** | **0.279** | **0.157** | **0.394** | 0.302 |
| VisDrone | SSDLite | 0.010 | 0.004 | 0.200 | 0.017 |

Aerial images are much harder: objects are small and dense. SSDLite's fixed 320x320 input could not resolve them.

## Pruning

![mAP@50 against pruning level](assets/pruning_kitti.png)

This was an exploratory study on KITTI, using L1 magnitude pruning on the convolutional layers and up to 30 epochs of fine-tuning after each step. It measures how well each model tolerates sparsity: model size and computation did not change. The deployed models are not pruned.

## Limitations

- YOLOv8n scored much lower on the Pi CPU than on the PC (0.543 against 0.858 on KITTI). The dissertation leaves the cause open for further investigation.
- INT8 is required by the Hailo pipeline, and longer calibration or fine-tuning was not explored.
- The live system was validated only with the KITTI model, in a controlled setting. Night and bad-weather conditions were not tested.

## Repository contents

| Path | Contents |
|---|---|
| [`src/training/train_yolo26n.py`](src/training/train_yolo26n.py) | Training, metrics and PC speed benchmark |
| [`src/hailo/compile_hailo.py`](src/hailo/compile_hailo.py) | ONNX to HEF: parsing, INT8 quantization and compilation |
| [`src/raspberry_pi/inference.py`](src/raspberry_pi/inference.py) | Hailo-8 inference and decoding for YOLO26n and YOLOv8n |
| [`src/raspberry_pi/live_counter.py`](src/raspberry_pi/live_counter.py) | Live detection, tracking and counting |
| [`docs/setup.md`](docs/setup.md) | Parts list, assembly and software for the Raspberry Pi |
| [`docs/methodology.md`](docs/methodology.md) | Data splits, training settings, compilation and measurement protocol |
| [`results/`](results) | Benchmark results as CSV files |
| [`make_figures.py`](make_figures.py) | Rebuilds the charts from the CSV files |

The code is a selection of the main scripts, with paths cleaned up and minor fixes. It may differ from the exact version used for the dissertation. All results come from the dissertation itself. Comments and on-screen text are in Portuguese. Datasets, trained weights and compiled models are not included. The Raspberry Pi scripts also need HailoRT and Picamera2, and compilation needs the Hailo Dataflow Compiler.

Datasets are available from their authors: [KITTI](https://www.cvlibs.net/datasets/kitti/) and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset).

## Author

**Francisco Ribeiro**, [LinkedIn](https://www.linkedin.com/in/francisco-ribeiro3456)

Dissertation: *Aprendizagem Computacional em Tempo Real para Processamento de Imagem: Métodos e Aplicações*.
