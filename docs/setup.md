# Hardware setup

How the Raspberry Pi 5 used in this project is put together and prepared to run the live system.

## Parts

| Part | Used for |
|---|---|
| Raspberry Pi 5, 8 GB | Main board |
| Raspberry Pi AI HAT+, 26 TOPS | Hailo-8 accelerator |
| Raspberry Pi Active Cooler | Cooling during long runs |
| Camera Module 3 | 12 MP camera with autofocus |
| 15-to-22-pin camera cable | Connects the camera to the smaller connector on the Pi 5 |
| 27 W USB-C power supply | Stable power for the board and the accelerator |
| 64 GB microSD card | Operating system, models and recordings |
| Micro-HDMI cable and monitor | Needed for the setup window |

## Assembly

Keep the Raspberry Pi unplugged until the end. Step 2 follows the [official AI HAT+ guide](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html), which has photos.

1. Fit the Active Cooler and plug in its fan. It sits under the HAT, so it goes first.
2. Fit the spacers and the GPIO header, mount the AI HAT+, and connect its ribbon cable to the PCIe port.
3. Connect the camera: the 22-pin end of the cable goes to the Pi and the 15-pin end to the camera.
4. Insert the microSD card, connect the monitor, and plug in the power supply.

## Software

The project ran on 64-bit Raspberry Pi OS with Python 3.13, HailoRT 4.23.0 and ONNX Runtime 1.26.0.

```bash
sudo apt update && sudo apt full-upgrade
sudo apt install hailo-all python3-opencv python3-scipy python3-picamera2
sudo reboot
```

Check that the accelerator and the camera are detected:

```bash
hailortcli fw-control identify
rpicam-hello --list-cameras
```

## Running the live system

1. Compile the models on an x86 PC with the Hailo Dataflow Compiler: see [`compile_hailo.py`](../src/hailo/compile_hailo.py). This step does not run on the Raspberry Pi.
2. Copy the compiled files to a `models/` folder at the root of the repository, named `yolo26n_kitti.hef` and `yolo26n_visdrone.hef`.
3. Start the program:

```bash
python3 src/raspberry_pi/live_counter.py
```

In the setup window, choose the model, brightness, line position and duration. Press `t` to test detection, `r` to record and `q` to quit. The video and its statistics are saved in `runs/live/`.

If the accelerator stops responding, restart its service:

```bash
sudo systemctl restart hailort.service
```
