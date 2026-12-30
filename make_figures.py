"""Rebuild the README charts from the CSV files in results/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": MUTED, "axes.titleweight": "bold",
})


def read(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(ROOT / "assets" / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paired_bars(labels, a, b, names, title, ylabel, fmt, name, ymax, ref=None):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    width = 0.26
    for offset, values, color, label in ((-0.14, a, BLUE, names[0]), (0.14, b, ORANGE, names[1])):
        xs = [i + offset for i in range(len(labels))]
        ax.bar(xs, values, width, color=color, label=label, zorder=2)
        for x, v in zip(xs, values):
            ax.text(x, v + ymax * 0.012, format(v, fmt), ha="center", va="bottom", fontsize=10)
    if ref:
        ax.axhline(ref[0], color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=3)
        ax.text(len(labels) - 0.36, ref[0], ref[1], va="center", color=MUTED, fontsize=9.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.55, len(labels) - 0.4)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    save(fig, name)


pi = {(r["dataset"], r["model"], r["backend"]): r for r in read("raspberry_pi5.csv")}
keys = [(d, m) for d in ("KITTI", "VisDrone") for m in ("YOLO26n", "YOLOv8n")]
labels = [f"{m}\n{d}" for d, m in keys]
pc = {(r["dataset"], r["model"]): r for r in read("accuracy_pc.csv")}
npu = [pi[(*k, "Hailo-8 NPU")] for k in keys]
arm = [pi[(*k, "ARM CPU")] for k in keys]

paired_bars(labels, [float(r["fps"]) for r in npu], [float(r["fps"]) for r in arm],
            ("Hailo-8 NPU (INT8)", "ARM CPU (FP32)"),
            "Only the NPU reaches real time on the Raspberry Pi 5",
            "Frames per second", ".1f", "speed_raspberry_pi5.png", 65, (25, "Real time:\n25 FPS"))
paired_bars(labels, [float(pc[k]["map50"]) for k in keys], [float(r["map50"]) for r in npu],
            ("PC (FP32)", "Hailo-8 (INT8)"),
            "mAP@50 was 35 to 46% lower on the Hailo-8",
            "mAP@50", ".3f", "accuracy_pc_vs_hailo.png", 1.0)

rows = read("pruning_kitti.csv")
x = [int(r["pruned_pct"]) for r in rows]
fig, ax = plt.subplots(figsize=(8.4, 4.2))
for col, color, label in (("yolo26n_map50", BLUE, "YOLO26n"), ("yolov8n_map50", ORANGE, "YOLOv8n")):
    y = [float(r[col]) for r in rows]
    ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5)
    ax.text(51.5, y[-1], f"{label}  {y[-1]:.3f}", va="center")
ax.set(xlabel="Weights pruned per Conv2d layer (%)", ylabel="mAP@50 (KITTI)", ylim=(0, 1), xlim=(-2, 63))
ax.set_xticks(x)
ax.tick_params(length=0)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_title("YOLOv8n tolerates pruning far better than YOLO26n", loc="left", pad=12)
save(fig, "pruning_kitti.png")
