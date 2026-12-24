"""P01 — plot strided-copy bandwidth (measured vs. a DRAM-only model) from results.csv.

    .venv/bin/python p01-vector-add/plot.py   # writes p01-vector-add/strided.png
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
COPY_GBPS = 175.6  # cudaMemcpy on the GTX 1650, measured by run.py

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MEASURED, MODEL = "#2a78d6", "#eb6834"


def model_gbps(stride: int) -> float:
    # Each column of the m x stride layout re-reads all of `in` from DRAM (L2 is far too small),
    # capped at 16x because DRAM serves L2 in 64-byte blocks; `out` is written once, coalesced.
    useful = 2.0                         # read in + write out, in units of one 268 MB array
    moved = min(stride, 16) + 1.0
    return COPY_GBPS * useful / moved


def main():
    rows = [r for r in csv.DictReader(open(HERE / "results.csv")) if r["version"].startswith("strided_s")]
    strides = [int(r["version"].removeprefix("strided_s")) for r in rows]
    measured = [float(r["gbps_or_tflops"]) for r in rows]
    model = [model_gbps(s) for s in strides]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    x = range(len(strides))
    ax.bar(x, measured, width=0.6, color=MEASURED, label="measured", zorder=2)
    ax.plot(x, model, "o", color=MODEL, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2,
            label="DRAM-only model", zorder=3)
    ax.axhline(COPY_GBPS, color=INK2, linewidth=1, linestyle="--", zorder=1)
    ax.text(len(strides) - 0.6, COPY_GBPS + 3, f"cudaMemcpy {COPY_GBPS} GB/s", ha="right",
            va="bottom", color=INK2, fontsize=8)
    for i, v in enumerate(measured):
        ax.text(i, v + 3, f"{v:.0f}", ha="center", va="bottom", color=INK, fontsize=8)

    ax.set_xticks(list(x), [str(s) for s in strides])
    ax.set_xlabel("stride (elements between neighbouring threads' reads)", color=INK2, fontsize=9)
    ax.set_ylabel("GB/s (useful bytes)", color=INK2, fontsize=9)
    ax.set_ylim(0, 200)
    ax.set_title("Strided copy on GTX 1650: bandwidth vs. stride", color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right", bbox_to_anchor=(1, 0.9))
    fig.tight_layout()
    fig.savefig(HERE / "strided.png", facecolor=SURFACE)
    print("wrote", HERE / "strided.png")


if __name__ == "__main__":
    main()
