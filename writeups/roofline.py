"""Roofline figures for writeups/checkpoint-1.md.

  roofline-whole-call.png   starter, SGLang and checkpoint 1, whole call, all six timed sizes
  roofline-instruction.png  SGLang's Marlin GEMMs vs checkpoint 1's GEMMs (Nsight Compute)

Run:  python3 writeups/roofline.py   (needs matplotlib). The data is copied in below because the
judge JSONs and .ncu-rep files are gitignored; the source of every number is noted.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

OUT = Path(__file__).resolve().parent

# ---- palette (reference instance, light mode; validated: 3 slots, contrast WARN -> direct labels + table)
SERIES = {"checkpoint 1": "#257de0", "SGLang (Marlin)": "#f47230", "starter": "#00b894"}
MARKER = {"checkpoint 1": "o", "SGLang (Marlin)": "s", "starter": "^"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# ---- judge floor model (problem.py)
HIDDEN = INTER = 4096
HBM = 8.0e12
TENSOR = 2.25e15
EXPERT_BYTES = (2 * INTER * HIDDEN // 2 + 2 * INTER * HIDDEN // 16
                + HIDDEN * INTER // 2 + HIDDEN * INTER // 16 + 8)
FLOPS_PER_ROUTE = 2 * (HIDDEN * 2 * INTER + INTER * HIDDEN)

# ---- whole call: per-size medians from the judge (same seeds in both runs)
#   M: (local routes, local experts, starter us [job 24601], SGLang us, checkpoint 1 us [job 26505])
WHOLE = {
    1: (2.0, 2.0, 27699.2, 61.4, 28.7),
    8: (14.0, 9.0, 27842.1, 116.7, 92.2),
    16: (25.0, 12.0, 28127.2, 153.6, 131.1),
    32: (49.0, 17.0, 28116.0, 206.9, 189.4),
    128: (193.0, 29.0, 28356.2, 536.6, 382.8),
    256: (383.5, 31.0, 28997.7, 743.4, 523.3),
}

# ---- per kernel: Nsight Compute --set full, one call, cold L2, ncu-locked clocks
#   (warp instructions, DRAM bytes read + written, duration us)
#   baseline/marlin-M{1,8}.ncu-rep and experiments/stream/v2/stream-M{1,8}.ncu-rep
KERNELS = {
    "SGLang (Marlin)": {
        ("GEMM 1", 1): (14_642_234, 56.739e6 + 0.200e6, 63.232),
        ("GEMM 2", 1): (7_950_918, 28.443e6 + 0.001e6, 50.528),
        ("GEMM 1", 8): (46_338_962, 190.111e6 + 4.850e6, 141.344),
        ("GEMM 2", 8): (23_903_277, 94.669e6 + 3.064e6, 86.496),
    },
    "checkpoint 1": {
        ("GEMM 1", 1): (13_040_026, 84.987e6 + 1.385e6, 43.424),
        ("GEMM 2", 1): (6_640_313, 28.361e6 + 0.0, 32.288),
        ("GEMM 1", 8): (41_951_353, 254.098e6 + 4.484e6, 112.224),
        ("GEMM 2", 8): (21_291_028, 94.536e6 + 2.875e6, 65.856),
    },
}
SMS, SCHED_PER_SM = 148, 4
NCU_SM_CLOCK = 1.1e9                 # measured 0.94-1.16 GHz across these kernels under ncu
NCU_DRAM_BW = 1.92e3 * 3.99e9        # dram__bytes.sum.peak_sustained x DRAM clock = 7.66 TB/s


def style(ax, xlabel, ylabel, title, subtitle):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, which="both")
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=12 + 12 * subtitle.count("\n") + 12)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def roof(ax, xs, mem_bw, peak, mem_label, peak_label, scale, mem_at):
    ridge = peak / mem_bw
    x0, x1 = xs
    ax.plot([x0, ridge, x1], [mem_bw * x0 / scale, peak / scale, peak / scale],
            color=INK2, linewidth=1.5, zorder=1)
    xm, below = mem_at                   # label the memory roof at x = xm, below the line
    ax.text(xm, mem_bw * xm / scale / below, mem_label, color=INK2, fontsize=9, ha="left", va="top")
    ax.text(x1 / 1.15, peak / scale * 1.15, peak_label, color=INK2, fontsize=9, ha="right", va="bottom")
    ax.axvline(ridge, color=GRID, linewidth=1, linestyle=(0, (3, 3)), zorder=0)


def whole_call():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    pts = {k: [] for k in SERIES}
    rows = []
    for M, (routes, experts, t_start, t_sgl, t_ck) in WHOLE.items():
        nbytes = experts * EXPERT_BYTES + M * HIDDEN * 4 + M * 8 * 8
        flops = routes * FLOPS_PER_ROUTE
        ai = flops / nbytes
        for name, t in (("starter", t_start), ("SGLang (Marlin)", t_sgl), ("checkpoint 1", t_ck)):
            pts[name].append((M, ai, flops / (t * 1e-6) / 1e12))
        rows.append((M, ai, flops / max(nbytes / HBM, flops / TENSOR) / 1e12))
    roof(ax, (1, 2000), HBM, TENSOR, "HBM roof 8 TB/s", "BF16 tensor roof 2.25 PFLOP/s", 1e12,
         mem_at=(60, 2.2))
    for name in ("starter", "SGLang (Marlin)", "checkpoint 1"):
        p = pts[name]
        ax.plot([a for _, a, _ in p], [y for _, _, y in p], color=SERIES[name], linewidth=2,
                marker=MARKER[name], markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=name, zorder=3)
        M, a, y = p[-1]
        ax.annotate(name, (a, y), xytext=(10, 0), textcoords="offset points", color=INK,
                    fontsize=9.5, va="center")
    for M, a, y in pts["SGLang (Marlin)"]:
        ax.annotate(f"M={M}", (a, y), xytext=(0, -11), textcoords="offset points", color=INK2,
                    fontsize=8, ha="center", va="top")
    ax.set_xlim(1, 2000)
    ax.set_ylim(3e-3, 6e3)
    style(ax, "arithmetic intensity  (required FLOP / required byte, judge floor model)",
          "achieved TFLOP/s  (required FLOP / measured time)",
          "Whole call: every size is memory-bound",
          "B200, one call per point (judge medians, cold L2). Gap below the HBM roof = time / floor.")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "roofline-whole-call.png")
    return pts


def instruction():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    peak = SMS * SCHED_PER_SM * NCU_SM_CLOCK
    roof(ax, (0.04, 0.6), NCU_DRAM_BW, peak, "DRAM roof 7.66 TB/s",
         "issue roof: 148 SMs × 4 warp-inst/clk", 1e9, mem_at=(0.045, 1.5))
    out = {}
    for name in ("SGLang (Marlin)", "checkpoint 1"):
        first = True
        for (kern, M), (inst, nbytes, us) in KERNELS[name].items():
            x, y = inst / nbytes, inst / (us * 1e-6) / 1e9
            out[(name, kern, M)] = (x, y, 100 * y * 1e9 / peak)
            ax.plot([x], [y], linestyle="none", marker=MARKER[name], markersize=9,
                    color=SERIES[name], markeredgecolor="white", markeredgewidth=1.5,
                    label=name if first else None, zorder=3)
            first = False
            left = name == "checkpoint 1"       # checkpoint labels left, SGLang labels right
            ax.annotate(f"{kern.replace('GEMM ', 'G')} · M={M}", (x, y), xytext=(-9 if left else 9, 0),
                        textcoords="offset points", color=INK2, fontsize=8.5,
                        ha="right" if left else "left", va="center")
    ax.set_xlim(0.04, 0.6)
    ax.set_ylim(100, 1000)
    style(ax, "instruction intensity  (warp instructions / DRAM byte)",
          "warp instructions per second  (G/s)",
          "Per GEMM kernel: both sit right of the ridge",
          "Nsight Compute, one call, cold L2, ~1.1 GHz SM clock. G1/G2 = GEMM 1/2.\nRight of the ridge, the instruction issue rate is the limit, not DRAM.")
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.3, 0.5]))
    ax.yaxis.set_major_locator(FixedLocator([100, 200, 300, 400, 600, 1000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "roofline-instruction.png")
    return out, peak


if __name__ == "__main__":
    pts = whole_call()
    print("whole call: M, intensity, TFLOP/s (starter, SGLang, checkpoint 1)")
    for i, M in enumerate(WHOLE):
        a = pts["checkpoint 1"][i][1]
        print(f"  {M:4d} {a:7.2f}", *(f"{pts[n][i][2]:9.3f}" for n in ("starter", "SGLang (Marlin)", "checkpoint 1")))
    out, peak = instruction()
    print(f"instruction roofline: issue peak {peak / 1e9:.0f} G warp-inst/s, ridge {peak / NCU_DRAM_BW:.3f} inst/B")
    for k, (x, y, pct) in out.items():
        print(f"  {k[0]:16s} {k[1]} M={k[2]}: {x:.3f} inst/B, {y:.0f} G/s = {pct:.0f}% of issue peak")
