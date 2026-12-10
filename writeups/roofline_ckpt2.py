"""Roofline figures for writeups/checkpoint-2.md.

  roofline-whole-call-ckpt2.png    SGLang, checkpoint 1 and checkpoint 2, whole call, all six sizes
  roofline-instruction-ckpt2.png   Marlin's, checkpoint 1's and checkpoint 2's GEMMs at M = 1 and 8
  roofline-instruction-boost-ckpt2.png   checkpoint 2's GEMMs at M = 1, 8, 128, 256 at boost clock

Run:  python3 writeups/roofline_ckpt2.py   (needs matplotlib). Reuses the styling and the
checkpoint 1 / Marlin data in roofline.py; checkpoint 2's numbers are copied in below because the
.ncu-rep files are gitignored.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

import roofline as r1  # noqa: E402

SERIES = {"SGLang (Marlin)": r1.SERIES["SGLang (Marlin)"], "checkpoint 1": r1.SERIES["checkpoint 1"],
          "checkpoint 2": r1.SERIES["starter"]}          # 3rd slot of the same validated palette
MARKER = {"SGLang (Marlin)": "s", "checkpoint 1": "o", "checkpoint 2": "D"}

# Nsight Compute --set full, one call, cold L2 (experiments/stream/v3/stream-M{1,8}.ncu-rep):
#   (warp instructions, DRAM bytes read + written, duration us)
KERNELS = dict(r1.KERNELS)
KERNELS["checkpoint 2"] = {
    ("GEMM 1", 1): (11_451_029, 84.744e6 + 1.704e6, 39.040),
    ("GEMM 2", 1): (5_829_158, 28.361e6 + 0.0, 29.152),
    ("GEMM 1", 8): (36_648_246, 255.969e6 + 4.260e6, 101.472),
    ("GEMM 2", 8): (18_573_650, 94.531e6 + 2.712e6, 59.168),
}

# Whole call, judge medians: M -> (SGLang us [job 28550], checkpoint 2 us [job 28550]).
# Local routes / experts and checkpoint 1 times come from roofline.WHOLE (job 26505).
WHOLE2 = {1: (59.5, 26.7), 8: (114.7, 84.0), 16: (151.6, 116.7), 32: (206.9, 169.0),
          128: (537.6, 354.3), 256: (745.5, 490.5)}


def whole_call():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    pts = {k: [] for k in SERIES}
    for M, (routes, experts, _, _, t_ck1) in r1.WHOLE.items():
        t_sgl, t_ck2 = WHOLE2[M]
        nbytes = experts * r1.EXPERT_BYTES + M * r1.HIDDEN * 4 + M * 8 * 8
        flops = routes * r1.FLOPS_PER_ROUTE
        for name, t in (("SGLang (Marlin)", t_sgl), ("checkpoint 1", t_ck1), ("checkpoint 2", t_ck2)):
            pts[name].append((M, flops / nbytes, flops / (t * 1e-6) / 1e12))
    r1.roof(ax, (2, 3000), r1.HBM, r1.TENSOR, "HBM roof 8 TB/s", "BF16 tensor roof 2.25 PFLOP/s", 1e12,
            mem_at=(90, 2.2))
    for name in SERIES:
        p = pts[name]
        ax.plot([a for _, a, _ in p], [y for _, _, y in p], color=SERIES[name], linewidth=2,
                marker=MARKER[name], markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=name, zorder=3)
    for M, a, y in pts["SGLang (Marlin)"]:
        ax.annotate(f"M={M}", (a, y), xytext=(0, -11), textcoords="offset points", color=r1.INK2,
                    fontsize=8, ha="center", va="top")
    ax.set_xlim(2, 3000)
    ax.set_ylim(2, 4000)
    r1.style(ax, "arithmetic intensity  (required FLOP / required byte, judge floor model)",
             "achieved TFLOP/s  (required FLOP / measured time)",
             "Whole call: checkpoint 2 lifts every size toward the HBM roof",
             "B200, one call per point (judge medians, cold L2). Gap below the HBM roof = time / floor.\n"
             "SGLang and checkpoint 2 from the same run (job 28550); checkpoint 1 from job 26505.")
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 300, 1000, 3000]))
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 300, 1000, 3000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=r1.INK)
    fig.tight_layout()
    fig.savefig(r1.OUT / "roofline-whole-call-ckpt2.png")
    print("whole call: M, intensity, TFLOP/s (SGLang, checkpoint 1, checkpoint 2), checkpoint 2 / floor")
    for i, M in enumerate(r1.WHOLE):
        a = pts["checkpoint 2"][i][1]
        roof_tf = min(r1.HBM * a, r1.TENSOR) / 1e12
        print(f"  {M:4d} {a:6.2f}", *(f"{pts[n][i][2]:7.2f}" for n in SERIES), f" {roof_tf / pts['checkpoint 2'][i][2]:.2f}x")


def main():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    peak = r1.SMS * r1.SCHED_PER_SM * r1.NCU_SM_CLOCK
    r1.roof(ax, (0.04, 0.6), r1.NCU_DRAM_BW, peak, "DRAM roof 7.66 TB/s",
            "issue roof: 148 SMs × 4 warp-inst/clk", 1e9, mem_at=(0.045, 1.5))
    pts = {}
    for name in SERIES:
        first = True
        for key, (inst, nbytes, us) in KERNELS[name].items():
            x, y = inst / nbytes, inst / (us * 1e-6) / 1e9
            pts[(name, key)] = (x, y)
            ax.plot([x], [y], linestyle="none", marker=MARKER[name], markersize=9, color=SERIES[name],
                    markeredgecolor="white", markeredgewidth=1.5, label=name if first else None, zorder=3)
            first = False
    for key in KERNELS["checkpoint 2"]:
        (x0, y0), (x1, y1) = pts[("checkpoint 1", key)], pts[("checkpoint 2", key)]
        ax.annotate("", (x1, y1), (x0, y0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=r1.INK2, lw=1, shrinkA=6, shrinkB=6))
        ax.annotate(f"{key[0].replace('GEMM ', 'G')} · M={key[1]}", (x1, y1), xytext=(-9, 0),
                    textcoords="offset points", color=r1.INK2, fontsize=8.5, ha="right", va="center")
    ax.set_xlim(0.04, 0.6)
    ax.set_ylim(100, 1000)
    r1.style(ax, "instruction intensity  (warp instructions / DRAM byte)",
             "warp instructions per second  (G/s)",
             "Checkpoint 2 moves every GEMM left, toward the ridge",
             "Nsight Compute, one call, cold L2, ncu's locked ~1.1 GHz SM clock. G1/G2 = GEMM 1/2.\n"
             "Arrows: checkpoint 1 -> 2. Same bytes, 12-13% fewer instructions at about the same\n"
             "issue rate, so each GEMM's time fell ~10%. At the judge's boost clock the ridge moves right.")
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.3, 0.5]))
    ax.yaxis.set_major_locator(FixedLocator([100, 200, 300, 400, 600, 1000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=r1.INK)
    fig.tight_layout()
    fig.savefig(r1.OUT / "roofline-instruction-ckpt2.png")
    print(f"issue peak {peak / 1e9:.0f} G warp-inst/s, ridge {peak / r1.NCU_DRAM_BW:.3f} inst/B")
    for (name, key), (x, y) in pts.items():
        print(f"  {name:16s} {key[0]} M={key[1]}: {x:.3f} inst/B, {y:.0f} G/s = {100 * y * 1e9 / peak:.0f}% of issue peak")


# Nsight Compute at boost clock (--clock-control none, job 28683, experiments/stream/v3/stream-boost-M*.ncu-rep):
#   (warp instructions, DRAM bytes read + written, duration us, SM clock GHz)
BOOST = {
    ("GEMM 1", 1): (11_461_763, 82.617e6 + 1.213e6, 25.600, 1.874),
    ("GEMM 2", 1): (5_834_232, 28.361e6 + 0.0, 18.400, 1.624),
    ("GEMM 1", 8): (36_677_830, 250.975e6 + 3.448e6, 63.936, 1.815),
    ("GEMM 2", 8): (18_579_274, 94.531e6 + 2.192e6, 37.120, 1.694),
    ("GEMM 1", 128): (134_518_917, 615.887e6 + 4.999e6, 228.544, 1.770),
    ("GEMM 2", 128): (68_175_521, 275.124e6 + 4.641e6, 121.504, 1.707),
    ("GEMM 1", 256): (174_257_449, 654.549e6 + 6.294e6, 304.448, 1.748),
    ("GEMM 2", 256): (87_979_264, 295.202e6 + 6.136e6, 157.024, 1.764),
}
BOOST_CLOCK = 1.75e9   # mean of the eight kernels' SM clocks (1.62-1.87 GHz)


def boost():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    peak = r1.SMS * r1.SCHED_PER_SM * BOOST_CLOCK
    r1.roof(ax, (0.04, 0.6), r1.NCU_DRAM_BW, peak, "DRAM roof 7.66 TB/s",
            "issue roof: 148 SMs × 4 warp-inst/clk at 1.75 GHz", 1e9, mem_at=(0.045, 1.5))
    col = {"GEMM 1": SERIES["checkpoint 2"], "GEMM 2": SERIES["checkpoint 1"]}
    mk = {"GEMM 1": "D", "GEMM 2": "o"}
    seen = set()
    for (g, M), (inst, nbytes, us, _) in BOOST.items():
        x, y = inst / nbytes, inst / (us * 1e-6) / 1e9
        ax.plot([x], [y], linestyle="none", marker=mk[g], markersize=9, color=col[g], markeredgecolor="white",
                markeredgewidth=1.5, label=f"checkpoint 2, {g}" if g not in seen else None, zorder=3)
        seen.add(g)
        dy = 10 if (g, M) in (("GEMM 1", 128), ("GEMM 1", 256), ("GEMM 1", 8)) else -10
        ax.annotate(f"M={M}", (x, y), xytext=(0, dy), textcoords="offset points", color=r1.INK2,
                    fontsize=8, ha="center", va="bottom" if dy > 0 else "top")
    ax.set_xlim(0.04, 0.6)
    ax.set_ylim(100, 1500)
    r1.style(ax, "instruction intensity  (warp instructions / DRAM byte)",
             "warp instructions per second  (G/s)",
             "At the judge's clock: below both roofs at every size",
             "Nsight Compute, one call per size, cold L2, --clock-control none (job 28683).\n"
             "Ridge 0.14 inst/B. Points sit at 31-57% of the issue roof (whole-kernel average) and under the DRAM roof:\n"
             "latency hiding is the gap. Large M also needs about 40-55% fewer instructions per byte.")
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.14, 0.2, 0.3, 0.5]))
    ax.yaxis.set_major_locator(FixedLocator([100, 200, 300, 500, 700, 1000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=r1.INK)
    fig.tight_layout()
    fig.savefig(r1.OUT / "roofline-instruction-boost-ckpt2.png")
    print(f"boost: issue peak {peak / 1e9:.0f} G/s, ridge {peak / r1.NCU_DRAM_BW:.3f} inst/B")
    for (g, M), (inst, nbytes, us, _) in BOOST.items():
        y = inst / (us * 1e-6)
        print(f"  {g} M={M}: {inst / nbytes:.3f} inst/B, {y / 1e9:.0f} G/s = {100 * y / peak:.0f}% of issue roof")


if __name__ == "__main__":
    whole_call()
    main()
    boost()
