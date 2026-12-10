"""Reference diagrams (not for the writeup): what checkpoints 1/2 change relative to SGLang.

  1-launch-timeline.png    SGLang's ~12 serial launches vs K1/K2/K3 chained with PDL (M = 8)
  2-pdl-boundary.png       the K1 -> K2 handoff: griddep_launch, early w2 loads, L2 prefetch
  3-cta-pipeline.png       inside one GEMM CTA: producer warp, S-stage ring, consumer warps
  4-bit-layout.png         checkpoint 1 whole nibbles vs checkpoint 2 split sign/magnitude

Run: /tmp/vizenv/bin/python notes/diagrams/make_diagrams.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
INK, INK2, GRID, SURF = "#191919", "#666666", "#d9d9d9", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
WAIT = "#bdbdbd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})


def box(ax, x, y, w, h, color, label="", hatch=None, tc=INK, fs=8.5, alpha=1.0, lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=color, ec=SURF if not lw else INK2, lw=lw or 1.5, hatch=hatch, alpha=alpha))
    if label:
        chip = dict(boxstyle="round,pad=0.15", fc=SURF, ec="none") if hatch else None
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
                color=INK if hatch else tc, bbox=chip)


def arrow(ax, p0, p1, color=INK2, lw=1.1, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))


def title(fig, t, sub):
    fig.text(0.012, 0.975, t, fontsize=13, weight="bold", va="top")
    fig.text(0.012, 0.925, sub, fontsize=9, color=INK2, va="top")


def bare(ax):
    ax.set_axis_off()


# ------------------------------------------------------------------------------------------------
def launch_timeline():
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02)
    title(fig, "1. One MoE call at M = 8: twelve serial launches become three chained ones",
          "Schematic, not to scale. Durations in labels: SGLang from the torch profiler (baseline/profile_M8.json, one call); "
          "checkpoint 2 from Nsight Compute (job 28550,\nlower locked clock, so longer than in the judge). "
          "Judge medians for the whole call: SGLang 114.7 µs, checkpoint 1 92.2 µs, checkpoint 2 84.0 µs.")
    bare(ax)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)

    # SGLang row: (label, width, color)
    ax.text(0.5, 9.35, "SGLang (Marlin W4A16)", fontsize=10.5, weight="bold", va="center")
    y, h = 7.6, 1.2
    small = [("cmp", 2.1), ("launch", 1.7), ("copy", 1.8), ("index", 4.0), ("fill", 1.9), ("elt", 2.2)]
    x = 0.5
    for name, d in small:
        box(ax, x, y, 2.3, h, WAIT, "")
        x += 2.3 + 0.35
    ax.text(0.5, y - 0.35, "6 routing-prep\nelementwise kernels (13.7 µs)", ha="left",
            va="top", fontsize=8, color=INK2)
    box(ax, x, y, 3.2, h, WAIT, "moe\nalign", fs=7.5); x += 3.55
    box(ax, x, y, 1.6, h, WAIT, ""); x += 1.95
    ax.text(x - 2.0 - 1.6 + 1.5, y - 0.35, "align 4.6 µs\n+ fill 1.5 µs", ha="center", va="top", fontsize=8, color=INK2)
    box(ax, x, y, 30, h, BLUE, "Marlin GEMM 1 (w13)   83.3 µs", tc="white"); x += 30.35
    box(ax, x, y, 2.6, h, WAIT, "act", fs=7.5); x += 2.95
    ax.text(x - 1.6, y - 0.35, "SiLU·mul\n2.8 µs", ha="center", va="top", fontsize=8, color=INK2)
    box(ax, x, y, 18, h, ORANGE, "Marlin GEMM 2 (w2)   44.2 µs", tc="white"); x += 18.35
    box(ax, x, y, 3.4, h, WAIT, "norm\n+sum", fs=7.5); x += 3.4
    ax.text(x - 1.7, y - 0.35, "5.5 µs", ha="center", va="top", fontsize=8, color=INK2)
    ax.text(x + 0.6, y + h / 2, "≈ 155 µs of kernels\n+ 11 launch\nboundaries", fontsize=8, color=INK2,
            va="center")
    ax.text(0.5, 6.05, "Each launch starts only after the previous one has fully drained: the GPU idles in the ramp-down / "
            "ramp-up at each of the 11 boundaries, and the\nrouting tables, the w13 output and the SiLU output each make a round "
            "trip through HBM.", fontsize=8.5, color=INK, va="top")

    # checkpoint row
    ax.text(0.5, 4.55, "Checkpoints 1 and 2 (same structure; checkpoint 2 only changes the decode inside K1/K2)",
            fontsize=10.5, weight="bold", va="center")
    yk1, yk2, yk3, hh = 3.35, 2.15, 0.95, 0.95
    lab = dict(fontsize=8.5, va="center", ha="right", color=INK2)
    ax.text(9.2, yk1 + hh / 2, "K1  gemm<W13>", **lab)
    ax.text(9.2, yk2 + hh / 2, "K2  gemm<W2>", **lab)
    ax.text(9.2, yk3 + hh / 2, "K3  finalize", **lab)
    # K1
    box(ax, 9.6, yk1, 2.6, hh, VIOLET, "route", tc="white", fs=7)
    box(ax, 12.2, yk1, 45.5, hh, BLUE, "")
    ax.text(12.2 + 45.5 / 2, yk1 + hh * 0.72, "stream w13 · decode · MMA · SiLU in the epilogue   (101.5 µs ncu)",
            ha="center", va="center", fontsize=8.5, color="white")
    # L2 prefetch of w2: issued by each CTA's producer warp once its own w13 copies are all issued,
    # while that CTA's consumers are still computing their last stages -> overlaps K1's tail.
    box(ax, 37.5, yk1 + 0.06, 19.6, hh * 0.42, AQUA, "producer warps: L2 prefetch of w2",
        fs=7, tc=INK)
    # K2
    box(ax, 44.6, yk2, 2.6, hh, VIOLET, "route", tc="white", fs=7)
    box(ax, 47.2, yk2, 6.0, hh, ORANGE, "early w2\nloads", tc="white", fs=7.5, hatch="////")
    box(ax, 53.2, yk2, 4.5, hh, WAIT, "wait", fs=7.5)
    box(ax, 57.7, yk2, 25, hh, ORANGE, "stream w2 · decode · MMA   (59.2 µs ncu)", tc="white")
    # K3
    box(ax, 76.4, yk3, 4.0, hh, AQUA, "load\nnorm_w", tc="white", fs=7)
    box(ax, 80.4, yk3, 2.3, hh, WAIT, "wait", fs=6.5)
    box(ax, 82.7, yk3, 6.5, hh, YELLOW, "weighted sum\n(8.9 µs ncu)", fs=7.5)
    # PDL arrows
    arrow(ax, (10.4, yk1), (44.6, yk2 + hh * 0.6), color=INK2, rad=0, ls="--")
    ax.text(15, 2.3, "griddep_launch() is the first thing K1 does,\nso K2's CTAs may start as soon as SM space frees up",
            fontsize=8, color=INK2, va="center")  # noqa
    ax.plot([57.7, 57.7], [yk2 - 0.15, yk1 + hh + 0.15], color=INK, lw=1, ls=":")
    ax.text(58.1, yk1 + hh / 2, "K1 grid done →\nK2's griddep_wait\nreturns", fontsize=7.5, color=INK, va="center")
    arrow(ax, (58, yk2), (76.6, yk3 + hh * 0.6), color=INK2, rad=0.15, ls="--")
    ax.plot([82.7, 82.7], [yk3 - 0.15, yk2 + hh + 0.15], color=INK, lw=1, ls=":")

    notes = ("What disappeared:  routing prep + moe_align → every GEMM CTA builds the routing table itself from topk_ids "
             "(violet);   act_and_mul → fused into K1's epilogue;\n"
             "three launches remain, and PDL overlaps each one's start-up with the previous one's tail.  "
             "Hatched = weight loads issued before the data dependency is satisfied.")
    ax.text(0.5, 0.55, notes, fontsize=8.5, va="top", color=INK)
    fig.savefig(OUT / "1-launch-timeline.png")


# ------------------------------------------------------------------------------------------------
def pdl_boundary():
    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02)
    title(fig, "2. The K1 → K2 boundary: keep HBM busy while K1 drains",
          "Schematic of one SM over time (not to scale). K1 calls griddep_launch() at its start; K2 calls griddep_wait() "
          "before reading anything K1 wrote.\nIn SGLang, the same boundary is a full drain: GEMM 1 ends, act_and_mul runs, "
          "then GEMM 2 starts loading weights from HBM cold.")
    bare(ax)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    lanes = [("HBM traffic", 8.3), ("K1 producer warp", 6.9), ("K1 consumer warps", 5.7),
             ("K2 producer warp", 4.1), ("K2 consumer warps", 2.9)]
    h = 0.85
    for name, y in lanes:
        ax.text(15.5, y + h / 2, name, ha="right", va="center", fontsize=9, color=INK)
        ax.plot([16, 99], [y - 0.12, y - 0.12], color=GRID, lw=0.8)
    yH, yP1, yC1, yP2, yC2 = (y for _, y in lanes)

    # K1
    box(ax, 16, yP1, 30, h, BLUE, "cp.async.bulk w13 chunks, S stages ahead", tc="white")
    box(ax, 46, yP1, 11, h, AQUA, "prefetch.L2 of w2\n(first experts K2 reads)", tc="white", fs=7.5)
    ax.text(57.5, yP1 + h / 2, "exit", fontsize=8, va="center", color=INK2)
    box(ax, 18, yC1, 40, h, BLUE, "decode + MMA on stage i while stages i+1 … i+S land", tc="white", alpha=0.75)
    box(ax, 58, yC1, 4, h, YELLOW, "SiLU\nstore a", fs=7)
    # K2 on an SM freed by a retired K1 CTA (MINB=2: two CTAs per SM, so K2 can share the SM)
    box(ax, 44, yP2, 3, h, VIOLET, "init +\nroute", tc="white", fs=7)
    box(ax, 47, yP2, 9, h, ORANGE, "w2 weights for\nstages 0…S-1", tc="white", fs=7.5, hatch="////")
    box(ax, 56, yP2, 6.5, h, WAIT, "griddep_wait", fs=7.5)
    box(ax, 62.5, yP2, 4.5, h, MAGENTA, "rows\nof a", fs=7.5)
    box(ax, 67, yP2, 32, h, ORANGE, "stream the rest of w2 (+ rows of a)", tc="white")
    box(ax, 44, yC2, 22.5, h, WAIT, "consumers wait on full_bar (need the activation rows)", fs=7.5)
    box(ax, 66.5, yC2, 32.5, h, ORANGE, "decode + MMA", tc="white", alpha=0.75)

    # HBM lane
    box(ax, 16, yH, 30, h, BLUE, "w13 stream", tc="white")
    box(ax, 46, yH + h * 0.5, 11, h * 0.5, AQUA, "w2 → L2 (prefetch)", tc="white", fs=7.5)
    box(ax, 46, yH, 11, h * 0.5, ORANGE, "w2 → K2 smem", hatch="////", fs=7)
    box(ax, 57, yH, 10, h, WAIT, "ramp-down:\nlittle traffic", fs=7.5)
    box(ax, 67, yH, 32, h, ORANGE, "w2 stream (first experts hit in L2)", tc="white")

    ax.plot([62.3, 62.3], [yC2 + h + 0.1, yC1 + h + 0.6], color=INK, lw=1, ls=":")
    ax.text(62.6, yC1 + h + 0.45, "last K1 CTA finished,\nits writes visible", fontsize=8, va="center")
    ax.plot([18.2], [yC1 - 0.05], marker="v", color=INK, ms=6)
    arrow(ax, (18.6, yC1 - 0.2), (43.8, yP2 + h), rad=0, ls="--")
    ax.text(17, 4.3, "griddep_launch(): K2 may launch now;\nits CTAs land as soon as an SM has room",
            fontsize=8, color=INK2, va="center")


    ax.text(1, 1.85, "Why this is safe:", fontsize=9, weight="bold", va="top")
    ax.text(1, 1.4,
            "• w2 does not depend on K1, so K2 may copy its first S weight chunks into shared memory before griddep_wait(); "
            "only the activation rows (a) have to wait.\n"
            "• The prefetch has no consumer-side effect: it only warms L2 with the w2 lines K2 reads first (same expert order), "
            "capped so it does not evict K1's own working set.\n"
            "• K3 does the same in miniature: it loads norm_w before its griddep_wait(), then reads y.   "
            "Measured effect (CUDA-core prototype): ~2 µs at M = 1, nothing at large M.",
            fontsize=8.3, va="top", color=INK, linespacing=1.5)
    fig.savefig(OUT / "2-pdl-boundary.png")


# ------------------------------------------------------------------------------------------------
def cta_pipeline():
    fig, ax = plt.subplots(figsize=(13, 7.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02)
    title(fig, "3. Inside one GEMM CTA: layering loads so HBM never waits on the math",
          "One producer warp + 8 consumer warps (288 threads), S-stage ring in shared memory. "
          "Variants (routes per group 8·NT, S, CTAs/SM): (8, 5, 2), (16, 3, 2), (32, 4, 1).")
    bare(ax)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 12)

    # top: structure
    box(ax, 1, 8.2, 10, 2.4, WAIT, "HBM\n\nrepacked w:\none 9 KB chunk =\n32 rows × 512 k", fs=8)
    box(ax, 15, 8.8, 15, 1.4, VIOLET, "producer warp", tc="white", fs=9.5)
    ax.text(22.5, 8.6, "lane 0: one 9 KB cp.async.bulk\nlane r: 1 KB row of route r\n(no registers, ~no issue slots)",
            ha="center", va="top", fontsize=7.8, color=INK2)
    arrow(ax, (11, 9.5), (15, 9.5))
    # ring
    x0, w, gap = 35, 7.6, 0.8
    states = [("consumed\nnow", ORANGE, "white", None), ("landed", BLUE, "white", None), ("landed", BLUE, "white", None),
              ("in flight", BLUE, "white", "////"), ("in flight", BLUE, "white", "////")]
    for i, (lab, c, tc, ht) in enumerate(states):
        xs = x0 + i * (w + gap)
        box(ax, xs, 8.6, w, 1.8, c, f"stage {i}\n{lab}", tc=tc, hatch=ht, fs=8)
        ax.text(xs + w / 2, 10.6, "full_bar" if i else "", ha="center", fontsize=7, color=INK2)
    ax.text(x0 + 2.5 * (w + gap) - gap / 2, 11.25, "S-stage ring in shared memory (here S = 5): 9 KB weights + activation rows per stage",
            ha="center", fontsize=8.5, color=INK)
    arrow(ax, (30, 9.5), (x0, 9.5))
    ax.text(32.5, 9.75, "issue", ha="center", fontsize=7.5, color=INK2)
    # consumers
    box(ax, 82, 8.8, 16, 1.4, ORANGE, "8 consumer warps", tc="white", fs=9.5)
    ax.text(90, 8.6, "ld.shared → decode to bf16\n→ mma.sync.m16n8k16 (fp32 acc)", ha="center", va="top",
            fontsize=7.8, color=INK2)
    arrow(ax, (x0 + 5 * (w + gap) - gap, 9.5), (82, 9.5))
    # barrier loop
    arrow(ax, (90, 7.75), (22.5, 7.75), rad=0.06, color=INK2, ls="--")
    ax.text(56, 6.95, "empty_bar[s]: each consumer warp arrives right after its math on stage s; when all 8 have, the producer refills s",
            ha="center", fontsize=8, color=INK2)
    ax.text(56, 6.55, "full_bar[s]: the producer declares the bytes coming (expect_tx); the copy engine counts them down as they land",
            ha="center", fontsize=8, color=INK2)

    # bottom: timeline. Compute-bound regime (as measured): copy latency L < S x compute time C.
    ax.text(1, 5.85, "Over time (S = 5): when stage s is released after chunk i, the producer immediately issues chunk i+5 into it, "
            "so up to 5 copies are always in flight per CTA", fontsize=9.5, weight="bold", va="center")
    S, C, L, X0, N = 5, 5.0, 9.0, 17.0, 16
    issue, land, cs = [], [], []
    for c in range(N):
        t = X0 + 0.5 * c if c < S else cs[c - S] + C
        issue.append(t); land.append(t + L)
        cs.append(max(land[c], (cs[c - 1] + C) if c else 0))
    ax.text(15.5, 4.95, "producer issues", ha="right", va="center", fontsize=8.5)
    ax.text(15.5, 3.75, "copies in flight\n(HBM → smem)", ha="right", va="center", fontsize=8.5)
    ax.text(15.5, 2.5, "consumers compute", ha="right", va="center", fontsize=8.5)
    for c in range(N):
        if issue[c] > 98:
            break
        col = BLUE if c < S else ORANGE
        ax.add_patch(Rectangle((issue[c], 4.75), 0.45, 0.4, fc=INK))
        yy = 3.1 + (c % S) * 0.27
        ax.add_patch(Rectangle((issue[c], yy), min(L, 98.5 - issue[c]), 0.22, fc=col, alpha=0.8))
        ax.text(min(issue[c] + 0.3, 98), yy + 0.11, f"{c}", fontsize=6, va="center", color="white")
        if cs[c] + C <= 99:
            box(ax, cs[c], 2.2, C - 0.25, 0.6, ORANGE, f"chunk {c}", tc="white", fs=7.5)
            if c + S < N and cs[c] + C < 98:
                arrow(ax, (cs[c] + C - 0.15, 2.82), (cs[c] + C + 0.1, 4.73), color=INK2, lw=0.6)
    ax.text(X0, 5.3, "chunks 0-4 issued back to back at start", fontsize=7.3, color=INK2, va="bottom")
    ax.text(X0 + 0.5, 2.0, "first chunk waits one full latency; after that the math never waits", fontsize=7.3,
            color=INK2, va="top")

    ax.text(1, 1.75, "Why it keeps HBM busy (Little's law):", fontsize=9, weight="bold", va="top")
    ax.text(1, 1.35,
            "• bytes in flight per SM ≈ CTAs/SM × S × 9 KB ≈ 2 × 5 × 9 KB = 90 KB;  × 148 SMs ≈ 13 MB in flight across the GPU.\n"
            "• HBM at 8 TB/s with ~1 µs of loaded latency (assumed round number) needs ~8 MB in flight, so the ring is deep "
            "enough; the limit today is the consumers' instruction issue, not the loads.\n"
            "• The copies cost one instruction per 9 KB (vs per-thread 16 B cp.async in Marlin), so almost every issue slot "
            "goes to decode + MMA; checkpoint 2 cut the decode part by 16%.",
            fontsize=8.3, va="top", linespacing=1.5)
    fig.savefig(OUT / "3-cta-pipeline.png")


# ------------------------------------------------------------------------------------------------
def bit_layout():
    fig, ax = plt.subplots(figsize=(13, 7.4), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02)
    title(fig, "4. Bit layout of one 16-bit half-word (4 weights) and how each lands in bf16",
          "Output j = tensor-core register a[j], a bf16x2; this half-word supplies one of its two weights. Target per bf16: "
          "sign → bit 15, 3-bit magnitude (e1 e0 m) → bits 8..6; one bf16x2\nmultiply by the block scale then makes it "
          "code × s × 2⁻⁸. Colors = which output a bit belongs to; dark cell = sign bit.")
    bare(ax)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 12)
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    cw = 2.85

    def row(y, x0, spec, label):
        ax.text(x0 - 1, y + 0.45, label, ha="right", va="center", fontsize=9.5, weight="bold")
        for bit in range(16):
            xs = x0 + (15 - bit) * cw
            j, kind = spec[bit]
            c = cols[j]
            sign = kind == "s"
            ax.add_patch(Rectangle((xs, y), cw - 0.15, 0.9, fc=c, ec=SURF, lw=1.2, alpha=1.0 if sign else 0.45))
            ax.text(xs + cw / 2, y + 0.45, f"{kind}{j}", ha="center", va="center", fontsize=8,
                    color="white" if sign else INK, weight="bold" if sign else "normal")
            ax.text(xs + cw / 2, y + 1.0, str(bit), ha="center", va="bottom", fontsize=6.5, color=INK2)

    x0 = 21
    # checkpoint 1: nibble i at bits 4i; a[j] uses nibble 3-j. nibble = [s e1 e0 m], sign at top bit.
    ck1 = {}
    for nib in range(4):
        j = 3 - nib
        for b in range(3):
            ck1[4 * nib + b] = (j, "m")
        ck1[4 * nib + 3] = (j, "s")
    row(9.0, x0, ck1, "checkpoint 1\n(Marlin-style nibbles)")
    # checkpoint 2: magnitude f at bits 3f..3f+2, sign at 13,12,15,14
    ck2 = {}
    for f, sb in enumerate((13, 12, 15, 14)):
        for b in range(3):
            ck2[3 * f + b] = (f, "m")
        ck2[sb] = (f, "s")
    row(5.2, x0, ck2, "checkpoint 2\n(split sign / magnitude)")
    # bf16 target
    tgt = {b: (None, "") for b in range(16)}
    yb = 1.9
    ax.text(x0 - 1, yb + 0.45, "bf16 target\n(per output)", ha="right", va="center", fontsize=9.5, weight="bold")
    for bit in range(16):
        xs = x0 + (15 - bit) * cw
        on = bit == 15 or 6 <= bit <= 8
        ax.add_patch(Rectangle((xs, yb), cw - 0.15, 0.9, fc=INK2 if on else "#eeeeee", ec=SURF, lw=1.2))
        lbl = "s" if bit == 15 else {8: "e1", 7: "e0", 6: "m"}.get(bit, "")
        ax.text(xs + cw / 2, yb + 0.45, lbl, ha="center", va="center", fontsize=8, color="white")
        ax.text(xs + cw / 2, yb + 1.0, str(bit), ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.text(x0, yb - 0.25, "exponent field bits 14..7 (with the 0x7000-based scale, the multiply renormalises); "
            "mask SGN = 0x8000, MAG = 0x01C0 per half", fontsize=7.8, color=INK2, va="top")

    # per-output recipes
    rx = x0 + 16 * cw + 1.5
    ax.text(rx, 10.75, "per output (word = 2 halves, done together)", fontsize=8.5, color=INK2)
    r1 = ["a0 = ( q      & SGN) | ((q>>6) & MAG)", "a1 = ((q<<4)  & SGN) | ((q>>2) & MAG)",
          "a2 = ((q<<8)  & SGN) | ((q<<2) & MAG)", "a3 = ((q<<12) & SGN) | ((q<<6) & MAG)"]
    for j, s in enumerate(r1):
        ax.text(rx, 10.25 - 0.42 * j, s, fontsize=8, family="DejaVu Sans Mono", color=INK, va="center")
        ax.add_patch(Rectangle((rx - 1.1, 10.25 - 0.42 * j - 0.15), 0.7, 0.3, fc=cols[j]))
    ax.text(rx, 8.35, "sign and magnitude always need different shifts\n→ 2 LOP3 each (a LOP3 takes one immediate mask)\n"
            "compiled: ~8 shifts + ~8.5 LOP3 per word", fontsize=8, color=INK2, va="top")
    r2 = ["a0 = ((q<<2) & SGN) | ((q<<6) & MAG)", "a1 =  (q<<3) & (SGN|MAG)",
          "a2 =   q     & (SGN|MAG)", "a3 = ((q<<1) & SGN) | ((q>>3) & MAG)"]
    for j, s in enumerate(r2):
        ax.text(rx, 6.45 - 0.42 * j, s, fontsize=8, family="DejaVu Sans Mono", color=INK, va="center")
        ax.add_patch(Rectangle((rx - 1.1, 6.45 - 0.42 * j - 0.15), 0.7, 0.3, fc=cols[j]))
    ax.text(rx, 4.55, "a1, a2: sign and magnitude sit the same distance from\ntheir targets → one shift, one LOP3 "
            "(a2 needs no shift)\n= 5 shifts + 6 LOP3 per word  (search minimum: 11)", fontsize=8, color=INK2, va="top")

    # illustrate a1 in checkpoint 2: bits 12 and 3..5 shift by 3 to 15 and 6..8
    def bx(bit):
        return x0 + (15 - bit) * cw + cw / 2
    for b in (12, 3):
        arrow(ax, (bx(b), 5.15), (bx(b + 3), yb + 1.25), color=ORANGE, lw=1.2)
    ax.text(bx(11) + 0.6, 3.75, "a1: everything moves left by 3\n→ one shift for both", fontsize=8, color=INK, va="center")
    fig.savefig(OUT / "4-bit-layout.png")


if __name__ == "__main__":
    launch_timeline()
    pdl_boundary()
    cta_pipeline()
    bit_layout()
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
