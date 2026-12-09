# Per 32-bit word: 4 bf16x2 outputs. Output j needs sign bits at {15,31} and magnitude bits at
# {6,7,8,22,23,24}. Source = q shifted by d (bit b of output <- bit b+d of q). With plain shifts
# the +16 symmetry means we can work in one 16-bit half: triple {6,7,8}+d, single {15}+d'.
# rotate=True: shifts are rotations (SHF.W), positions mod 16 (since mod 32 with +16 symmetry).
# Cost: one SHF per distinct nonzero shift; per output 1 LOP3 if sign and mag come from the same
# shifted value (mask SGN|MAG), else 2 LOP3 (u = v_m & MAG; out = (v_s & SGN) | u).
import itertools
def search(rotate):
    best = None
    rng = range(-15, 16)
    trip = {}
    for d in rng:
        pos = [(6 + d + i) for i in range(3)]
        if rotate: pos = [p % 16 for p in pos]
        elif min(pos) < 0 or max(pos) > 15: continue
        # with plain shifts the high half must also stay in range: 22+d..24+d <= 31 -> same check
        trip[d] = frozenset(pos)
    sing = {}
    for d in rng:
        p = 15 + d
        if rotate: p %= 16
        elif not 0 <= p <= 15: continue
        sing[d] = p
    tds = list(trip)
    for T in itertools.combinations(tds, 4):
        used = set()
        ok = True
        for d in T:
            if used & trip[d]: ok = False; break
            used |= trip[d]
        if not ok: continue
        rest = sorted(set(range(16)) - used)
        sds = [d for d in sing if sing[d] in rest]
        for S in itertools.combinations(sds, 4):
            if sorted(sing[d] for d in S) != rest: continue
            # assign singles to outputs (each output = one triple + one single)
            for perm in itertools.permutations(S):
                shifts = {d for d in T} | set(perm)
                n_shf = len(shifts - {0})
                n_lop = sum(1 if t == s else 2 for t, s in zip(T, perm))
                cost = n_shf + n_lop
                if best is None or cost < best[0]:
                    best = (cost, n_shf, n_lop, T, perm)
    return best
for rot in (False, True):
    b = search(rot)
    print("rotate" if rot else "plain ", "cost/word", b[0], "= shifts", b[1], "+ LOP3", b[2], "| mag shifts", b[3], "sign shifts", b[4])
print("current layout as compiled: ~16.5 shift+LOP3 per word (8.5 LOP3, 8 shifts); hand count 15")
