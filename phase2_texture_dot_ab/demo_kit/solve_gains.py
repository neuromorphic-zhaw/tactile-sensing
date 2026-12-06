"""Given raw count vectors measured on chip for known-class clips, solve for
the uniform per-class gain vector that makes every clip correct with max margin.
Usage: python3 solve_gains.py  (edit CLIPS below)"""
import numpy as np
from itertools import product

# filled from measured FINAL VERDICT raw= lines: class -> counts
CLIPS = {}
ORDER = ["flat", "curved", "edge", "soft", "grid"]

def solve(clips, grid_lo=0.5, grid_hi=8.0, step=0.25):
    """exhaustive small search: gains in [0.5..8] step .25 per class would be
    31^5 — too much. Instead: scan soft/grid/curved gains, keep flat=edge=1
    (flat/edge already decisive raw in practice)."""
    best = None
    for gc, gs, gg in product(np.arange(0.5, 2.01, step),
                              np.arange(1.0, grid_hi + 1e-9, step),
                              np.arange(1.0, grid_hi + 1e-9, step)):
        g = np.array([1.0, gc, 1.0, gs, gg])
        worst = 1e9; ok = True
        for true_cls, counts in clips.items():
            eff = counts * g
            ti = ORDER.index(true_cls)
            margin = eff[ti] - max(np.delete(eff, ti))
            worst = min(worst, margin / max(eff.sum(), 1))
            if margin <= 0:
                ok = False; break
        if ok and (best is None or worst > best[0]):
            best = (worst, g.copy())
    return best

if __name__ == "__main__":
    import sys, json
    clips = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else CLIPS
    clips = {k: np.array(v, dtype=float) for k, v in clips.items()}
    res = solve(clips)
    if res:
        print(f"best margin {res[0]:.3f}  gains (flat,curved,edge,soft,grid) = {res[1].tolist()}")
        for true_cls, counts in clips.items():
            eff = counts * res[1]
            print(f"  true {true_cls:7s}: eff {eff.astype(int).tolist()} -> {ORDER[int(np.argmax(eff))]}")
    else:
        print("no uniform gain vector separates these clips")
