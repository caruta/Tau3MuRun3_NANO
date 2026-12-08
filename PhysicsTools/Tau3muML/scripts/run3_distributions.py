#!/usr/bin/env python3
"""Ds -> phi pi input distributions of every Run 3 year side by side (needs only numpy and matplotlib).

For each year it reads <work>/hists.npz and <work>/fit.json (written by control_datamc.py hist-merge and
fit-merge), subtracts the sidebands exactly as the report does, and overlays the normalised data of every
year with the 2024 MC (nPV-weighted to 2024). Below, data / MC per year, each year against the MC
reweighted to its own nPV.

  python3 run3_distributions.py --out run3_dists \\
      2022:/lustre/.../control_2022 2023:/lustre/.../control_2023 2024:/lustre/.../control_datamc_run_v4 \\
      2025:/lustre/.../control_2025 2026:/lustre/.../control_2026

Writes <out>/dist_<variable>.png, one page with all of them (dists_all.png) and dists.npz with every
histogram, small enough to send around and replot.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_argv, sys.argv = sys.argv, ["control_datamc.py", "report"]   # import without awkward/uproot
import control_datamc as C  # noqa: E402
sys.argv = _argv

DEFAULT_VARS = ["mu:nPixHits", "trk:lostInner", "trk:nPixHits", "mu:time", "cand:log_LxySig", "mu:log_ip_sv_sig",
                "cand:prob", "neu:n", "mu:softMva"]
YEAR_COLORS = {"2022": "#1b9e77", "2023": "#7570b3", "2024": "#000000", "2025": "#e6ab02", "2026": "#d95f02"}


def subtracted(work, group, variables):
    fit = json.load(open(os.path.join(work, "fit.json")))
    z = np.load(os.path.join(work, "hists.npz"))
    edges = {k: np.asarray(v) for k, v in fit["edges"].items()}
    al, ar = C.alphas(fit["fits"][group])
    out = {}
    for k in variables:
        key = lambda kind, j: f"{group}|{kind}|{k}|{j}"
        if key("peak", 0) not in z.files or key("mc", 0) not in z.files:
            continue
        d = z[key("peak", 0)] - al * z[key("sbl", 0)] - ar * z[key("sbr", 0)]
        dv = z[key("peak", 1)] + al ** 2 * z[key("sbl", 1)] + ar ** 2 * z[key("sbr", 1)]
        mc, mc2 = z[key("mc", 0)], z[key("mc", 1)]
        out[k] = dict(edges=finite_edges(edges[k]), data=d, data_var=dv, mc=mc, mc_var=mc2)
    return out


def finite_edges(e):
    """Overflow bins have infinite edges: draw them as one more bin of the neighbouring width."""
    e = np.asarray(e, float).copy()
    fin = np.isfinite(e)
    if fin.sum() < 2:
        return np.arange(len(e), dtype=float) - 0.5
    f = e[fin]
    w = (f[-1] - f[0]) / max(len(f) - 1, 1) or 1.0
    if not np.isfinite(e[0]):
        e[0] = f[0] - w
    if not np.isfinite(e[-1]):
        e[-1] = f[-1] + w
    return e


def merge_groups(e, nbins=22):
    """Groups of neighbouring quantile bins, each at least 1/nbins of the finite range wide.
    The equal-population bins of fit.json are very narrow where a variable piles up (e.g. a vertex
    probability at 0), which makes densities explode; merging gives a readable linear scale.
    Discrete variables (integer or half-integer edges, few bins) are left alone.
    Returns a list of (first, last+1) bin indices, or None for no merging."""
    inner = e[1:-1]
    if len(e) <= 20 and np.allclose(inner * 2, np.round(inner * 2)):
        return None
    lo, hi = e[1], e[-2]
    minw = (hi - lo) / nbins
    groups, start, x0 = [], 0, lo
    for i in range(1, len(e)):
        right = min(max(e[i], lo), hi) if i < len(e) - 1 else hi
        if right - x0 >= minw * 0.999 or i == len(e) - 1:
            groups.append((start, i))
            start, x0 = i, right
    if len(groups) > 1 and e[groups[-1][0]] > hi - 0.5 * minw:      # fold a too narrow last group
        groups[-2] = (groups[-2][0], groups[-1][1])
        groups.pop()
    return groups


def merge(v, groups):
    """Apply merge_groups to one year's histograms. Bin edges agree between years to well below a
    bin width (they come from each year's fit.json quantiles), so the same index groups are used."""
    if groups is None:
        return v
    e = v["edges"]
    lo, hi = e[1], e[-2]
    edges = np.array([lo] + [min(max(e[a], lo), hi) for a, _ in groups[1:]] + [hi])
    out = dict(edges=edges)
    for f in ("data", "data_var", "mc", "mc_var"):
        out[f] = np.array([v[f][a:b].sum() for a, b in groups])
    return out


def load_npz(path):
    z = np.load(path)
    H = {}
    for key in z.files:
        y, k, f = key.split("|")
        H.setdefault(y, {}).setdefault(k, {})[f] = z[key]
    return H


def density(h, e):
    w = np.diff(e)
    return h / max(h.sum(), 1e-12) / w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("years", nargs="*", help="<year>:<control_datamc work directory>")
    ap.add_argument("--out", default="run3_dists")
    ap.add_argument("--vars", nargs="+", default=DEFAULT_VARS)
    ap.add_argument("--group", default="all", help="fit group of each year (all, or an era such as eraC)")
    ap.add_argument("--from-npz", help="replot from a dists.npz written by an earlier run (years are then ignored)")
    ap.add_argument("--no-merge", action="store_true", help="keep the fit.json quantile bins")
    ap.add_argument("--nbins", type=int, default=22, help="target number of bins after merging")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    work = dict(y.split(":", 1) for y in args.years)
    H = load_npz(args.from_npz) if args.from_npz else {}
    for y, w in sorted(work.items()) if not args.from_npz else ():
        missing = [f for f in ("fit.json", "hists.npz") if not os.path.exists(os.path.join(w, f))]
        if missing:
            print(f"WARNING {y}: {', '.join(missing)} not found in {w} - skipping this year "
                  f"(run fit-merge / hist-merge there, or pass the directory that has them)")
            continue
        H[y] = subtracted(w, args.group, args.vars)
    if not H:
        sys.exit("no year has fit.json + hists.npz")
    save = {}
    for y, d in H.items():
        for k, v in d.items():
            for f, a in v.items():
                save[f"{y}|{k}|{f}"] = a
    if not args.from_npz:
        np.savez_compressed(os.path.join(args.out, "dists.npz"), **save)
    mc_year = "2024" if "2024" in H else sorted(H)[0]
    if not args.no_merge:
        for k in args.vars:
            if k in H[mc_year]:
                g = merge_groups(H[mc_year][k]["edges"], args.nbins)
                for y in H:
                    if k in H[y]:
                        H[y][k] = merge(H[y][k], g)

    def draw(axt, axb, k):
        mcv = H[mc_year].get(k)
        if mcv is None:
            return False
        e = mcv["edges"]
        axt.stairs(density(mcv["mc"], e), e, fill=True, color="#cccccc", label=f"MC 2024 (nPV as in {mc_year} data)")
        for y, d in H.items():
            if k not in d:
                continue
            v = d[k]
            ed = v["edges"]
            c = YEAR_COLORS.get(y, None)
            axt.stairs(density(v["data"], ed), ed, color=c, lw=1.8, label=f"data {y}")
            dn, mn = v["data"] / max(v["data"].sum(), 1e-12), v["mc"] / max(v["mc"].sum(), 1e-12)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(mn > 0, dn / mn, np.nan)
            axb.stairs(r, ed, color=c, lw=1.5)
        axt.set_title(k, fontsize=11)
        axt.set_yscale("log" if np.ptp(np.log10(np.maximum(density(mcv["mc"], e), 1e-9))) > 2.5 else "linear")
        axb.axhline(1, color="k", lw=0.7)
        axb.set_ylim(0, 2)
        axb.set_ylabel("data / MC", fontsize=9)
        axt.tick_params(labelbottom=False)
        return True

    for k in args.vars:
        fig, (axt, axb) = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
        if draw(axt, axb, k):
            axt.legend(fontsize=8, frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, f"dist_{k.replace(':', '_')}.png"), dpi=110)
        plt.close(fig)
    n = len(args.vars)
    cols = 3
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(6 * cols, 5 * rows))
    gs = fig.add_gridspec(rows * 2, cols, height_ratios=[3, 1.3] * rows)
    for i, k in enumerate(args.vars):
        r, c = divmod(i, cols)
        axt = fig.add_subplot(gs[2 * r, c])
        axb = fig.add_subplot(gs[2 * r + 1, c], sharex=axt)
        draw(axt, axb, k)
        if i == 0:
            axt.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "dists_all.png"), dpi=100)
    plt.close(fig)
    print(f"wrote {args.out}/dists_all.png, dist_<variable>.png" + ("" if args.from_npz else " and dists.npz") + " "
          f"({', '.join(f'{y}: {len(d)} variables' for y, d in H.items())})")


if __name__ == "__main__":
    main()
