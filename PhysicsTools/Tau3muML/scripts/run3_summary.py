#!/usr/bin/env python3
"""Whole-Run-3 view of the Ds -> phi pi control check: one control_datamc work directory per year
(each with its own fit, hist/report and score/score-report), combined in time order.

  python3 run3_summary.py --out run3_summary \\
      2022:/lustre/.../control_2022 2023:/lustre/.../control_2023 2024:/lustre/.../control_datamc_run_v4 \\
      2025:/lustre/.../control_2025 2026:/lustre/.../control_2026

Writes, in --out:
  score_ratio_vs_era.png    data/MC Ds efficiency per year-era, one panel per cut, one line per method
  score_ratio.csv           the same numbers
  separation_vs_era.png     input-level data/MC separation per year-era (mean per token family, and the
                            inputs with the largest separation), if the years have report/separation.csv
Every year is compared with the same 2024 MC (nPV-reweighted to that year's data).
"""
import argparse
import csv
import os

import numpy as np

METHODS = ["transformer", "bdt_run2", "bdt_run2like", "bdt_candmu"]
COLORS = {"transformer": "#1f77b4", "bdt_run2": "#d62728", "bdt_run2like": "#ff7f0e", "bdt_candmu": "#2ca02c"}
MARKERS = {"transformer": "o", "bdt_run2": "s", "bdt_run2like": "D", "bdt_candmu": "^"}


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("years", nargs="+", help="<year>:<control_datamc work directory>")
    ap.add_argument("--out", default="run3_summary")
    ap.add_argument("--min-pass", type=float, default=20, help="hide points with fewer fitted Ds passing")
    ap.add_argument("--top", type=int, default=12, help="inputs shown in the separation plot")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    work = dict(y.split(":", 1) for y in args.years)
    score, sep = [], []
    for year, d in sorted(work.items()):
        f = os.path.join(d, "report", "score_efficiency.csv")
        if os.path.exists(f):
            for r in read_csv(f):
                if str(r["group"]).startswith("era"):
                    r["label"] = f"{year}{r['group'][3:]}"
                    r["year"] = year
                    score.append(r)
        else:
            print(f"{year}: no {f}")
        f = os.path.join(d, "report", "separation.csv")
        if os.path.exists(f):
            for r in read_csv(f):
                if str(r["group"]).startswith("era"):
                    r["label"] = f"{year}{r['group'][3:]}"
                    sep.append(r)
    labels = sorted({r["label"] for r in score} | {r["label"] for r in sep})
    x = {l: i for i, l in enumerate(labels)}
    years = sorted(work)

    def year_bands(ax):
        for k, y in enumerate(years):
            idx = [x[l] for l in labels if l.startswith(y)]
            if idx and k % 2:
                ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color="#000000", alpha=0.04, lw=0)
            if idx:
                ax.text(np.mean(idx), 1.0, y, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)

    if score:
        with open(os.path.join(args.out, "score_ratio.csv"), "w", newline="") as fh:
            cols = ["label", "method", "cut", "ratio", "ratio_err", "ratio_free_shape", "eff_data", "eff_mc", "ds_all", "ds_pass"]
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(sorted(score, key=lambda r: (r["method"], r["cut"], x[r["label"]])))
        cuts = [c for c in ("Ds MC eff 0.8", "Ds MC eff 0.5", "Ds MC eff 0.2", "tau eff 0.9", "tau eff 0.8")
                if any(r["cut"] == c for r in score)]
        fig, axs = plt.subplots(len(cuts), 1, figsize=(max(10, 0.45 * len(labels) + 3), 3.0 * len(cuts)), sharex=True, squeeze=False)
        for ax, c in zip(axs[:, 0], cuts):
            for k, m in enumerate(METHODS):
                rr = sorted([r for r in score if r["method"] == m and r["cut"] == c and r["ds_pass"] >= args.min_pass],
                            key=lambda r: x[r["label"]])
                if not rr:
                    continue
                xs = np.array([x[r["label"]] for r in rr]) + (k - 1.5) * 0.08
                ax.errorbar(xs, [r["ratio"] for r in rr], [r["ratio_err"] for r in rr], color=COLORS[m],
                            marker=MARKERS[m], ms=5, lw=1.5, capsize=0, label=m)
            ax.axhline(1, color="k", lw=0.8)
            ax.set_ylim(0, 1.8)
            ax.set_ylabel("data / MC")
            ax.set_title(c, fontsize=11, loc="left")
            ax.grid(axis="y", alpha=0.3)
            year_bands(ax)
        axs[0, 0].legend(ncol=4, fontsize=9, loc="lower left", frameon=False)
        axs[-1, 0].set_xticks(range(len(labels)))
        axs[-1, 0].set_xticklabels(labels, rotation=60, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "score_ratio_vs_era.png"), dpi=110)
        plt.close(fig)
        print(f"wrote {args.out}/score_ratio_vs_era.png and score_ratio.csv ({len(labels)} year-eras)")

    if sep:
        variables = sorted({r["variable"] for r in sep})
        mean = {v: np.nanmean([r["separation"] for r in sep if r["variable"] == v]) for v in variables}
        top = sorted(variables, key=lambda v: -mean[v])[: args.top]
        fams = sorted({v.split(":")[0] for v in variables})
        fig, axs = plt.subplots(2, 1, figsize=(max(10, 0.45 * len(labels) + 3), 8), sharex=True)
        for f_ in fams:
            ys = [np.nanmean([r["separation"] for r in sep if r["label"] == l and r["variable"].startswith(f_ + ":")] or [np.nan])
                  for l in labels]
            axs[0].plot(range(len(labels)), ys, "o-", ms=4, label=f_)
        axs[0].set_ylabel("mean separation per family")
        axs[0].legend(ncol=len(fams), fontsize=8, frameon=False)
        for v in top:
            ys = [next((r["separation"] for r in sep if r["label"] == l and r["variable"] == v), np.nan) for l in labels]
            axs[1].plot(range(len(labels)), ys, "o-", ms=3, lw=1, label=v)
        axs[1].set_ylabel("separation, largest inputs")
        axs[1].legend(ncol=3, fontsize=7, frameon=False)
        for ax in axs:
            ax.grid(alpha=0.3)
            year_bands(ax)
        axs[1].set_xticks(range(len(labels)))
        axs[1].set_xticklabels(labels, rotation=60, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "separation_vs_era.png"), dpi=110)
        plt.close(fig)
        print(f"wrote {args.out}/separation_vs_era.png")


if __name__ == "__main__":
    main()
