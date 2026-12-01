#!/usr/bin/env python3
"""tau -> 3 mu data sidebands of every Run 3 year, scored with the 2024 models (run at Bari, inside cmsenv).

There is no MC for the other years, so this looks at the background only, at the working points
that keep 90/80/50/20 % of the 2024 tau signal (cuts from <bdt-dir>/models.json, as in compare_bdt):
  * fraction of sideband candidates passing each working point, per year-era, and its ratio to 2024:
    does each classifier reject background as well in every year as on the 2024 test fold?
  * sqrt(B_method / B_bdt_run2) at the same signal efficiency: a proxy of the expected-limit ratio
    to the Run 2 BDT, per year (equal 2024 signal efficiency assumed for all years)
  * sidebands near the SR / far from it above each cut, relative to no cut: mass sculpting per year
Candidates: data, |Q| = 1 (cand_channel 0), all masses the flattener keeps (1.40-2.20 GeV, SR blinded),
the same as the training background. 2024 uses only fold-0 files: the fold-0 models never saw them.

Stages (score in condor parts, one tag per year; report reads all tags of --work):
  python3 run3_tau3mu.py score  --tag 2022 --data '2022era*' --flat-dir ... --train-set ... --work ... \\
      --model <OUT>/fold0/best.pt --bdt-dir <OUT>/eval/bdt_models --frac 0.1 --part N --nparts 100
  python3 run3_tau3mu.py score  --tag 2024 --data '2024era*' ... (fold-0 files only, automatically)
  python3 run3_tau3mu.py report --work ... --bdt-dir <OUT>/eval/bdt_models
"""
import argparse
import csv
import fnmatch
import glob
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE == "score":
    import awkward as ak
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, ".."))
    import control_datamc as C          # noqa: E402  (classifier loading and scoring)
    from tau3muml import features as F  # noqa: E402

METHODS = ["transformer", "bdt_run2", "bdt_run2like", "bdt_candmu"]
COLORS = {"transformer": "#1f77b4", "bdt_run2": "#d62728", "bdt_run2like": "#ff7f0e", "bdt_candmu": "#2ca02c"}
MARKERS = {"transformer": "o", "bdt_run2": "s", "bdt_run2like": "D", "bdt_candmu": "^"}
NEAR = ((1.70, 1.74), (1.82, 1.86))
FAR = ((1.50, 1.62), (1.94, 2.06))


def label_of(sample):
    """'2022eraD-v2_stream3' -> '2022D'."""
    m = re.match(r"(\d{4})era([A-Z])", sample)
    return f"{m.group(1)}{m.group(2)}" if m else sample


def list_files(flat_dir, patterns):
    cdir = os.path.join(flat_dir, "Tau3Mu")
    out = []
    for s in sorted(os.listdir(cdir)):
        if "_MC_" in s or not any(fnmatch.fnmatch(s, p) for p in patterns):
            continue
        pat = "*_fold0.root" if s.startswith("2024") else "*_fold*.root"
        out += [(f, s) for f in sorted(glob.glob(os.path.join(cdir, s, pat)))]
    return out


def score_file(task):
    path, sample, names, model, bdt_dir, threads, frac, step = task
    import make_bdt_table as MB
    clf, mnames, info = C.load_classifiers(model, bdt_dir, threads)
    names = mnames or names
    rng = np.random.default_rng(zlib.crc32(path.encode()))
    res = {k: [] for k in ["run", "mass", "npv", "n_read"] + [f"score_{m}" for m in clf]}
    missing = set()
    try:
        br = F.required_branches(names) + MB.BRANCHES + ["run", "nPVtx", "cand_mass", "cand_channel", "isData"]
        br += ["cand_kin_mass"]
        for a in C.read_chunks(path, list(dict.fromkeys(br)), step):
            ok = (ak.to_numpy(a["cand_channel"]) == 0) & (ak.to_numpy(a["isData"]) == 1)
            res["n_read"].append(np.array([ok.sum()]))
            ok &= rng.random(len(ok)) < frac
            if not ok.any():
                continue
            a = C.derive_cand_columns(a[ok], legs=("mu1", "mu2", "mu3"))
            for k, v in C.classifier_scores(a, names, clf, info, missing).items():
                res[f"score_{k}"].append(v)
            res["run"].append(ak.to_numpy(a["run"]).astype(np.int32))
            res["mass"].append(F.fit_mass(a).astype(np.float32))
            res["npv"].append(ak.to_numpy(a["nPVtx"]).astype(np.int16))
    except Exception as e:
        return f"{path}: {type(e).__name__}: {str(e)[:300]}"
    out = {k: np.concatenate(v) for k, v in res.items() if v}
    out["label"] = np.full(len(out.get("run", [])), label_of(sample))
    return out, sorted(missing)


def stage_score(args):
    stats = json.load(open(os.path.join(args.train_set, "stats.json")))
    files = list_files(args.flat_dir, args.data)
    if not files:
        sys.exit(f"no Tau3Mu data files for {args.data} in {args.flat_dir}/Tau3Mu")
    mine = files[args.part::args.nparts]
    print(f"{len(files)} files ({len({s for _, s in files})} samples), part {args.part} of {args.nparts}: "
          f"{len(mine)} files, keeping a fraction {args.frac} of the candidates")
    tasks = [(f, s, stats["features"], args.model, args.bdt_dir, args.threads, args.frac, args.step) for f, s in mine]
    parts, errors, missing, t0 = [], [], set(), time.time()
    with mp.Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(score_file, tasks, chunksize=1)):
            if isinstance(r, str):
                errors.append(r)
                continue
            if len(r[0].get("run", [])):
                parts.append(r[0])
            missing |= set(r[1])
            if i % 10 == 0:
                print(f"  {i + 1}/{len(mine)} files, {sum(len(p['run']) for p in parts)} candidates, "
                      f"{time.time() - t0:.0f} s", flush=True)
    for e in errors:
        print("  failed:", e)
    if errors and not parts:
        sys.exit(f"all {len(errors)} files failed: nothing written")
    if missing:
        print("inputs not computable on these files (set to 0):", sorted(missing))
    keys = set.intersection(*[set(p) for p in parts]) - {"n_read"}
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["n_read"] = np.array([sum(int(p["n_read"].sum()) for p in parts)])
    d = os.path.join(args.work, args.tag, "parts")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"tau_part{args.part:04d}.npz")
    np.savez_compressed(path, **out)
    print(f"wrote {path}: {len(out['run'])} candidates kept of {int(out['n_read'][0])} read, "
          f"methods {[k[6:] for k in out if k.startswith('score_')]}")


def in_ranges(m, ranges):
    return np.any([(m >= lo) & (m < hi) for lo, hi in ranges], axis=0)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cuts = json.load(open(os.path.join(args.bdt_dir, "models.json")))["tau_signal_eff_cuts"]
    z, n_read = {}, {}
    for tag in sorted(os.listdir(args.work)):
        files = sorted(glob.glob(os.path.join(args.work, tag, "parts", "tau_part*.npz")))
        if not files:
            continue
        cols = []
        for f in files:
            with np.load(f) as q:
                d = {k: q[k] for k in q.files if k != "n_read"}
                n_read[tag] = n_read.get(tag, 0) + int(q["n_read"][0])
            cols.append(d)
        keys = set.intersection(*[set(d) for d in cols])
        z[tag] = {k: np.concatenate([d[k] for d in cols]) for k in keys}
        print(f"{tag}: {len(files)} parts, {len(z[tag]['run'])} candidates scored of {n_read[tag]} read")
    if "2024" not in z:
        print("WARNING: no 2024 tag: ratios to 2024 are not available")
    methods = [m for m in METHODS if all(f"score_{m}" in v for v in z.values())]
    effs = sorted({e for m in methods for e in cuts.get(m, {})}, key=float, reverse=True)

    groups = []                               # (label, tag, mask)
    for tag, v in z.items():
        groups.append((f"{tag} all", tag, np.ones(len(v["run"]), bool)))
        for lab in sorted(set(v["label"])):
            groups.append((lab, tag, v["label"] == lab))
    rows = []
    for gname, tag, msk in groups:
        v = z[tag]
        m = v["mass"][msk]
        near0, far0 = in_ranges(m, NEAR).sum(), in_ranges(m, FAR).sum()
        n = int(msk.sum())
        for meth in methods:
            s = v[f"score_{meth}"][msk]
            for e in effs:
                c = cuts[meth][e]
                p = s >= c
                k = int(p.sum())
                nn, ff = in_ranges(m[p], NEAR).sum(), in_ranges(m[p], FAR).sum()
                nf = (nn / ff) / (near0 / max(far0, 1)) if nn >= 3 and ff >= 3 else np.nan
                rows.append(dict(group=gname, year=tag, method=meth, sig_eff=float(e), cut=c, n=n, n_pass=k,
                                 bkg_eff=k / n, bkg_eff_err=np.sqrt(max(k, 1)) / n, near_far_rel=nf,
                                 near_far_err=nf * np.sqrt(1 / max(nn, 1) + 1 / max(ff, 1))))
    ref = {(r["method"], r["sig_eff"]): r["bkg_eff"] for r in rows if r["group"] == "2024 all"}
    run2 = {(r["group"], r["sig_eff"]): r["bkg_eff"] for r in rows if r["method"] == "bdt_run2"}
    for r in rows:
        b0 = ref.get((r["method"], r["sig_eff"]))
        r["ratio_to_2024"] = r["bkg_eff"] / b0 if b0 else np.nan
        r["ratio_to_2024_err"] = r["bkg_eff_err"] / b0 if b0 else np.nan
        b2 = run2.get((r["group"], r["sig_eff"]))
        r["ul_proxy_vs_run2"] = np.sqrt(r["bkg_eff"] / b2) if b2 else np.nan
    os.makedirs(os.path.join(args.work, "report"), exist_ok=True)
    out = os.path.join(args.work, "report")
    with open(os.path.join(out, "tau3mu_run3.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def tab(title, key, fmt, eff):
        print(f"\n{title} (τ signal efficiency {eff})")
        print(f"{'group':12s} {'cands':>9s} " + " ".join(f"{m:>13s}" for m in methods))
        for gname, tag, _ in groups:
            rr = {r["method"]: r for r in rows if r["group"] == gname and r["sig_eff"] == float(eff)}
            print(f"{gname:12s} {next(iter(rr.values()))['n']:9d} " + " ".join(f"{fmt(rr[m]):>13s}" for m in methods))

    for eff in [e for e in effs if float(e) in (0.8, 0.5)]:
        tab("background efficiency (fraction of sideband candidates passing)", "bkg_eff",
            lambda r: f"{r['bkg_eff']:.2e}", eff)
        tab("ratio to 2024", "ratio_to_2024", lambda r: f"{r['ratio_to_2024']:.2f}±{r['ratio_to_2024_err']:.2f}", eff)
        tab("sqrt(B / B_bdt_run2): expected-limit proxy", "ul_proxy_vs_run2", lambda r: f"{r['ul_proxy_vs_run2']:.2f}", eff)
        tab("near/far sideband ratio, relative to no cut (1 = no sculpting)", "near_far_rel",
            lambda r: f"{r['near_far_rel']:.2f}±{r['near_far_err']:.2f}", eff)

    # plots vs year-era
    labels = [g for g, _, _ in groups if " all" not in g]
    x = {l: i for i, l in enumerate(labels)}
    plot_effs = [e for e in effs if float(e) in (0.8, 0.5, 0.2)]
    panels = [("ratio_to_2024", "background passing,\nratio to 2024 (fold 0)", (0, None)),
              ("ul_proxy_vs_run2", "√(B / B_bdt_run2)", (0, None)),
              ("near_far_rel", "near/far sidebands,\nrelative to no cut", (0, 2.5))]
    fig, axs = plt.subplots(len(panels), len(plot_effs), figsize=(5.5 * len(plot_effs), 3.3 * len(panels)),
                            squeeze=False, sharex=True)
    for j, e in enumerate(plot_effs):
        for i, (key, ylab, ylim) in enumerate(panels):
            ax = axs[i, j]
            for k, meth in enumerate(methods):
                if key == "ul_proxy_vs_run2" and meth == "bdt_run2":
                    continue
                rr = sorted([r for r in rows if r["method"] == meth and r["sig_eff"] == float(e) and r["group"] in x
                             and r["n_pass"] >= args.min_pass], key=lambda r: x[r["group"]])
                if not rr:
                    continue
                xs = np.array([x[r["group"]] for r in rr]) + (k - 1.5) * 0.08
                err = [r.get(key + "_err", 0) if key != "near_far_rel" else r["near_far_err"] for r in rr]
                ax.errorbar(xs, [r[key] for r in rr], err if key != "ul_proxy_vs_run2" else None, color=COLORS[meth],
                            marker=MARKERS[meth], ms=4, lw=1.3, capsize=0, label=meth)
            ax.axhline(1, color="k", lw=0.7)
            ax.set_ylim(*ylim)
            ax.grid(axis="y", alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"τ working point {float(e):.0%}", fontsize=11)
            for t in sorted({g[:4] for g in labels})[1::2]:
                idx = [x[l] for l in labels if l.startswith(t)]
                ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color="k", alpha=0.04, lw=0)
    for ax in axs[-1]:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, fontsize=8)
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tau3mu_run3.png"), dpi=110)
    plt.close(fig)
    print(f"\nwrote {out}/tau3mu_run3.csv and tau3mu_run3.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["score", "report"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--tag", help="score: the year, e.g. 2022 (2024: fold-0 files only)")
    ap.add_argument("--data", nargs="+", help="score: Tau3Mu data sample patterns, e.g. '2022era*'")
    ap.add_argument("--flat-dir")
    ap.add_argument("--train-set", help="score: training set (for stats.json)")
    ap.add_argument("--model", help="score: <OUT>/fold0/best.pt")
    ap.add_argument("--bdt-dir", required=True, help="<OUT>/eval/bdt_models")
    ap.add_argument("--frac", type=float, default=0.1, help="score: fraction of candidates kept")
    ap.add_argument("--step", type=int, default=20000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--min-pass", type=int, default=10, help="report: hide points with fewer passing")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.stage == "score":
        if not (args.tag and args.data and args.flat_dir and args.train_set and args.model):
            sys.exit("score needs --tag --data --flat-dir --train-set --model")
        stage_score(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
