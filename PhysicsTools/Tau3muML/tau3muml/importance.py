#!/usr/bin/env python3
"""Input importance of the transformer and of bdt_candmu, by permutation on the test fold.

For one fold, a random subset of its test candidates (signal MC and data sidebands) is scored with
the fold model. Then each input in turn is shuffled across candidates, which keeps its distribution
but breaks its link to everything else, and the candidates are scored again. The importance of the
input is how much the performance drops:

  dAUC          AUC(original) - AUC(input shuffled)                      (ranking)
  bkg50_ratio   background efficiency at 50 % signal efficiency, shuffled / original
  bkg80_ratio   the same at 80 %
  dloss         increase of the weighted binary cross-entropy

How each input is shuffled:
  cand:<x>      the column is permuted across candidates
  mu:<x>        the three muon-leg values of a candidate are moved together to another candidate
                (the same permutation as for the BDT, which has them as mu1_<x>, mu2_<x>, mu3_<x>)
  trk/neu/sv/jet:<x>
                the values of all real tokens (not padding) are permuted among themselves, so a
                track keeps its other features but gets the <x> of a random track of another candidate
Token types as a whole (transformer only):
  <t>:*shuffled every token of type t moved, with all its features, to a random candidate
  <t>:*removed  type t masked out (no such tokens at all; outside what the model was trained on, so
                an upper bound)

The inputs the model ignores (its drop list) are skipped: their importance is zero by construction.
With --bdt-dir, the same for bdt_candmu (fold model from compare_bdt's bdt_models/) plus xgboost's
total gain per input. Results in <out>/importance/fold<k>/: CSV tables, bar charts, and the rank of
each candidate/muon input in both methods side by side.

  python3 -m tau3muml.importance --data /eos/.../train_Transformer_v4 --out runs/v4 \\
      --bdt-dir runs/v4/eval/bdt_models --fold 0

Run it where the transformer was trained (GPU); time per scoring pass is printed after the first one.
--max-sig/--max-bkg set the subset (memory ~ 18 kB per candidate with 128 track tokens), --repeats the
number of different shuffles per input, --only to restrict to some families (e.g. --only cand mu).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from . import data as D
from .train import device_of, load_model


# ------------------------------------------------------------------ data
def load_subset(data_dir, fold, max_sig, max_bkg, seed=0):
    """Test-fold candidates of `fold` (role 0 signal, 1 sidebands), at most max_sig + max_bkg, random."""
    meta_all = D.load_meta(data_dir)
    rng = np.random.default_rng(seed)
    test = meta_all["fold"] == fold
    pick = np.zeros(len(test), bool)
    for role, nmax in ((0, max_sig), (1, max_bkg)):
        idx = np.nonzero(test & (meta_all["role"] == role))[0]
        if len(idx) > nmax:
            idx = rng.choice(idx, nmax, replace=False)
        pick[idx] = True
    stats = D.load_stats(data_dir)
    names = D.input_names(stats)
    xs, metas = {k: [] for k in names}, {k: [] for k in D.META}
    start = 0
    for d in D.shard_dirs(data_dir):
        n = len(np.load(os.path.join(d, "label.npy"), mmap_mode="r"))
        loc = np.nonzero(pick[start:start + n])[0]
        start += n
        if not len(loc):
            continue
        for k in names:
            xs[k].append(np.asarray(np.load(os.path.join(d, f"{k}.npy"), mmap_mode="r")[loc]))
        for k in D.META:
            metas[k].append(np.load(os.path.join(d, f"{k}.npy"))[loc])
    x = {k: np.concatenate(v) for k, v in xs.items()}
    meta = {k: np.concatenate(v) for k, v in metas.items()}
    return x, meta, meta_all, stats


def weights(meta, meta_all, fold, cfg):
    tr_f, _, _ = D.fold_split(fold)
    rows_tr = np.isin(meta_all["fold"], tr_f) & np.isin(meta_all["role"], [0, 1])
    prod = {int(a): float(b) for a, b in cfg["prod_frac"].items()} if cfg.get("prod_frac") else None
    return D.Weighter(meta_all, rows_tr, prod_frac=prod, npv_reweight=cfg.get("npv_reweight", True))(meta)


# ------------------------------------------------------------------ metrics
def metrics(s, y, w):
    o = np.argsort(-s)
    yo, wo = y[o], w[o]
    tp, fp = np.cumsum(wo * (yo == 1)), np.cumsum(wo * (yo == 0))
    auc = float(np.trapezoid(tp / tp[-1], fp / fp[-1]))
    out = {"auc": auc}
    sig = y == 1
    os_ = np.argsort(-s[sig])
    c = np.cumsum(w[sig][os_]) / w[sig].sum()
    for e in (0.8, 0.5):
        cut = s[sig][os_][min(np.searchsorted(c, e), sig.sum() - 1)]
        out[f"bkg{int(e * 100)}"] = float(w[~sig][s[~sig] >= cut].sum() / w[~sig].sum())
    p = np.clip(s, 1e-6, 1 - 1e-6)
    out["loss"] = float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum())
    return out


def relative(m, base):
    return {"dAUC": base["auc"] - m["auc"],
            "bkg80_ratio": m["bkg80"] / max(base["bkg80"], 1e-12),
            "bkg50_ratio": m["bkg50"] / max(base["bkg50"], 1e-12),
            "dloss": m["loss"] - base["loss"]}


# ------------------------------------------------------------------ transformer
@torch.no_grad()
def score_transformer(model, x, device, batch_size):
    out = np.empty(len(x["cand"]), np.float32)
    for i in range(0, len(out), batch_size):
        xb = D.to_torch({k: v[i:i + batch_size] for k, v in x.items()}, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out[i:i + batch_size] = D.t2np(torch.sigmoid(model(xb).float()))
    return out


def transformer_perturbations(stats, drop, only):
    """(name, kind, token type, column) for every input the model uses, then the token-type groups."""
    feats = stats["features"]
    out = []
    if not only or "cand" in only:
        out += [(f"cand:{n}", "col", "cand", i) for i, n in enumerate(feats["cand"]) if f"cand:{n}" not in drop]
    for t, names in feats["tokens"].items():
        if only and t not in only:
            continue
        out += [(f"{t}:{n}", "col", t, i) for i, n in enumerate(names) if f"{t}:{n}" not in drop]
    groups = [("cand:*shuffled", "group", "cand", None)] if (not only or "cand" in only) else []
    for t in feats["tokens"]:
        if not only or t in only:
            groups += [(f"{t}:*shuffled", "group", t, None), (f"{t}:*removed", "remove", t, None)]
    return out, groups


class Perturb:
    """Context manager: apply one shuffle to x in place, restore on exit."""

    def __init__(self, x, kind, t, col, rng):
        self.x, self.kind, self.t, self.col, self.rng = x, kind, t, col, rng

    def __enter__(self):
        x, t, col = self.x, self.t, self.col
        if t == "cand":
            a = x["cand"]
            self.saved = a.copy() if col is None else a[:, col].copy()
            perm = self.rng.permutation(len(a))
            if col is None:
                a[:] = a[perm]
            else:
                a[:, col] = a[perm, col]
            return self
        f, m = x[f"{t}_feats"], x[f"{t}_mask"]
        if self.kind == "remove":
            self.saved = m.copy()
            m[:] = False
            return self
        if t == "mu" and m.all():
            # muon legs: move the three values of a candidate together
            self.saved = f.copy() if col is None else f[:, :, col].copy()
            perm = self.rng.permutation(len(f))
            if col is None:
                f[:] = f[perm]
            else:
                f[:, :, col] = f[perm][:, :, col]
            return self
        if col is None:
            self.saved = f.copy()
            v = f[m]
            f[m] = v[self.rng.permutation(len(v))]
        else:
            self.saved = f[:, :, col].copy()
            v = f[:, :, col][m]
            sub = f[:, :, col]
            sub[m] = v[self.rng.permutation(len(v))]
            f[:, :, col] = sub
        return self

    def __exit__(self, *exc):
        x, t, col = self.x, self.t, self.col
        if t == "cand":
            if col is None:
                x["cand"][:] = self.saved
            else:
                x["cand"][:, col] = self.saved
        elif self.kind == "remove":
            x[f"{t}_mask"][:] = self.saved
        elif col is None:
            x[f"{t}_feats"][:] = self.saved
        else:
            x[f"{t}_feats"][:, :, col] = self.saved
        return False


def run_transformer(model, x, y, w, stats, drop, device, args, rng):
    base = metrics(score_transformer(model, x, device, args.batch_size), y, w)
    t0 = time.time()
    score_transformer(model, x, device, args.batch_size)
    dt = time.time() - t0
    singles, groups = transformer_perturbations(stats, drop, args.only)
    n_pass = (len(singles) + len(groups)) * args.repeats
    print(f"transformer: AUC {base['auc']:.4f}, bkg eff at 80/50 % signal {base['bkg80']:.2e}/{base['bkg50']:.2e}; "
          f"{dt:.1f} s per pass, {n_pass} passes, about {n_pass * dt / 60:.0f} min", flush=True)
    rows = []
    for k, (name, kind, t, col) in enumerate(singles + groups):
        rs = []
        for _ in range(args.repeats if kind != "remove" else 1):
            with Perturb(x, kind, t, col, rng):
                rs.append(relative(metrics(score_transformer(model, x, device, args.batch_size), y, w), base))
        rows.append(summarise(name, rs, group=kind != "col"))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(singles) + len(groups)} done", flush=True)
    return base, rows


def summarise(name, rs, group=False):
    r = {"input": name, "group": int(group)}
    for key in rs[0]:
        v = np.array([q[key] for q in rs])
        r[key] = float(v.mean())
        r[key + "_spread"] = float(v.std()) if len(v) > 1 else 0.0
    return r


# ------------------------------------------------------------------ bdt_candmu
def run_candmu(x, y, w, stats, drop, fold, bdt_dir, args, rng):
    import xgboost as xgb
    from .compare_bdt import apply_drop, candmu_matrix
    cn, mn = stats["features"]["cand"], stats["features"]["tokens"]["mu"]
    X, names = apply_drop(*candmu_matrix(cn, mn, x["cand"], x["mu_feats"]), drop)
    info = json.load(open(os.path.join(bdt_dir, "models.json")))
    saved = info["inputs"].get("bdt_candmu")
    if saved and list(saved) != list(names):
        raise SystemExit(f"bdt_candmu inputs in models.json ({len(saved)}) differ from the ones built here "
                         f"({len(names)}): same training set and drop list as compare_bdt?")
    bst = xgb.Booster()
    bst.load_model(os.path.join(bdt_dir, f"bdt_candmu_fold{fold}.json"))
    try:
        bst.set_param({"nthread": args.threads, "device": "cpu"})
    except Exception:
        pass

    def score(M):
        try:
            return np.asarray(bst.inplace_predict(M), np.float32)
        except Exception:
            return bst.predict(xgb.DMatrix(M)).astype(np.float32)

    base = metrics(score(X), y, w)
    print(f"bdt_candmu ({len(names)} inputs): AUC {base['auc']:.4f}, bkg eff at 80/50 % signal "
          f"{base['bkg80']:.2e}/{base['bkg50']:.2e}", flush=True)
    # inputs: cand:<x> -> column <x>; mu:<x> -> mu1_<x>, mu2_<x>, mu3_<x> together
    groups = {}
    for i, n in enumerate(names):
        key = f"mu:{n.split('_', 1)[1]}" if n[:2] == "mu" and n[2:3].isdigit() else f"cand:{n}"
        groups.setdefault(key, []).append(i)
    if args.only:
        groups = {k: v for k, v in groups.items() if k.split(":")[0] in args.only}
    gain = bst.get_score(importance_type="total_gain")
    fmap = {f"f{i}": n for i, n in enumerate(names)}
    gain = {fmap.get(k, k): v for k, v in gain.items()}
    tot = sum(gain.values()) or 1.0
    rows = []
    for key, cols in groups.items():
        rs = []
        for _ in range(args.repeats):
            perm = rng.permutation(len(X))
            keep = X[:, cols].copy()
            X[:, cols] = X[perm][:, cols]
            rs.append(relative(metrics(score(X), y, w), base))
            X[:, cols] = keep
        r = summarise(key, rs)
        r["gain_frac"] = sum(gain.get(names[i], 0.0) for i in cols) / tot
        rows.append(r)
    return base, rows


# ------------------------------------------------------------------ output
FIELDS = ["input", "group", "dAUC", "dAUC_spread", "bkg80_ratio", "bkg80_ratio_spread", "bkg50_ratio",
          "bkg50_ratio_spread", "dloss", "dloss_spread"]


def write_csv(path, rows, extra=()):
    rows = sorted(rows, key=lambda r: (r["group"], -r["dAUC"]))
    rank = 0
    for r in rows:
        if not r["group"]:
            rank += 1
            r["rank"] = rank
        else:
            r["rank"] = ""
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["rank"] + FIELDS + list(extra), extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def bar_chart(rows, path, title, n=40):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if not r["group"]][:n]
    if not rows:
        return
    fam_col = {"cand": "#B84E0F", "mu": "#257de0", "trk": "#00b894", "neu": "#f2a600", "sv": "#6a4ce2", "jet": "#555555"}
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.26 * len(rows) + 1.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    c = [fam_col.get(r["input"].split(":")[0], "#888") for r in rows]
    axs[0].barh(y, [r["dAUC"] for r in rows], xerr=[r["dAUC_spread"] for r in rows], color=c, height=0.7)
    axs[0].set_yticks(y, [r["input"] for r in rows], fontsize=8)
    axs[0].set_xlabel("AUC loss when the input is shuffled")
    axs[1].barh(y, [r["bkg50_ratio"] - 1 for r in rows], xerr=[r["bkg50_ratio_spread"] for r in rows], color=c, height=0.7)
    axs[1].set_xlabel("background at 50 % signal efficiency: shuffled / original - 1")
    for a in axs:
        a.grid(axis="x", color="#eee")
        a.axvline(0, color="#888", lw=0.8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def compare_ranks(tr, bdt, path_csv, path_png):
    """Rank of each cand/mu input (the ones both methods have) by dAUC in the two methods."""
    a = {r["input"]: r for r in tr if not r["group"]}
    b = {r["input"]: r for r in bdt}
    common = [k for k in a if k in b]
    ra = {k: i + 1 for i, k in enumerate(sorted(common, key=lambda k: -a[k]["dAUC"]))}
    rb = {k: i + 1 for i, k in enumerate(sorted(common, key=lambda k: -b[k]["dAUC"]))}
    with open(path_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["input", "rank_transformer", "rank_bdt_candmu", "dAUC_transformer", "dAUC_bdt_candmu",
                     "gain_frac_bdt_candmu"])
        for k in sorted(common, key=lambda k: ra[k]):
            wr.writerow([k, ra[k], rb[k], f"{a[k]['dAUC']:.5g}", f"{b[k]['dAUC']:.5g}", f"{b[k].get('gain_frac', 0):.4f}"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = sorted(common, key=lambda k: min(ra[k], rb[k]))[:30]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(top) + 1.5))
    yy = np.arange(len(top))[::-1]
    ax.scatter([ra[k] for k in top], yy, color="#257de0", label="transformer", zorder=3)
    ax.scatter([rb[k] for k in top], yy, color="#B84E0F", marker="s", label="bdt_candmu", zorder=3)
    for k, v in zip(top, yy):
        ax.plot([ra[k], rb[k]], [v, v], color="#bbb", lw=1)
    ax.set_yticks(yy, top, fontsize=8)
    ax.set_xlabel(f"rank among the {len(common)} candidate and muon inputs (1 = most important)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="x", color="#eee")
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="training set directory")
    ap.add_argument("--out", required=True, help="transformer training directory (fold<k>/best.pt)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--which", default="best.pt")
    ap.add_argument("--bdt-dir", help="compare_bdt's eval/bdt_models (adds bdt_candmu)")
    ap.add_argument("--no-transformer", action="store_true", help="only bdt_candmu")
    ap.add_argument("--max-sig", type=int, default=40000)
    ap.add_argument("--max-bkg", type=int, default=120000)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="+", help="only these families (cand mu trk neu sv jet)")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=8, help="xgboost threads")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    k = args.fold
    cfg_path = os.path.join(args.out, f"fold{k}", "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    drop = set(cfg.get("drop") or ())
    t0 = time.time()
    x, meta, meta_all, stats = load_subset(args.data, k, args.max_sig, args.max_bkg, seed=args.seed)
    y = (meta["role"] == 0).astype(np.float32)
    w = weights(meta, meta_all, k, cfg)
    del meta_all
    print(f"fold {k}: {int(y.sum())} signal and {int((1 - y).sum())} sideband candidates loaded in "
          f"{time.time() - t0:.0f} s; {len(drop)} ignored inputs skipped", flush=True)
    od = os.path.join(args.out, "importance", f"fold{k}")
    os.makedirs(od, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    summary = {"fold": k, "n_sig": int(y.sum()), "n_bkg": int((1 - y).sum()), "repeats": args.repeats, "drop": sorted(drop)}

    tr = None
    if not args.no_transformer:
        device = device_of()
        model = load_model(os.path.join(args.out, f"fold{k}", args.which), device)
        drop |= set(model.config.get("drop") or ())
        base, rows = run_transformer(model, x, y, w, stats, drop, device, args, rng)
        tr = write_csv(os.path.join(od, "transformer_importance.csv"), rows)
        bar_chart(tr, os.path.join(od, "transformer_importance.png"),
                  f"transformer fold {k}: permutation importance (top 40 of {sum(1 for r in tr if not r['group'])})")
        summary["transformer"] = base
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    bd = None
    if args.bdt_dir:
        base, rows = run_candmu(x, y, w, stats, drop, k, args.bdt_dir, args, rng)
        bd = write_csv(os.path.join(od, "bdt_candmu_importance.csv"), rows, extra=("gain_frac",))
        bar_chart(bd, os.path.join(od, "bdt_candmu_importance.png"),
                  f"bdt_candmu fold {k}: permutation importance (top 40 of {len(bd)})")
        summary["bdt_candmu"] = base
    if tr and bd:
        compare_ranks(tr, bd, os.path.join(od, "rank_comparison.csv"), os.path.join(od, "rank_comparison.png"))
    with open(os.path.join(od, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"wrote {od}/ ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
