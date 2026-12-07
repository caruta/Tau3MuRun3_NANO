#!/usr/bin/env python3
"""Data/MC agreement of the classifier inputs on Ds -> phi(mumu) pi, per data-taking era.

Question: are the inputs of the transformer and of the BDTs well modelled by MC? If not, a
classifier trained on MC signal vs data background can learn "MC-like" instead of "signal-like",
and its signal efficiency in data is lower than MC says. Ds -> phi(mumu) pi is a real-signal-like
sample in both data and MC.

Method (sideband subtraction, as in section 8.3 of the Run 2 analysis note, with sidebands on both
sides of the peak): fit of the mumupi mass in 1.88-2.08 GeV (quadratic background, double-Gaussian
Ds, D+ tail); data in the Ds peak window (the one with the best S/sqrt(S+B)) minus the sidebands 1.905-1.925 and 2.015-2.055
GeV scaled to the fitted background under the peak; compared with Ds -> phi pi MC reweighted in nPV
to the background-subtracted data. A per-input check of the subtraction: the separation between the
left and the right sideband (column sideband_left_vs_right): large values mean the background shape
changes across the peak, and the subtracted distribution of that input is not reliable. Everything is done separately for each era, for early / late 2024
(run < / >= 383000) and for the whole year.

Inputs compared: exactly the transformer features (tau3muml.features, names from the training set's
stats.json), as the networks see them before standardisation:
  cand:*        candidate features
  mu:*          the two muon legs (leg 1 and 2)
  pi:*          the track leg, for the muon-token features that are defined for a track
  trk/neu/sv/jet:*   every real context token, and the token multiplicities n_<type>
For each input and group: separation = 2 |AUC(data vs MC) - 0.5| (0 = identical, 1 = disjoint) and
chi2/ndf of the normalised shapes.

Three stages (run at Bari inside cmsenv, from any directory):
  python3 control_datamc.py fit    --flat-dir FLAT --train-set TRAINSET --work WORK --jobs 16
  python3 control_datamc.py hist   --flat-dir FLAT --train-set TRAINSET --work WORK --jobs 16
  python3 control_datamc.py report --work WORK [--model-config OUT/fold0/config.json]
fit:    selection, mass fits, sideband scale factors and nPV weights per group, input binning
hist:   histograms of every input (peak, sideband, MC) per group
report: WORK/report/{separation.csv, summary.json, mass_fits.png, separation_vs_era.png,
        worst_inputs_<group>.png, inputs_<family>.png}
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
import zlib

import numpy as np

# the ntuple readers are needed only by the fit and hist stages; the merge and report stages run
# with numpy, scipy and matplotlib alone (e.g. on SWAN or a laptop, from fit.json and hists.npz)
if not any(a in sys.argv[1:2] for a in ("report", "fit-merge", "hist-merge", "score-report")):
    import awkward as ak
    import uproot
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from tau3muml import features as F  # noqa: E402

FIT_RANGE = (1.70, 2.10)        # selected mass range (and the mass histogram)
LOCAL_FIT = (1.88, 2.08)        # range of the Ds fit
SBL = (1.905, 1.925)            # sidebands next to the Ds peak (right of the D+ peak)
SBR = (2.015, 2.055)
SLICES = np.round(np.arange(LOCAL_FIT[0], LOCAL_FIT[1] + 1e-9, 0.005), 4)   # 5 MeV slices for nPV
RUN_SPLIT = 383000          # early/late split, 2024 only (set in main: 0 = no split)
MU_MASS = 0.1056584
N_BINS = 40
MC_SAMPLE_MAX = 300000   # MC values per input used to choose the bins


# ---------------------------------------------------------------- inputs and selection

def list_files(flat_dir, data_pat, mc_pat):
    out = []
    for pat, is_data in ((data_pat, True), (mc_pat, False)):
        for d in sorted(glob.glob(os.path.join(flat_dir, "DsPhiPi", pat))):
            out += [(f, os.path.basename(d), is_data) for f in sorted(glob.glob(os.path.join(d, "*.root")))]
    return out


def era_of(sample):
    m = re.search(r"era([A-Z])", sample)
    return m.group(1) if m else "MC"


def leg(a, name, i, fill=np.nan):
    x = np.asarray(ak.to_numpy(a[name][:, i]), dtype=np.float64)
    return np.where((x <= -998) | ~np.isfinite(x), fill, x)


def selection(a, is_data, cfg):
    """Ds -> phi(mumu) pi selection (Run 2 AN section 8.1, with the Run 3 muon acceptance)."""
    pt = [leg(a, "mu_pt", i, 0) for i in range(3)]
    eta = [leg(a, "mu_eta", i, 9) for i in range(3)]
    phi = [leg(a, "mu_phi", i, 0) for i in range(3)]
    px = [p * np.cos(f) for p, f in zip(pt, phi)]
    py = [p * np.sin(f) for p, f in zip(pt, phi)]
    pz = [p * np.sinh(e) for p, e in zip(pt, eta)]
    e = [np.sqrt(px[i] ** 2 + py[i] ** 2 + pz[i] ** 2 + MU_MASS ** 2) for i in range(2)]
    mmumu = np.sqrt(np.maximum((e[0] + e[1]) ** 2 - (px[0] + px[1]) ** 2 - (py[0] + py[1]) ** 2 - (pz[0] + pz[1]) ** 2, 0))
    ok = (mmumu > cfg["phi_window"][0]) & (mmumu < cfg["phi_window"][1])
    for i in range(2):
        aeta = np.abs(eta[i])
        ok &= ((aeta <= 1.2) & (pt[i] > 3.5)) | ((aeta > 1.2) & (aeta < 2.4) & (pt[i] > 2.0))
        ok &= leg(a, "mu_isGlobal", i, 0) > 0.5
    ok &= (pt[2] > cfg["trk_pt_min"]) & (np.abs(eta[2]) < 2.4)
    ok &= np.nan_to_num(np.asarray(ak.to_numpy(a["cand_flightDistSig"]), np.float64), nan=-1) >= cfg["fsig_min"]
    m = np.asarray(ak.to_numpy(a["cand_mass"]), np.float64)
    ok &= (m >= FIT_RANGE[0]) & (m <= FIT_RANGE[1])
    if cfg["hlt"]:
        b = "Trigger_" + cfg["hlt"]
        ok &= np.asarray(ak.to_numpy(a[b])) > 0.5 if b in a.fields else np.zeros(len(m), bool)
    if not is_data and "label_dsphipi" in a.fields:
        ok &= np.asarray(ak.to_numpy(a["label_dsphipi"])) == 1
    return ok, m


SEL_BRANCHES = ["run", "nPVtx", "cand_mass", "cand_flightDistSig", "mu_pt", "mu_eta", "mu_phi", "mu_isGlobal", "label_dsphipi"]


def groups_of(sample, run):
    """Group labels of each candidate: era, early/late, all (MC: 'MC')."""
    era = era_of(sample)
    if era == "MC":
        return [("MC", np.ones(len(run), bool))]
    out = [(f"era{era}", np.ones(len(run), bool)), ("all", np.ones(len(run), bool))]
    if RUN_SPLIT:
        out += [("early", run < RUN_SPLIT), ("late", run >= RUN_SPLIT)]
    return out


# ---------------------------------------------------------------- feature evaluation

def variables(a, names):
    """{variable name: (values [n_entries], candidate index [n_entries])} for one chunk."""
    out = {}
    n = len(a)
    idx = np.arange(n)
    for k in names["cand"]:
        try:
            out[f"cand:{k}"] = (np.asarray(ak.to_numpy(F.CAND_FEATURES[k](a)), np.float64), idx)
        except Exception:
            pass
    for t, feats in names["tokens"].items():
        nmax = names["token_max"][t]
        if t == "mu":
            for k in feats:
                try:
                    col = F._pad(F.TOKEN_FEATURES["mu"][k](a), 3).astype(np.float64)
                except Exception:
                    continue
                out[f"mu:{k}"] = (col[:, :2].ravel(), np.repeat(idx, 2))
                out[f"pi:{k}"] = (col[:, 2], idx)
            continue
        key = f"{t}_eta" if f"{t}_eta" in a.fields else f"{t}_pt"
        if key not in a.fields:
            continue
        counts = np.minimum(ak.to_numpy(ak.num(a[key], axis=1)), nmax)
        out[f"{t}:n"] = (counts.astype(np.float64), idx)
        mask = np.arange(nmax)[None, :] < counts[:, None]
        cidx = np.broadcast_to(idx[:, None], mask.shape)[mask]
        for k in feats:
            try:
                col = F._pad(F.TOKEN_FEATURES[t][k](a), nmax).astype(np.float64)
            except Exception:
                continue
            out[f"{t}:{k}"] = (col[mask], cidx)
    return {k: (np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), i) for k, (v, i) in out.items()}


def read_chunks(path, branches, step):
    with uproot.open(path) as fh:
        t = fh["Events"]
        have = set(t.keys())
        names = [b for b in branches if b in have or any(re.fullmatch(b.replace("*", ".*"), h) for h in have)]
        for a in t.iterate(filter_name=names, step_size=step):
            yield a


# ---------------------------------------------------------------- stage 1: selection, mass fit, binning

def stage1_file(args):
    path, sample, is_data, cfg, names, mc_sample_frac = args
    edges_m = np.linspace(*FIT_RANGE, 201)
    edges_pv = np.arange(0, 101)
    res = {"mass": {}, "pv2d": {}, "pv_mc": None, "mc_sample": None, "n": 0}
    rng = np.random.default_rng(zlib.crc32(path.encode()))
    try:
        for a in read_chunks(path, SEL_BRANCHES + ["Trigger_" + cfg["hlt"]] if cfg["hlt"] else SEL_BRANCHES, cfg["step"]):
            ok, m = selection(a, is_data, cfg)
            if cfg["data_frac"] < 1 and is_data:
                ok &= rng.random(len(ok)) < cfg["data_frac"]
            run = ak.to_numpy(a["run"])[ok]
            pv = ak.to_numpy(a["nPVtx"])[ok]
            m = m[ok]
            res["n"] += int(ok.sum())
            if is_data:
                for g, sel in groups_of(sample, run):
                    res["mass"][g] = res["mass"].get(g, 0) + np.histogram(m[sel], edges_m)[0]
                    res["pv2d"][g] = res["pv2d"].get(g, 0) + np.histogram2d(m[sel], pv[sel], [SLICES, edges_pv])[0]
            else:
                res["mass"]["MC"] = res["mass"].get("MC", 0) + np.histogram(m, edges_m)[0]
                res["pv_mc"] = (0 if res["pv_mc"] is None else res["pv_mc"]) + np.histogram(pv, edges_pv)[0]
    except Exception as e:
        return f"{path}: {type(e).__name__}: {str(e)[:200]}"
    if not is_data and rng.random() < mc_sample_frac:
        # a sample of MC inputs for the binning
        vals = {}
        for a in read_chunks(path, F.required_branches(names) + ["label_dsphipi", "mu_isGlobal"], cfg["step"]):
            ok, _ = selection(a, False, cfg)
            for k, (v, _) in variables(a[ok], names).items():
                vals.setdefault(k, []).append(v[:5000].astype(np.float32))
            break
        res["mc_sample"] = {k: np.concatenate(v) for k, v in vals.items()}
    return res


def _window_sum(lo, hi, f, step=0.0002):
    x = np.arange(lo + step / 2, hi, step)
    return float(np.sum(f(x)) * step)


def fit_mass(counts, edges):
    """Binned Poisson fit in LOCAL_FIT: quadratic background + double-Gaussian Ds + Gaussian D+ tail.
    Returns the Ds peak window (best S/sqrt(S+B), on the 5 MeV slices) and the sideband scale
    alpha = fitted background under the peak / data in the two sidebands."""
    from scipy.optimize import minimize
    xa = 0.5 * (edges[1:] + edges[:-1])
    sel = (xa >= LOCAL_FIT[0]) & (xa <= LOCAL_FIT[1])
    x, n = xa[sel], counts[sel].astype(float)
    w = edges[1] - edges[0]
    T = n.sum()
    xs = lambda m: (m - 1.98) / 0.1
    gauss = lambda m, mu, sg: np.exp(-0.5 * ((m - mu) / sg) ** 2) / (np.sqrt(2 * np.pi) * sg)

    def parts(p, m):
        fN, mu, s1, f, k, fP, mP, b0, b1, b2 = p
        u = xs(m)
        bkg = T * np.maximum(b0 + b1 * u + b2 * u * u, 0) / (LOCAL_FIT[1] - LOCAL_FIT[0])
        ds = T * fN * (f * gauss(m, mu, s1) + (1 - f) * gauss(m, mu, k * s1))
        dp = T * fP * gauss(m, mP, s1 * mP / mu)
        return bkg, ds, dp

    def nll(p):
        b, d, q = parts(p, x)
        mu = np.maximum((b + d + q) * w, 1e-9)
        return float(np.sum(mu - n * np.log(mu)))

    side = ((x >= 1.90) & (x <= 1.935)) | (x >= 2.01)
    c = np.polyfit(xs(x[side]), n[side] / w / T * (LOCAL_FIT[1] - LOCAL_FIT[0]), 2)
    bkg0 = np.polyval(c, xs(x)) * T / (LOCAL_FIT[1] - LOCAL_FIT[0]) * w
    fN0 = max(np.sum((n - bkg0)[(x > 1.945) & (x < 1.99)]) / T, 1e-3)
    p0 = [fN0, 1.968, 0.009, 0.6, 2.0, 0.005, 1.8695, c[2], c[1], c[0]]
    bounds = [(0, 1), (1.955, 1.98), (0.003, 0.03), (0.05, 1), (1.1, 4), (0, 0.5), (1.862, 1.876),
              (None, None), (None, None), (None, None)]
    r = minimize(nll, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 5000})
    r = minimize(nll, r.x, bounds=bounds, method="Powell", options={"maxiter": 20000})
    r = minimize(nll, r.x, bounds=bounds, method="L-BFGS-B", options={"maxiter": 5000})
    p = r.x
    fN, mu, s1, f, k = p[:5]
    s_eff = float(np.sqrt(f * s1 ** 2 + (1 - f) * (k * s1) ** 2))
    bfun = lambda m: parts(p, m)[0]
    dsfun = lambda m: parts(p, m)[1]
    # peak window on the 5 MeV slices: the one with the best S/sqrt(S+B), i.e. the most precise
    # subtracted distribution (the double-Gaussian tails make mean +- 2 sigma_eff far too wide)
    best = (-1, SLICES[0], SLICES[-1])
    for lo_ in SLICES[(SLICES >= SBL[1]) & (SLICES < mu)]:
        for hi_ in SLICES[(SLICES <= SBR[0]) & (SLICES > mu)]:
            if hi_ - lo_ < 0.015:
                continue
            S_, B_ = _window_sum(lo_, hi_, dsfun, 0.001), _window_sum(lo_, hi_, bfun, 0.001)
            fom = S_ / np.sqrt(S_ + B_) if S_ + B_ > 0 else 0
            if fom > best[0]:
                best = (fom, lo_, hi_)
    lo, hi = float(best[1]), float(best[2])
    b_peak = _window_sum(lo, hi, bfun)
    s_peak = _window_sum(lo, hi, dsfun)
    allfun = lambda m: np.sum(parts(p, m), axis=0)
    # expected data in each sideband (all components, exact window integrals)
    m_l, m_r = _window_sum(*SBL, allfun), _window_sum(*SBR, allfun)
    # sideband weights that interpolate the background linearly in mass to the centre of the peak
    # window: w_l * centre(SBL) + w_r * centre(SBR) = centre(peak)
    c, cl, cr = 0.5 * (lo + hi), 0.5 * sum(SBL), 0.5 * sum(SBR)
    w_l = (cr - c) / (cr - cl)
    full = np.zeros(len(xa))
    full[sel] = np.sum(parts(p, x), axis=0) * w
    inside = lambda a, b: (edges[:-1] >= a - 1e-9) & (edges[1:] <= b + 1e-9)   # bins fully inside
    closure = lambda a, b: float(counts[inside(a, b)].sum() / max(full[inside(a, b)].sum(), 1))
    return {"params": dict(zip(["frac_Ds", "m_Ds", "sigma1", "f_core", "k_tail", "frac_Dplus", "m_Dplus", "b0", "b1", "b2"],
                               map(float, p))),
            "N_Ds": float(fN * T), "N_Ds_in_peak": s_peak, "sigma_eff": s_eff, "peak": [float(lo), float(hi)],
            "sbl": list(SBL), "sbr": list(SBR), "bkg_in_peak": b_peak, "expected_in_sbl": m_l, "expected_in_sbr": m_r,
            "alpha": b_peak / (m_l + m_r), "alpha_l": w_l * b_peak / m_l, "alpha_r": (1 - w_l) * b_peak / m_r,
            "w_left": w_l, "purity": float(s_peak / (s_peak + b_peak)),
            "data_over_fit": {"peak": closure(lo, hi), "sbl": closure(*SBL), "sbr": closure(*SBR)},
            "chi2_ndf": float(np.sum((n - full[sel]) ** 2 / np.maximum(n, 1)) / max(len(n) - 10, 1)),
            "converged": bool(r.success), "model": full.tolist()}


def stage1(args, cfg, names, files):
    tasks = [(f, s, d, cfg, names, args.mc_sample_frac) for f, s, d in files]
    acc = {"mass": {}, "pv2d": {}, "pv_mc": 0, "n": {}}
    mc_vals, errors, t0 = {}, [], time.time()
    with mp.Pool(args.jobs) as pool:
        for i, ((f, s, d), r) in enumerate(zip(files, pool.imap(stage1_file, tasks, chunksize=2))):
            if isinstance(r, str):
                errors.append(r)
                continue
            for k in ("mass", "pv2d"):
                for g, h in r[k].items():
                    acc[k][g] = acc[k].get(g, 0) + h
            if r["pv_mc"] is not None:
                acc["pv_mc"] = acc["pv_mc"] + r["pv_mc"]
            acc["n"][s] = acc["n"].get(s, 0) + r["n"]
            if r["mc_sample"]:
                for k, v in r["mc_sample"].items():
                    mc_vals.setdefault(k, []).append(v)
            if i % 50 == 0:
                print(f"  fit: {i + 1}/{len(files)} files, {time.time() - t0:.0f} s", flush=True)
    for e in errors:
        print("  unreadable:", e)
    if args.nparts > 1:
        path = os.path.join(args.work, "parts", f"fit_part{args.part:04d}.pkl")
        with open(path, "wb") as fh:
            pickle.dump({"acc": acc, "mc_vals": mc_vals, "cfg": cfg, "errors": errors}, fh)
        print(f"wrote {path}; when all parts are done: control_datamc.py fit-merge --work {args.work}")
        return
    stage1_finish(args, cfg, acc, mc_vals)


def stage1_merge(args):
    parts = sorted(glob.glob(os.path.join(args.work, "parts", "fit_part*.pkl")))
    acc = {"mass": {}, "pv2d": {}, "pv_mc": 0, "n": {}}
    mc_vals, cfg, nerr = {}, None, 0
    rng = np.random.default_rng(1)
    for i, p in enumerate(parts):
        if i % 20 == 0:
            print(f"  merging part {i + 1}/{len(parts)}", flush=True)
        r = pickle.load(open(p, "rb"))
        cfg, a = r["cfg"], r["acc"]
        nerr += len(r["errors"])
        for k in ("mass", "pv2d"):
            for g, h in a[k].items():
                acc[k][g] = acc[k].get(g, 0) + h
        acc["pv_mc"] = acc["pv_mc"] + a["pv_mc"]
        for s_, n in a["n"].items():
            acc["n"][s_] = acc["n"].get(s_, 0) + n
        for k, v in r["mc_vals"].items():
            # keep a bounded random MC sample per input, so the merge fits in a few hundred MB
            x = np.concatenate([np.asarray(a_, np.float32) for a_ in v]) if v else np.zeros(0, np.float32)
            if k in mc_vals:
                x = np.concatenate([mc_vals[k], x])
            if len(x) > MC_SAMPLE_MAX:
                x = rng.choice(x, MC_SAMPLE_MAX, replace=False)
            mc_vals[k] = x
        del r, a
    print(f"merged {len(parts)} parts ({nerr} unreadable files in total)")
    if args.expect_parts and len(parts) != args.expect_parts:
        sys.exit(f"expected {args.expect_parts} parts, found {len(parts)}: some jobs are missing")
    stage1_finish(args, cfg, acc, {k: [v] for k, v in mc_vals.items()})


def stage1_finish(args, cfg, acc, mc_vals):
    edges_m = np.linspace(*FIT_RANGE, 201)
    fits, pv_w = {}, {}
    for g, h in sorted(acc["mass"].items()):
        if g == "MC" or h.sum() < 500:
            continue
        fits[g] = fit_mass(h, edges_m)
        p = fits[g]["params"]
        F_ = fits[g]
        print(f"  {g:7s} Ds {F_['N_Ds']:10.0f}  mean {1000 * p['m_Ds']:.1f}  sigma core {1000 * p['sigma1']:.1f} "
              f"(core frac {p['f_core']:.2f}) eff {1000 * F_['sigma_eff']:.1f} MeV  Ds in peak {F_['N_Ds_in_peak']:.0f}  "
              f"peak {F_['peak'][0]:.3f}-{F_['peak'][1]:.3f}  purity {F_['purity']:.3f}  alpha L/R {F_['alpha_l']:.3f}/{F_['alpha_r']:.3f}  "
              f"data/fit peak {F_['data_over_fit']['peak']:.4f} SB {F_['data_over_fit']['sbl']:.4f}/{F_['data_over_fit']['sbr']:.4f}  "
              f"chi2/ndf {F_['chi2_ndf']:.2f}{'' if F_['converged'] else '  (fit did not converge)'}")
        sl = lambda lo, hi: (SLICES[:-1] >= lo - 1e-6) & (SLICES[1:] <= hi + 1e-6)
        pv2 = acc["pv2d"][g]
        sig_pv = pv2[sl(*F_["peak"])].sum(0) - F_["alpha"] * (pv2[sl(*SBL)].sum(0) + pv2[sl(*SBR)].sum(0))
        mc = acc["pv_mc"].astype(float)
        ratio = np.where(mc > 0, np.maximum(sig_pv, 0) / max(sig_pv.sum(), 1) / np.maximum(mc / max(mc.sum(), 1), 1e-12), 1.0)
        pv_w[g] = np.where(mc > 20, ratio, 1.0).tolist()
    edges = {}
    for k, v in mc_vals.items():
        v = np.concatenate(v)
        q = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)))
        if len(q) < 3:
            q = np.unique(np.r_[v.min() - 0.5, np.unique(v) + 0.5]) if len(np.unique(v)) < 50 else np.linspace(v.min(), v.max() + 1e-6, N_BINS + 1)
        q[0], q[-1] = -np.inf, np.inf
        edges[k] = q.tolist()
    out = {"cfg": cfg, "fits": fits, "pv_weights": pv_w, "edges": edges, "n_selected": acc["n"],
           "mass_hist": {g: h.tolist() for g, h in acc["mass"].items()}, "mass_edges": edges_m.tolist()}
    with open(os.path.join(args.work, "fit.json"), "w") as fh:
        json.dump(out, fh)
    print(f"wrote {args.work}/fit.json ({len(edges)} inputs binned)")


# ---------------------------------------------------------------- stage 2: histograms

def stage2_file(args):
    path, sample, is_data, cfg, names, fit = args
    edges = {k: np.asarray(v) for k, v in fit["edges"].items()}
    pvw = {g: np.asarray(w) for g, w in fit["pv_weights"].items()}
    H = {}   # (group, kind) -> {var: (sumw, sumw2)}
    rng = np.random.default_rng(zlib.crc32(path.encode()))

    def fill(group, kind, vals, w):
        d = H.setdefault((group, kind), {})
        for k, (v, ci) in vals.items():
            if k not in edges:
                continue
            ww = w[ci]
            s = ww != 0
            if not s.any():
                continue
            h = np.histogram(v[s], edges[k], weights=ww[s])[0]
            h2 = np.histogram(v[s], edges[k], weights=ww[s] ** 2)[0]
            if k in d:
                d[k][0] += h
                d[k][1] += h2
            else:
                d[k] = [h, h2]

    try:
        br = F.required_branches(names) + SEL_BRANCHES + (["Trigger_" + cfg["hlt"]] if cfg["hlt"] else [])
        for a in read_chunks(path, br, cfg["step"]):
            ok, m = selection(a, is_data, cfg)
            if cfg["data_frac"] < 1 and is_data:
                ok &= rng.random(len(ok)) < cfg["data_frac"]
            if is_data:
                ok &= (m >= LOCAL_FIT[0]) & (m <= LOCAL_FIT[1])
            if not ok.any():
                continue
            a = derive_cand_columns(a[ok])
            m = m[ok]
            vals = variables(a, names)
            run = ak.to_numpy(a["run"])
            pv = np.clip(ak.to_numpy(a["nPVtx"]).astype(int), 0, 99)
            if is_data:
                for g, sel in groups_of(sample, run):
                    if g not in fit["fits"]:
                        continue
                    for kind in ("peak", "sbl", "sbr"):
                        lo, hi = fit["fits"][g][kind]
                        fill(g, kind, vals, (sel & (m >= lo) & (m < hi)).astype(float))
            else:
                for g, w in pvw.items():
                    fill(g, "mc", vals, w[pv])
                fill("raw", "mc", vals, np.ones(len(a)))
    except Exception as e:
        return f"{path}: {type(e).__name__}: {str(e)[:200]}"
    return H


def stage2(args, cfg, names, files):
    fit = json.load(open(os.path.join(args.work, "fit.json")))
    tasks = [(f, s, d, cfg, names, fit) for f, s, d in files]
    tot, errors, t0 = {}, [], time.time()
    with mp.Pool(args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(stage2_file, tasks, chunksize=1)):
            if isinstance(r, str):
                errors.append(r)
                continue
            for key, d in r.items():
                T = tot.setdefault(key, {})
                for k, (h, h2) in d.items():
                    if k in T:
                        T[k][0] += h
                        T[k][1] += h2
                    else:
                        T[k] = [h.copy(), h2.copy()]
            if i % 50 == 0:
                print(f"  hist: {i + 1}/{len(files)} files, {time.time() - t0:.0f} s", flush=True)
    for e in errors:
        print("  unreadable:", e)
    flat = {f"{g}|{kind}|{k}|{j}": v[j] for (g, kind), d in tot.items() for k, v in d.items() for j in (0, 1)}
    if args.nparts > 1:
        path = os.path.join(args.work, "parts", f"hists_part{args.part:04d}.npz")
        np.savez_compressed(path, **flat)
        print(f"wrote {path}; when all parts are done: control_datamc.py hist-merge --work {args.work}")
        return
    np.savez_compressed(os.path.join(args.work, "hists.npz"), **flat)
    print(f"wrote {args.work}/hists.npz")


def stage2_merge(args):
    parts = sorted(glob.glob(os.path.join(args.work, "parts", "hists_part*.npz")))
    if args.expect_parts and len(parts) != args.expect_parts:
        sys.exit(f"expected {args.expect_parts} parts, found {len(parts)}: some jobs are missing")
    tot = {}
    for p in parts:
        z = np.load(p)
        for k in z.files:
            tot[k] = tot[k] + z[k] if k in tot else z[k].copy()
    np.savez_compressed(os.path.join(args.work, "hists.npz"), **tot)
    print(f"merged {len(parts)} parts into {args.work}/hists.npz")


# ---------------------------------------------------------------- candidate columns the DsPhiPi builder lacks
DERIVED = ["cand_dr_max", "cand_dz_max", "cand_d0_sig", "cand_d0max_sig", "cand_diMuVtxFit_bestProb"]


def derive_cand_columns(a, legs=("mu1", "mu2", "tr"), force=False):
    """Tau3MuBuilder candidate columns that the DsPhiPi builder does not write, rebuilt from the legs:
      dr_max          max dR between legs (exact)
      dz_max          max |dz_i - dz_j|, dz w.r.t. PV[0] (builder: |vz_i - vz_j|; the PV cancels)
      d0_sig/d0max_sig min/max |dxy w.r.t. the clean PV (cand_dxy_<leg>)| / leg dxyErr
                      (builder: inner-track dxyError; the muon table has the best-track one)
      diMuVtxFit_bestProb  -1, the builder's value when no extra OS muon makes a vertex with a leg
    Existing columns are kept unless force=True (used to compare with the builder's values)."""
    def L(name, i):
        return leg(a, name, i) if name in a.fields else np.full(len(a), np.nan)

    eta = [L("mu_eta", i) for i in range(3)]
    phi = [L("mu_phi", i) for i in range(3)]
    dz = [L("mu_dz", i) for i in range(3)]
    err = [L("mu_dxyErr", i) for i in range(3)]
    dxy = [np.asarray(ak.to_numpy(a[f"cand_dxy_{l}"]), np.float64) if f"cand_dxy_{l}" in a.fields
           else L("mu_dxy", i) for i, l in enumerate(legs)]
    pairs = [(0, 1), (1, 2), (0, 2)]
    dr = [np.hypot(eta[i] - eta[j], (phi[i] - phi[j] + np.pi) % (2 * np.pi) - np.pi) for i, j in pairs]
    sig = [np.abs(dxy[i]) / np.where(err[i] > 0, err[i], np.nan) for i in range(3)]
    new = {"cand_dr_max": np.max(dr, 0),
           "cand_dz_max": np.max([np.abs(dz[i] - dz[j]) for i, j in pairs], 0),
           "cand_d0_sig": np.min(sig, 0), "cand_d0max_sig": np.max(sig, 0),
           "cand_diMuVtxFit_bestProb": np.full(len(a), -1.0)}
    for k, v in new.items():
        if force or k not in a.fields:
            a = ak.with_field(a, v.astype(np.float32), k)
    return a


def check_derived(args):
    """Rebuilt columns vs the builder's, on Tau3Mu flat files (where both exist)."""
    files = sorted(glob.glob(os.path.join(args.flat_dir, "Tau3Mu", args.check_sample, "*.root")))[:3]
    if not files:
        sys.exit(f"no files in {args.flat_dir}/Tau3Mu/{args.check_sample}")
    br = DERIVED + ["mu_eta", "mu_phi", "mu_dz", "mu_dxy", "mu_dxyErr", "cand_dxy_mu1", "cand_dxy_mu2", "cand_dxy_mu3"]
    ref, der = {k: [] for k in DERIVED}, {k: [] for k in DERIVED}
    for f in files:
        for a in read_chunks(f, br, 50000):
            d = derive_cand_columns(a, legs=("mu1", "mu2", "mu3"), force=True)
            for k in DERIVED:
                if k in a.fields:
                    ref[k].append(np.asarray(ak.to_numpy(a[k]), np.float64))
                    der[k].append(np.asarray(ak.to_numpy(d[k]), np.float64))
    print(f"{len(files)} files of {args.check_sample}: builder value vs rebuilt")
    for k in DERIVED:
        if not ref[k]:
            print(f"  {k:26s} not in the files")
            continue
        r, x = np.concatenate(ref[k]), np.concatenate(der[k])
        ok = np.isfinite(r) & np.isfinite(x) & (r > -998)
        rel = np.abs(x[ok] - r[ok]) / np.maximum(np.abs(r[ok]), 1e-6)
        q = np.percentile(rel, [50, 90, 99]) if ok.any() else [np.nan] * 3
        print(f"  {k:26s} n={ok.sum():8d}  corr={np.corrcoef(r[ok], x[ok])[0, 1]:.4f}  |rel diff| median {q[0]:.3g}  "
              f"90% {q[1]:.3g}  99% {q[2]:.3g}  (builder value <= -1 in {np.mean(r <= -1):.1%})")


# ---------------------------------------------------------------- stage 4: classifier scores on Ds -> phi pi
METHODS = ["transformer", "bdt_run2", "bdt_run2like", "bdt_candmu"]


def compute_tolerant(a, names):
    """features.compute, but an input that cannot be computed on these files is set to 0 (as for
    padding) instead of stopping; returns the arrays and the names of such inputs."""
    N = len(a)
    missing = []
    cand = np.zeros((N, len(names["cand"])), np.float32)
    for i, k in enumerate(names["cand"]):
        try:
            cand[:, i] = np.nan_to_num(ak.to_numpy(F.CAND_FEATURES[k](a)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            missing.append(f"cand:{k}")
    out = {"cand": cand}
    for t, feats in names["tokens"].items():
        n = names["token_max"][t]
        key = f"{t}_eta" if f"{t}_eta" in a.fields else f"{t}_pt"
        counts = ak.to_numpy(ak.num(a[key], axis=1)) if key in a.fields else np.zeros(N, int)
        mask = np.arange(n)[None, :] < np.minimum(counts, n)[:, None]
        arr = np.zeros((N, n, len(feats)), np.float32)
        for i, k in enumerate(feats):
            try:
                col = F._pad(F.TOKEN_FEATURES[t][k](a), n)
                col[~np.isfinite(col) | ~mask] = 0.0
                arr[:, :, i] = col
            except Exception:
                missing.append(f"{t}:{k}")
        out[f"{t}_feats"], out[f"{t}_mask"] = arr, mask
    return out, missing


def load_classifiers(model_path, bdt_dir, threads):
    """The transformer (fold 0 checkpoint) and the saved BDTs (fold 0); missing ones are skipped."""
    clf, names, info = {}, None, json.load(open(os.path.join(bdt_dir, "models.json")))
    try:
        import torch
        torch.set_num_threads(threads)
        from tau3muml.train import load_model
        clf["transformer"] = load_model(model_path, torch.device("cpu"))
        names = torch.load(model_path, map_location="cpu", weights_only=False)["stats"]["features"]
    except Exception as e:
        print(f"transformer skipped: {type(e).__name__}: {str(e)[:200]}")
    try:
        import xgboost as xgb
        for m in METHODS[1:]:
            path = os.path.join(bdt_dir, f"{m}_fold0.json")
            if os.path.exists(path):
                b = xgb.Booster()
                b.load_model(path)
                b.set_param({"nthread": threads})
                if int(xgb.__version__.split(".")[0]) >= 2:
                    b.set_param({"device": "cpu"})          # trained on GPU, applied on CPU
                clf[m] = b
    except Exception as e:
        print(f"BDTs skipped: {type(e).__name__}: {str(e)[:200]}")
    return clf, names, info


def classifier_scores(a, names, clf, info, missing):
    """Scores of the loaded classifiers (load_classifiers) for the candidates of chunk `a`;
    inputs that cannot be computed are added to `missing`."""
    import make_bdt_table as MB
    from tau3muml.compare_bdt import RUN2LIKE_MU, candmu_matrix, run2like_matrix
    out = {}
    x, miss = compute_tolerant(a, names)
    missing |= set(miss)
    cn, mn = names["cand"], names["tokens"]["mu"]
    if "transformer" in clf:
        import torch
        from tau3muml.data import to_torch, t2np
        sc = np.zeros(len(a), np.float32)
        with torch.no_grad():
            for i in range(0, len(a), 1024):
                xb = to_torch({k: v[i:i + 1024] for k, v in x.items()}, torch.device("cpu"))
                sc[i:i + 1024] = t2np(torch.sigmoid(clf["transformer"](xb).float()))
        out["transformer"] = sc
    X = {}
    for mth, fn in (("bdt_run2like", run2like_matrix), ("bdt_candmu", candmu_matrix)):
        if mth in clf:                  # the columns the BDT was trained with, by name
            full, fnames = (fn(cn, mn, x["cand"], x["mu_feats"], RUN2LIKE_MU + ["softMva"]) if mth == "bdt_run2like"
                            else fn(cn, mn, x["cand"], x["mu_feats"]))
            want = info["inputs"].get(mth, fnames)
            X[mth] = full[:, [fnames.index(n) for n in want]]
    if "bdt_run2" in clf:
        try:
            v = MB.compute(a)
            X["bdt_run2"] = np.stack([np.broadcast_to(np.asarray(v[n], np.float32), (len(a),))
                                      for n in info["inputs"]["bdt_run2"]], 1)
        except Exception as e:
            missing.add(f"bdt_run2 inputs ({type(e).__name__}: {str(e)[:120]})")
            X["bdt_run2"] = np.full((len(a), len(info["inputs"]["bdt_run2"])), np.nan, np.float32)
    for mth in METHODS[1:]:
        if mth in clf:
            out[mth] = clf[mth].inplace_predict(X[mth]).astype(np.float32)
    return out


def score_file(args):
    path, sample, is_data, cfg, names, model_path, bdt_dir, threads = args
    import make_bdt_table as MB
    clf, mnames, info = load_classifiers(model_path, bdt_dir, threads)
    names = mnames or names
    rng = np.random.default_rng(zlib.crc32(path.encode()))
    res = {k: [] for k in ["run", "mass", "npv", "sample_is_data"] + [f"score_{m}" for m in clf]}
    missing = set()
    try:
        br = F.required_branches(names) + SEL_BRANCHES + MB.BRANCHES + (["Trigger_" + cfg["hlt"]] if cfg["hlt"] else [])
        for a in read_chunks(path, list(dict.fromkeys(br)), cfg["step"]):
            ok, m = selection(a, is_data, cfg)
            ok &= (m >= LOCAL_FIT[0]) & (m <= LOCAL_FIT[1])
            if is_data and cfg["data_frac"] < 1:
                ok &= rng.random(len(ok)) < cfg["data_frac"]
            if not ok.any():
                continue
            a = derive_cand_columns(a[ok])
            for k, v in classifier_scores(a, names, clf, info, missing).items():
                res[f"score_{k}"].append(v)
            res["run"].append(ak.to_numpy(a["run"]))
            res["mass"].append(m[ok].astype(np.float32))
            res["npv"].append(ak.to_numpy(a["nPVtx"]).astype(np.int16))
            res["sample_is_data"].append(np.full(len(a), is_data))
    except Exception as e:
        return f"{path}: {type(e).__name__}: {str(e)[:300]}"
    out = {k: np.concatenate(v) for k, v in res.items() if v}
    out["sample"] = np.full(len(out.get("run", [])), sample)
    return out, sorted(missing)


def stage_score(args, cfg, names, files):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    tasks = [(f, s, d, cfg, names, args.model, args.bdt_dir, args.threads) for f, s, d in files]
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
                n = sum(len(p["run"]) for p in parts)
                print(f"  score: {i + 1}/{len(files)} files, {n} candidates, {time.time() - t0:.0f} s", flush=True)
    for e in errors:
        print("  failed:", e)
    if errors and not parts:
        sys.exit(f"all {len(errors)} files failed: nothing written (is the code at Bari up to date? git log -1)")
    if missing:
        print("inputs not computable on these files (set to 0):", sorted(missing))
    keys = set.intersection(*[set(p) for p in parts]) if parts else set()
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    tag = f"_part{args.part:04d}" if args.nparts > 1 else ""
    path = os.path.join(args.work, "parts" if args.nparts > 1 else "", f"scores{tag}.npz")
    np.savez_compressed(path, **out)
    print(f"wrote {path} ({len(out.get('run', []))} candidates, methods: "
          f"{[k[6:] for k in out if k.startswith('score_')]})")


def fit_yield(counts, edges, par, free_shape=False):
    """Ds yield in `counts` with the peak shapes of `par` fixed (yields and background free; with
    free_shape also the Ds mass and width). Returns (N_Ds, its statistical error)."""
    from scipy.optimize import minimize
    xa = 0.5 * (edges[1:] + edges[:-1])
    sel = (xa >= LOCAL_FIT[0]) & (xa <= LOCAL_FIT[1])
    x, n = xa[sel], counts[sel].astype(float)
    w = edges[1] - edges[0]
    T = max(n.sum(), 1.0)

    def dens(q):
        p = dict(par, frac_Ds=q[0], frac_Dplus=q[1], b0=q[2], b1=q[3], b2=q[4])
        if free_shape:
            p.update(m_Ds=q[5], sigma1=q[6])
        return np.sum(_model_density(p, T, x), axis=0) * w

    def nll(q):
        mu = np.maximum(dens(q), 1e-9)
        return float(np.sum(mu - n * np.log(mu)))

    q0 = [par["frac_Ds"], par["frac_Dplus"], par["b0"], par["b1"], par["b2"]]
    bounds = [(0, 1), (0, 1), (None, None), (None, None), (None, None)]
    if free_shape:
        q0 += [par["m_Ds"], par["sigma1"]]
        bounds += [(par["m_Ds"] - 0.005, par["m_Ds"] + 0.005), (0.5 * par["sigma1"], 1.5 * par["sigma1"])]
    r = minimize(nll, q0, bounds=bounds, method="L-BFGS-B")
    r = minimize(nll, r.x, bounds=bounds, method="Powell")
    q = r.x
    h = max(q[0] * 1e-2, 1.0 / T)              # curvature in the Ds fraction, others at the minimum
    if q[0] > h:
        d2 = (nll([q[0] + h, *q[1:]]) - 2 * nll(q) + nll([q[0] - h, *q[1:]])) / h ** 2
    else:                                      # at the boundary: one-sided
        d2 = (nll([q[0] + 2 * h, *q[1:]]) - 2 * nll([q[0] + h, *q[1:]]) + nll(q)) / h ** 2
    return q[0] * T, (T / np.sqrt(d2) if d2 > 0 else np.nan)


def score_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = json.load(open(os.path.join(args.work, "fit.json")))
    files = sorted(glob.glob(os.path.join(args.work, "parts", "scores_part*.npz"))) or \
        [os.path.join(args.work, "scores.npz")]
    # compact columns, one file at a time (the per-candidate sample names alone would need GBs)
    cols = {"run": np.int32, "mass": np.float32, "npv": np.int16, "sample_is_data": bool}
    parts, keys = [], None
    for f in files:
        with np.load(f, allow_pickle=True) as q:
            k = set(q.files)
            keys = k if keys is None else keys & k
            d = {c: q[c].astype(t) for c, t in cols.items() if c in k}
            d.update({c: q[c].astype(np.float32) for c in k if c.startswith("score_")})
            uniq, inv = np.unique(q["sample"], return_inverse=True)
            d["era"] = np.array([era_of(str(u)) for u in uniq], dtype="U4")[inv.ravel()]
        parts.append(d)
    keys = (keys - {"sample"}) | {"era"}
    z = {k: np.concatenate([d[k] for d in parts]) for k in keys}
    del parts
    methods = [m for m in METHODS if f"score_{m}" in z]
    print(f"{len(files)} score files, {len(z['run'])} candidates, methods {methods}")
    tau_cuts = {}
    if args.bdt_dir and os.path.exists(os.path.join(args.bdt_dir, "models.json")):
        tau_cuts = json.load(open(os.path.join(args.bdt_dir, "models.json"))).get("tau_signal_eff_cuts", {})
    data = z["sample_is_data"].astype(bool)
    era = z["era"]
    run = z["run"]
    groups = {"all": data}
    if RUN_SPLIT:
        groups.update(early=data & (run < RUN_SPLIT), late=data & (run >= RUN_SPLIT))
    for e in sorted(set(era[data])):
        groups[f"era{e}"] = data & (era == e)
    groups = {g: m for g, m in groups.items() if g in fit["fits"] and m.sum() >= args.min_cands}
    edges = np.asarray(fit["mass_edges"])
    mc = ~data
    npv = np.clip(z["npv"].astype(int), 0, 99)
    rows = []
    for meth in methods:
        s = z[f"score_{meth}"]
        cuts = {f"Ds MC eff {e:g}": float(np.quantile(s[mc], 1 - e)) for e in (0.8, 0.5, 0.2)}
        for e, c in tau_cuts.get(meth, {}).items():
            cuts[f"tau eff {e}"] = c
        for g, gm in groups.items():
            par = fit["fits"][g]["params"]
            wm = np.asarray(fit["pv_weights"][g])[npv]
            h_all = np.histogram(z["mass"][gm], edges)[0]
            n_all, e_all = fit_yield(h_all, edges, par)
            n_all_f, _ = fit_yield(h_all, edges, par, free_shape=True)
            for cname, c in cuts.items():
                p = gm & (s >= c)
                h_p = np.histogram(z["mass"][p], edges)[0]
                n_p, e_p = fit_yield(h_p, edges, par)
                n_p_f, _ = fit_yield(h_p, edges, par, free_shape=True)
                eff_d = n_p / n_all             # error: that of N_pass only (N_all is ~fixed by comparison)
                err_d = e_p / n_all
                eff_m = float(wm[mc & (s >= c)].sum() / wm[mc].sum())
                err_m = float(np.sqrt(eff_m * (1 - eff_m) / mc.sum()))
                rows.append(dict(method=meth, group=g, cut=cname, threshold=c, eff_data=eff_d, err_data=err_d,
                                 eff_mc=eff_m, err_mc=err_m, ratio=eff_d / eff_m if eff_m > 0 else np.nan,
                                 ratio_err=np.hypot(err_d / max(eff_m, 1e-9), eff_d * err_m / max(eff_m, 1e-9) ** 2),
                                 ratio_free_shape=(n_p_f / n_all_f) / eff_m if eff_m > 0 else np.nan,
                                 ds_all=n_all, ds_pass=n_p))
        print(f"  {meth} done", flush=True)
    rep = os.path.join(args.work, "report")
    os.makedirs(rep, exist_ok=True)
    import csv
    with open(os.path.join(rep, "score_efficiency.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    cuts_all = list(dict.fromkeys(r["cut"] for r in rows))
    print(f"\n{'method':14s} {'cut':16s} " + " ".join(f"{g:>13s}" for g in groups) + "   (data/MC efficiency ratio)")
    for meth in methods:
        for c in cuts_all:
            rr = {r["group"]: r for r in rows if r["method"] == meth and r["cut"] == c}
            if rr:
                print(f"{meth:14s} {c:16s} " + " ".join(f"{rr[g]['ratio']:6.3f}±{rr[g]['ratio_err']:.3f}" if g in rr else " " * 13
                                                         for g in groups))
    eras = [g for g in groups if g.startswith("era")]
    sel_cuts = [c for c in cuts_all if c.startswith("Ds MC")] + [c for c in cuts_all if c.startswith("tau")][:2]
    fig, axs = plt.subplots(1, len(sel_cuts), figsize=(4.6 * len(sel_cuts), 4.2), squeeze=False)
    colors = {"transformer": "C0", "bdt_run2like": "C1", "bdt_candmu": "C2", "bdt_run2": "C3"}
    for ax, c in zip(axs[0], sel_cuts):
        for k, meth in enumerate(methods):
            rr = {r["group"]: r for r in rows if r["method"] == meth and r["cut"] == c}
            xs = np.arange(len(eras)) + (k - 1.5) * 0.08
            ax.errorbar(xs, [rr[g]["ratio"] for g in eras], [rr[g]["ratio_err"] for g in eras], fmt="o-", ms=4,
                        color=colors[meth], label=meth)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylim(0, 2)                       # points outside (empty bins in small groups) are clipped
        ax.set_xticks(range(len(eras)))
        ax.set_xticklabels(eras, rotation=45)
        ax.set_title(c, fontsize=10)
        ax.set_ylabel("efficiency data / MC")
        ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "score_efficiency_ratio.png"), dpi=120)
    plt.close(fig)
    print(f"wrote {rep}/score_efficiency.csv and score_efficiency_ratio.png")


# ---------------------------------------------------------------- stage 3: report

def _model_density(par, T, m):
    """Background, Ds and D+ densities (events/GeV) of fit_mass, from its stored parameters."""
    g = lambda x, mu, sg: np.exp(-0.5 * ((x - mu) / sg) ** 2) / (np.sqrt(2 * np.pi) * sg)
    u = (m - 1.98) / 0.1
    bkg = T * np.maximum(par["b0"] + par["b1"] * u + par["b2"] * u * u, 0) / (LOCAL_FIT[1] - LOCAL_FIT[0])
    mu, s1 = par["m_Ds"], par["sigma1"]
    ds = T * par["frac_Ds"] * (par["f_core"] * g(m, mu, s1) + (1 - par["f_core"]) * g(m, mu, par["k_tail"] * s1))
    dp = T * par["frac_Dplus"] * g(m, par["m_Dplus"], s1 * par["m_Dplus"] / mu)
    return bkg, ds, dp


def alphas(f):
    """Sideband scales that interpolate the background linearly in mass to the peak centre.
    Taken from fit.json, or derived from its fit parameters for a fit.json written before they were
    stored; a fit without parameters falls back to one common scale."""
    if "alpha_l" in f:
        return f["alpha_l"], f["alpha_r"]
    par = f.get("params", {})
    if "frac_Ds" not in par or "b0" not in par:
        return f["alpha"], f["alpha"]
    T = f["N_Ds"] / par["frac_Ds"]
    lo, hi = f["peak"]
    b_peak = _window_sum(lo, hi, lambda m: _model_density(par, T, m)[0])
    tot = lambda m: np.sum(_model_density(par, T, m), axis=0)
    m_l, m_r = _window_sum(*SBL, tot), _window_sum(*SBR, tot)
    c, cl, cr = 0.5 * (lo + hi), 0.5 * sum(SBL), 0.5 * sum(SBR)
    w_l = (cr - c) / (cr - cl)
    return w_l * b_peak / m_l, (1 - w_l) * b_peak / m_r


def separation(d, m):
    """2|AUC - 0.5| between two (non-negative, normalised) binned distributions."""
    d = np.maximum(d, 0); m = np.maximum(m, 0)
    if d.sum() <= 0 or m.sum() <= 0:
        return np.nan
    d, m = d / d.sum(), m / m.sum()
    auc = np.sum(d * (np.cumsum(m) - 0.5 * m))
    return float(2 * abs(auc - 0.5))


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = json.load(open(os.path.join(args.work, "fit.json")))
    z = np.load(os.path.join(args.work, "hists.npz"))
    H = {}
    for key in z.files:
        g, kind, k, j = key.split("|")
        H.setdefault((g, kind, k), [None, None])[int(j)] = z[key]
    dropped = set()
    if args.model_config:
        c = json.load(open(args.model_config))
        drop = c.get("drop") or []
        if isinstance(drop, dict):           # {"trk": [names]} form
            drop = [f"{t}:{v}" for t, lst in drop.items() for v in lst]
        dropped |= set(drop)                 # model config: ["trk:nPixHits", ...]
        for t in c.get("drop_tokens") or []:
            dropped |= {f"{t}:*"}
        print(f"inputs ignored by the model: {sorted(dropped) or 'none'}")
    groups = [g for g in sorted(fit["fits"], key=lambda g: (g not in ("all", "early", "late"), g))]
    for g in groups:
        al, ar = alphas(fit["fits"][g])
        print(f"  {g:7s} sideband scales left {al:.4f} right {ar:.4f}")
    rep = os.path.join(args.work, "report")
    os.makedirs(rep, exist_ok=True)
    rows, sep = [], {}
    variables_ = sorted({k for (_, kind, k) in H if kind == "mc"})
    for k in variables_:
        for g in groups:
            if (g, "peak", k) not in H or (g, "mc", k) not in H:
                continue
            al, ar = alphas(fit["fits"][g])
            pk, pk2 = H[(g, "peak", k)]
            s = 1.0
            sb = al * H[(g, "sbl", k)][0] + ar * H[(g, "sbr", k)][0]
            sb2 = al * al * H[(g, "sbl", k)][1] + ar * ar * H[(g, "sbr", k)][1]
            mc, mc2 = H[(g, "mc", k)]
            d = pk - s * sb
            dv = pk2 + s * s * sb2
            if d.sum() <= 0 or mc.sum() <= 0:
                continue
            dn, mn = d / d.sum(), mc / mc.sum()
            var = dv / d.sum() ** 2 + mc2 / mc.sum() ** 2
            ok = var > 0
            chi2 = float(np.sum((dn[ok] - mn[ok]) ** 2 / var[ok]))
            sp = separation(d, mc)
            sep[(k, g)] = sp
            closure = separation(H[(g, "sbl", k)][0], H[(g, "sbr", k)][0])
            # background-subtraction uncertainty: background under the peak varied by +-2 %
            syst = max(abs(separation(pk - s * f_ * sb, mc) - sp) for f_ in (0.98, 1.02))
            rows.append(dict(variable=k, group=g, separation=sp, separation_syst=syst,
                             chi2_ndf=chi2 / max(ok.sum() - 1, 1), sideband_left_vs_right=closure,
                             ds_yield=float(d.sum()) if k.startswith("cand:") else np.nan, dropped=k in dropped))
    import csv
    with open(os.path.join(rep, "separation.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    eras = [g for g in groups if g.startswith("era")]
    worst = sorted(variables_, key=lambda k: -np.nan_to_num(sep.get((k, "all"), 0)))
    summary = {"fits": {g: {k: v for k, v in f.items() if k != "model"} for g, f in fit["fits"].items()},
               "n_selected": fit["n_selected"],
               "worst_all": [(k, sep.get((k, "all")), sep.get((k, "early")), sep.get((k, "late"))) for k in worst[:40]],
               "family_mean_separation": {}}
    fam = sorted({k.split(":")[0] for k in variables_})
    for f_ in fam:
        summary["family_mean_separation"][f_] = {g: float(np.nanmean([sep.get((k, g), np.nan) for k in variables_
                                                                     if k.startswith(f_ + ":")])) for g in groups}
    with open(os.path.join(rep, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)

    # mass fits
    me = np.asarray(fit["mass_edges"]); x = 0.5 * (me[1:] + me[:-1])
    nG = len(groups); nc = min(nG, 4); nr = int(np.ceil(nG / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.4 * nr), squeeze=False)
    for ax, g in zip(axs.ravel(), groups):
        h = np.asarray(fit["mass_hist"][g]); f = fit["fits"][g]
        ax.errorbar(x, h, np.sqrt(h), fmt=".", ms=2, color="k")
        ax.plot(x, f["model"], "r-", lw=1)
        for lo, hi, c in (tuple(f["peak"]) + ("C2",), SBL + ("C0",), SBR + ("C0",)):
            ax.axvspan(lo, hi, color=c, alpha=0.12)
        ax.set_xlim(*LOCAL_FIT)
        ax.set_ylim(0, 1.15 * h[(x >= LOCAL_FIT[0]) & (x <= LOCAL_FIT[1])].max())
        ax.set_title(f"{g}: Ds {f['N_Ds']:.3g}, σ {1000 * f['sigma_eff']:.1f} MeV, purity {f['purity']:.2f}", fontsize=9)
        ax.set_xlabel("m(μμπ) [GeV]", fontsize=8)
    for ax in axs.ravel()[nG:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(rep, "mass_fits.png"), dpi=110); plt.close(fig)

    # separation vs era for the worst inputs
    top = worst[:30]
    cols = (["all", "early", "late"] if RUN_SPLIT else ["all"]) + eras
    M = np.array([[sep.get((k, g), np.nan) for g in cols] for k in top])
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 4, 0.32 * len(top) + 1.5))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.2, np.nanmax(M) if M.size else 0.2))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([k + ("  (dropped)" if k in dropped else "") for k in top], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if M[i, j] < 0.6 * im.get_clim()[1] else "k")
    fig.colorbar(im, ax=ax, label="separation 2|AUC−0.5|, data vs MC")
    fig.tight_layout(); fig.savefig(os.path.join(rep, "separation_vs_era.png"), dpi=110); plt.close(fig)

    # family averages vs era
    fig, ax = plt.subplots(figsize=(7, 4))
    for f_ in fam:
        ax.plot(eras, [summary["family_mean_separation"][f_].get(g, np.nan) for g in eras], "o-", label=f_)
    ax.set_ylabel("mean separation data vs MC"); ax.set_xlabel("era"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(rep, "separation_by_family.png"), dpi=110); plt.close(fig)

    # distributions of the worst inputs: early, late and MC
    def draw(keys, fname):
        nc = 4; nr = int(np.ceil(len(keys) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False)
        for ax, k in zip(axs.ravel(), keys):
            pair = ("early", "late") if RUN_SPLIT else (eras[0], eras[-1]) if eras else ("all",)
            for g, c in zip(pair, ("C0", "C3")):
                if (g, "peak", k) not in H:
                    continue
                al, ar = alphas(fit["fits"][g])
                d = H[(g, "peak", k)][0] - al * H[(g, "sbl", k)][0] - ar * H[(g, "sbr", k)][0]
                ax.step(range(len(d)), d / max(d.sum(), 1), where="mid", color=c, label=f"data {g}")
                mc = H[(g, "mc", k)][0]
                ax.step(range(len(mc)), mc / max(mc.sum(), 1), where="mid", color=c, ls="--", label=f"MC (nPV of {g})")
            ax.set_title(f"{k}  sep {sep.get((k, 'all'), np.nan):.2f}", fontsize=9)
            ax.set_xlabel("MC-quantile bin", fontsize=8)
            ax.legend(fontsize=6)
        for ax in axs.ravel()[len(keys):]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(rep, fname), dpi=100); plt.close(fig)

    draw(worst[:16], "worst_inputs.png")
    for f_ in fam:
        keys = [k for k in variables_ if k.startswith(f_ + ":")]
        for i in range(0, len(keys), 16):
            draw(keys[i:i + 16], f"inputs_{f_}_{i // 16}.png")
    print(f"\n{'input':38s} {'all':>6s} {'early':>6s} {'late':>6s}   (separation 2|AUC-0.5|)")
    for k in worst[:25]:
        print(f"{k + (' (dropped)' if k in dropped else ''):38s} " + " ".join(f"{np.nan_to_num(sep.get((k, g), np.nan)):6.3f}" for g in ("all", "early", "late")))
    print(f"\nwrote {rep}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fit", "fit-merge", "hist", "hist-merge", "report", "score", "score-report",
                                      "check-derived"])
    ap.add_argument("--check-sample", default="2024_MC_Ds", help="check-derived: Tau3Mu sample to compare on")
    ap.add_argument("--work", required=True, help="output directory")
    ap.add_argument("--flat-dir")
    ap.add_argument("--train-set", help="training set (its stats.json gives the transformer inputs)")
    ap.add_argument("--data", default="2024era*", help="DsPhiPi data sample pattern")
    ap.add_argument("--mc", default="*_MC_DsPhiPi", help="DsPhiPi MC sample pattern")
    ap.add_argument("--data-frac", type=float, default=1.0, help="random fraction of data candidates used")
    ap.add_argument("--mc-sample-frac", type=float, default=0.3, help="fraction of MC files sampled for the binning")
    ap.add_argument("--phi-window", nargs=2, type=float, default=[1.00, 1.04])
    ap.add_argument("--trk-pt-min", type=float, default=1.2)
    ap.add_argument("--fsig-min", type=float, default=3.5)
    ap.add_argument("--hlt", default="", help="optional event trigger bit, e.g. HLT_DoubleMu3_Trk_Tau3mu")
    ap.add_argument("--step", type=int, default=20000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model-config", help="config.json of a trained model, to flag its dropped inputs")
    ap.add_argument("--part", type=int, default=0, help="batch mode: this job processes files part, part+nparts, ...")
    ap.add_argument("--nparts", type=int, default=1, help="batch mode: number of jobs (outputs go to WORK/parts/)")
    ap.add_argument("--expect-parts", type=int, default=0, help="merge stages: stop if fewer parts are found")
    ap.add_argument("--model", help="score: transformer checkpoint (<OUT>/fold0/best.pt)")
    ap.add_argument("--bdt-dir", help="score, score-report: <OUT>/eval/bdt_models (saved by compare_bdt)")
    ap.add_argument("--threads", type=int, default=2, help="score: torch threads per process")
    ap.add_argument("--run-split", type=int, default=None,
                    help="run number splitting early/late (default: 383000 for 2024 data, none for other years)")
    ap.add_argument("--min-cands", type=int, default=1000, help="score-report: skip data groups with fewer candidates")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    os.makedirs(args.work, exist_ok=True)
    global RUN_SPLIT
    fit_path = os.path.join(args.work, "fit.json")
    if args.run_split is not None:
        RUN_SPLIT = args.run_split
    elif args.stage == "fit" or not os.path.exists(fit_path):
        RUN_SPLIT = 383000 if all("2024" in d for d in args.data) else 0
    else:                                   # later stages: as chosen when fitting
        RUN_SPLIT = json.load(open(fit_path))["cfg"].get("run_split", 383000)
    if args.stage == "report":
        return report(args)
    if args.stage == "fit-merge":
        return stage1_merge(args)
    if args.stage == "hist-merge":
        return stage2_merge(args)
    if args.stage == "score-report":
        return score_report(args)
    if args.stage == "check-derived":
        return check_derived(args)
    if args.nparts > 1:
        os.makedirs(os.path.join(args.work, "parts"), exist_ok=True)
    cfg = dict(phi_window=args.phi_window, trk_pt_min=args.trk_pt_min, fsig_min=args.fsig_min, hlt=args.hlt,
               step=args.step, data_frac=args.data_frac, run_split=RUN_SPLIT)
    stats = json.load(open(os.path.join(args.train_set, "stats.json")))
    names = stats["features"]
    files = list_files(args.flat_dir, args.data, args.mc)
    samples = sorted({s for _, s, _ in files})
    print(f"{len(files)} files from {len(samples)} samples: {samples}")
    if not any(not d for _, _, d in files):
        sys.exit("no MC files found (--mc)")
    if args.nparts > 1:
        files = files[args.part::args.nparts]
        print(f"part {args.part} of {args.nparts}: {len(files)} files")
    {"fit": stage1, "hist": stage2, "score": stage_score}[args.stage](args, cfg, names, files)


if __name__ == "__main__":
    main()
