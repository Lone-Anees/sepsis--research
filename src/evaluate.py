"""Evaluate every saved run: calibrators fitted at the source hospital, tested internally and at the other hospital.

Settings per run (source hospital S, target hospital T):
  internal : calibrators fit on S-cal, tested on S-test; known prior = S-cal prevalence.
  external : same calibrators, tested on T-test; known prior = T-cal prevalence (the deployment hospital's
             historical sepsis-hour rate; no T labels are used by any calibrator except the reference rows).
             EM variants estimate the prior from the unlabelled T-test logits.
  external_qX : external, with deployment patients resampled to a septic-patient fraction X (stress test that adds a
             larger prevalence shift on top of the real hospital shift); same calibrators, prior and pool resampled alike.
  -M calibrators (platt_m, pdc_m; label-free): source-fitted map, intercept re-set so that the mean predicted risk on
             unlabelled deployment rows equals the deployment prior. Unlike -K, no label-shift assumption is needed.
  reference rows (external only, use T labels): tgt_platt / tgt_pdc = Platt / PDC family refitted on labelled T-cal.
             These bound what any 1-D recalibration can reach and are used to split the external error into a
             prevalence part and a residual (covariate / concept) part.
Metrics: hourly ECE, NLL, Brier, slope, CITL, AUROC, AUPRC, NEC at the Bayes threshold t*, net benefit at t*;
patient-level alarm metrics at t*; normalised PhysioNet 2019 utility at t*.
Output: results/metrics_long.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).parent))
from calibration import Calibrators, LogFit, cv_select, em_prior, metrics, _fit_affine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import os
DATA = ROOT / "data" / os.environ.get("SEPSIS_DATA", "")
RES = ROOT / "results" / os.environ.get("SEPSIS_DATA", "")
RUNS = RES / "runs"
COST_FN = 19.0  # c_FN / c_FP = 19  ->  Bayes threshold t* = 1/20 = 0.05 on calibrated hourly risk
T_STAR = 1.0 / (1.0 + COST_FN)
CALS = ["none", "ts", "platt", "iso", "pc", "platt_k", "platt_em", "pdc_k", "pdc_em", "bal_k", "bal_em"]


# ----------------------------------------------------------------------------- PhysioNet 2019 utility (vectorised)
def utility_rows(d, septic, pred):
    """Per-row utility, identical to compute_prediction_utility of the official evaluation-2019 code.
    d = t - t_sepsis (t_sepsis = first positive label hour + 6), septic = patient ever septic, pred in {0,1}."""
    u = np.zeros(len(d))
    s = septic.astype(bool); p = pred.astype(bool)
    early = s & (d <= -6); late = s & (d > -6) & (d <= 3)
    u[early & p] = np.maximum(d[early & p] / 6.0 + 2.0, -0.05)
    u[late & p] = -d[late & p] / 9.0 + 1.0 / 3.0
    u[late & ~p] = -2.0 / 9.0 * d[late & ~p] - 4.0 / 3.0
    u[~s & p] = -0.05
    return u


def utility_norm(d, septic, pred):
    best = np.zeros(len(d), int); best[septic.astype(bool) & (d >= -12) & (d <= 3)] = 1
    uo, ub, ui = (utility_rows(d, septic, x).sum() for x in (pred, best, np.zeros(len(d), int)))
    return float((uo - ui) / (ub - ui))


# ----------------------------------------------------------------------------- patient-level alarms
def patient_alarms(pid, y, d, septic, alert):
    """Patient is alerted if any hour alerts; a septic patient counts as detected only if an alert fires no later
    than 3 h after clinical onset (d <= 3), the challenge's last useful hour."""
    df = pd.DataFrame({"pid": pid, "septic": septic, "a": alert, "useful": alert & (~septic.astype(bool) | (d <= 3))})
    g = df.groupby("pid").agg(septic=("septic", "max"), a=("a", "max"), useful=("useful", "max"))
    sep = g.septic == 1
    det = int((g.useful & sep).sum()); fa = int((g.a & ~sep).sum())
    return {"pat_sens": det / max(sep.sum(), 1), "pat_fa_rate": fa / max((~sep).sum(), 1),
            "alerted_per_detected": (int(g.a.sum()) / det) if det else np.nan,
            "alert_hours_per_patient_day": float(alert.mean() * 24)}


def full_metrics(p, y, pid, d, septic):
    m = metrics(p, y, cost_fn=COST_FN)
    a = p >= T_STAR
    n = len(y); tp = np.sum(a & (y == 1)); fp = np.sum(a & (y == 0))
    m["net_benefit"] = float(tp / n - fp / n * T_STAR / (1 - T_STAR))
    m["alert_rate"] = float(a.mean())
    m["utility"] = utility_norm(d, septic, a.astype(int))
    m.update(patient_alarms(pid, y, d, septic, a))
    return m


# ----------------------------------------------------------------------------- bookkeeping
def tables():
    f = pd.read_parquet(DATA / "hourly.parquet", columns=["pid", "hosp", "y"])
    sp = pd.read_parquet(DATA / "splits.parquet")
    hour = f.groupby("pid", sort=False).cumcount().to_numpy()
    first = f[f.y == 1].groupby("pid").apply(lambda g: g.index.min(), include_groups=False)
    first_hour = pd.Series(hour[first.values], index=first.index)
    ts = f.pid.map(first_hour + 6).to_numpy(dtype=float)
    septic = (~np.isnan(ts)).astype(np.int8)
    d = np.where(septic == 1, hour - ts, -1e9)
    return f, sp, d, septic


def rows_for(f, sp, seed):
    lab = f.pid.map(sp[sp.seed == seed].set_index("pid")["split"]).to_numpy()
    hosp = f.hosp.to_numpy()
    return {(s, h): np.flatnonzero((lab == s) & (hosp == h)) for s in ("val", "cal", "test") for h in "AB"}


def matched_intercept(s_unl, pi):
    """Label-free intercept b with mean(sigmoid(s + b)) = pi over unlabelled deployment rows ("-M" calibrators)."""
    return brentq(lambda b: expit(s_unl + b).mean() - pi, -30, 30)


def patient_resample(idx, pid, septic, q, rng):
    """Rows of a patient-level subsample whose fraction of septic patients is q (largest such sample)."""
    pat = pd.DataFrame({"pid": pid[idx], "s": septic[idx]}).drop_duplicates("pid")
    sep, non = pat.pid[pat.s == 1].to_numpy(), pat.pid[pat.s == 0].to_numpy()
    if q >= len(sep) / len(pat):
        n_non = int(round(len(sep) * (1 - q) / q)); keep = np.r_[sep, rng.choice(non, n_non, replace=False)]
    else:
        n_sep = int(round(len(non) * q / (1 - q))); keep = np.r_[rng.choice(sep, n_sep, replace=False), non]
    return idx[np.isin(pid[idx], keep)]


SHIFT_Q = (0.03, 0.15)  # simulated septic-patient fractions at the deployment hospital (native: A 8.8%, B 5.7%)


def evaluate_run(path, f, sp, d, septic, rows):
    y_all, pid_all = f.y.to_numpy(np.int8), f.pid.to_numpy()
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    S = meta["src"]; T = "B" if S == "A" else "A"
    zc, yc = z[f"z_cal_{S}"].astype(float), y_all[rows[("cal", S)]]
    cal = Calibrators(zc, yc, meta["nominal_prior"])
    base = dict(model=meta["model"], remedy=meta["remedy"], src=S, seed=meta["seed"], family=cal.family)
    # map each row index of the full table to its position inside the saved logit arrays
    pos = {}
    for (s_, h_), r_ in rows.items():
        if s_ in ("cal", "test"):
            pos[(s_, h_)] = pd.Series(np.arange(len(r_)), index=r_)
    rng = np.random.default_rng(10_000 + meta["seed"])
    settings = [("internal", S, None), ("external", T, None)] + [(f"external_q{q:.2f}", T, q) for q in SHIFT_Q]
    out = []
    for setting, H, q in settings:
        r_test, r_pool = rows[("test", H)], rows[("cal", H)]
        if q is not None:
            r_test = patient_resample(r_test, pid_all, septic, q, rng)
            r_pool = patient_resample(r_pool, pid_all, septic, q, rng)
        zt = z[f"z_test_{H}"][pos[("test", H)][r_test].to_numpy()].astype(float)
        zu = z[f"z_cal_{H}"][pos[("cal", H)][r_pool].to_numpy()].astype(float)   # deployment rows, labels unused
        yt, yu = y_all[r_test], y_all[r_pool]
        pi_known = float(yu.mean())  # the deployment hospital's historical sepsis-hour rate
        preds = {c: cal.predict(c, zt, pi_known) for c in CALS}
        s_platt = lambda q_: cal.platt[0] * q_ + cal.platt[1]
        preds["platt_m"] = expit(s_platt(zt) + matched_intercept(s_platt(zu), pi_known))
        preds["pdc_m"] = expit(cal.flex.logit(zt) + matched_intercept(cal.flex.logit(zu), pi_known))
        if setting != "internal":  # references: refit on LABELLED deployment rows (upper bound, not label-free)
            ref_platt = _fit_affine(zu, yu)
            ref_fam, _ = cv_select(zu, yu)
            ref_flex = LogFit(ref_fam).fit(zu, yu)
            preds["tgt_platt"] = expit(ref_platt[0] * zt + ref_platt[1])
            preds["tgt_pdc"] = expit(ref_flex.logit(zt))
        pi_em = em_prior(cal.flex.logit(zt) - logit(cal.pi_c), cal.pi_c)
        for c, p in preds.items():
            p = np.clip(p, 1e-6, 1 - 1e-6)
            m = full_metrics(p, yt, pid_all[r_test], d[r_test], septic[r_test])
            out.append({**base, "setting": setting, "calibrator": c, "pi_cal": cal.pi_c, "pi_known": pi_known,
                        "pi_test": float(yt.mean()), "pi_em_pdc": pi_em, "n_test_rows": len(yt), **m})
    return out


_W = {}


def _init():
    f, sp, d, septic = tables()
    _W.update(f=f, sp=sp, d=d, septic=septic, rows={})


def _work(path):
    w = _W
    seed = int(Path(path).stem.split("_s")[-1])
    if seed not in w["rows"]:
        w["rows"] = {seed: rows_for(w["f"], w["sp"], seed)}
    res = evaluate_run(path, w["f"], w["sp"], w["d"], w["septic"], w["rows"][seed])
    print(Path(path).stem, flush=True)
    return res


def main(only=None, workers=4):
    from multiprocessing import Pool
    files = [str(p) for p in sorted(RUNS.glob("*.npz")) if not only or p.stem.split("_")[0] in only]
    files.sort(key=lambda s: int(Path(s).stem.split("_s")[-1]))  # group by seed so workers reuse row maps
    with Pool(workers, initializer=_init) as pool:
        out = [r for res in pool.imap(_work, files, chunksize=4) for r in res]
    df = pd.DataFrame(out)
    dst = RES / "metrics_long.csv"
    if only and dst.exists():
        old = pd.read_csv(dst)
        df = pd.concat([old[~old.model.isin(only)], df], ignore_index=True)
    df.to_csv(dst, index=False)
    print("rows", len(df))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
