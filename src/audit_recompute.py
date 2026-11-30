"""Unanchored audit (skill section 4, check 4): recompute the headline numbers from the raw saved logits with
independently written metric code. Does not read results/metrics_long.csv or reuse evaluate.py's metrics.

Re-implemented here: splits (from data/splits.parquet), Platt scaling (scikit-learn, unpenalised),
intercept matching (bisection), ECE (equal-mass bins), NLL, calibration-in-the-large.
Reused from the method itself: the PDC family selection (calibration.cv_select / LogFit), because it *is* the method.
Output: results/audit_recompute.csv and a printed comparison with the numbers quoted in the paper.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from calibration import LogFit, cv_select  # noqa: E402  (the PDC method itself)

ROOT = Path(__file__).resolve().parents[1]
G = {}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ece(p, y, bins=15):
    o = np.argsort(p, kind="stable")
    return sum(abs(p[b].mean() - y[b].mean()) * len(b) for b in np.array_split(o, bins)) / len(p)


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def citl(p, y):
    """Intercept b of logit P(y=1) = logit(p) + b, by Newton iterations (fixed slope 1)."""
    off = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    b = 0.0
    for _ in range(50):
        q = sig(off + b)
        b -= (q - y).sum() / max((q * (1 - q)).sum(), 1e-12)
    return b


def match(s, pi):
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if sig(s + mid).mean() > pi:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def init():
    f = pd.read_parquet(ROOT / "data" / "hourly.parquet", columns=["pid", "hosp", "y"])
    G["y"] = f.y.to_numpy().astype(float); G["pid"] = f.pid.to_numpy(); G["hosp"] = f.hosp.to_numpy()
    G["sp"] = pd.read_parquet(ROOT / "data" / "splits.parquet")


def rows(seed):
    lab = pd.Series(G["pid"]).map(G["sp"][G["sp"].seed == seed].set_index("pid")["split"]).to_numpy()
    return {(s, h): np.flatnonzero((lab == s) & (G["hosp"] == h)) for s in ("cal", "test") for h in "AB"}


def one(path):
    z = np.load(path); meta = json.loads(str(z["meta"]))
    S = meta["src"]; T = "B" if S == "A" else "A"; r = rows(meta["seed"]); y = G["y"]
    zc, yc = z[f"z_cal_{S}"].astype(float), y[r[("cal", S)]]
    zt, yt = z[f"z_test_{T}"].astype(float), y[r[("test", T)]]
    zu, pi_t = z[f"z_cal_{T}"].astype(float), y[r[("cal", T)]].mean()
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(zc[:, None], yc)
    platt = lr.predict_proba(zt[:, None])[:, 1]
    fam, _ = cv_select(zc, yc); g = LogFit(fam).fit(zc, yc)
    pdcm = sig(g.logit(zt) + match(g.logit(zu), pi_t))
    pc = yc.mean()
    pdck = sig(g.logit(zt) - np.log(pc / (1 - pc)) + np.log(pi_t / (1 - pi_t)))
    out = dict(model=meta["model"], remedy=meta["remedy"], src=S, seed=meta["seed"], family=fam)
    for name, p in (("platt", platt), ("pdc_m", pdcm), ("pdc_k", pdck)):
        out.update({f"{name}_ece": ece(p, yt), f"{name}_nll": nll(p, yt), f"{name}_citl": citl(p, yt)})
    return out


if __name__ == "__main__":
    files = sorted(str(p) for p in (ROOT / "results" / "runs").glob("*.npz"))
    with Pool(6, initializer=init) as pool:
        res = pd.DataFrame(pool.map(one, files, chunksize=4))
    res.to_csv(ROOT / "results" / "audit_recompute.csv", index=False)
    m = res.groupby("model")[[c for c in res.columns if c.endswith(("_ece", "_nll"))]].mean()
    a = res.assign(**{c: res[c].abs() for c in res.columns if c.endswith("_citl")}).groupby("model")[
        ["platt_citl", "pdc_m_citl", "pdc_k_citl"]].mean()
    print(m.round(4)); print("mean |CITL|"); print(a.round(3))
    for mod in ("gbm", "mlp"):
        g = res[res.model == mod]
        print(mod, "ECE reduction PDC-M vs Platt: %.0f%%" % (100 * (1 - g.pdc_m_ece.mean() / g.platt_ece.mean())),
              "| NLL PDC-M<Platt in %d/70, <PDC-K in %d/70" % ((g.pdc_m_nll < g.platt_nll).sum(), (g.pdc_m_nll < g.pdc_k_nll).sum()))
    print("PDC-K CITL by direction:"); print(res.groupby(["model", "src"]).pdc_k_citl.mean().round(2))
    print("PDC-M CITL by direction:"); print(res.groupby(["model", "src"]).pdc_m_citl.mean().round(3))
