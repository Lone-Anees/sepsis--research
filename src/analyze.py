"""Tables and paired tests for RQ1 (calibration across hospitals) and RQ2 (alarms / decisions).

Unit of analysis for tests: one trained model (model x remedy x source hospital x seed); n = 70 per model family.
Paired two-sided Wilcoxon signed-rank tests, Holm correction within each family of comparisons.
Outputs: results/tables/*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / __import__("os").environ.get("SEPSIS_DATA", "") / "tables"
OUT.mkdir(parents=True, exist_ok=True)
KEY = ["model", "remedy", "src", "seed"]
CAL_MAIN = ["none", "platt", "iso", "platt_k", "pdc_k", "platt_em", "pdc_em", "platt_m", "pdc_m", "tgt_platt", "tgt_pdc"]
CAL_METRICS = ["ece", "nll", "brier", "slope", "citl", "roc_auc", "pr_auc"]
DEC_METRICS = ["nec", "net_benefit", "utility", "pat_sens", "pat_fa_rate", "alerted_per_detected", "alert_rate"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def paired(df, a, b, metrics, setting, by_model=True):
    rows = []
    for model, g in (df.groupby("model") if by_model else [("all", df)]):
        g = g[g.setting == setting]
        A = g[g.calibrator == a].set_index(KEY); B = g[g.calibrator == b].set_index(KEY)
        idx = A.index.intersection(B.index)
        for m in metrics:
            x, y = A.loc[idx, m].to_numpy(), B.loc[idx, m].to_numpy()
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            p = wilcoxon(x, y).pvalue if len(x) > 5 and np.any(x != y) else np.nan
            better = np.mean(np.abs(x - 1) < np.abs(y - 1)) if m == "slope" else (
                np.mean(np.abs(x) < np.abs(y)) if m == "citl" else (
                    np.mean(x > y) if m in ("roc_auc", "pr_auc", "net_benefit", "utility", "pat_sens") else np.mean(x < y)))
            rows.append(dict(model=model, setting=setting, a=a, b=b, metric=m, n=len(x), mean_a=x.mean(),
                             mean_b=y.mean(), a_better_frac=better, p=p))
    return rows


def main():
    d = pd.read_csv(ROOT / "results" / __import__("os").environ.get("SEPSIS_DATA", "") / "metrics_long.csv")
    d["abs_citl"] = d.citl.abs(); d["slope_err"] = (d.slope - 1).abs()
    settings = ["internal", "external", "external_q0.03", "external_q0.15"]
    # ---- RQ1: calibrator x setting, mean over remedies and seeds
    t1 = (d[d.calibrator.isin(CAL_MAIN)].groupby(["model", "setting", "calibrator"])
          [CAL_METRICS + ["abs_citl", "slope_err"]].mean().round(4))
    t1.to_csv(OUT / "rq1_calibrators.csv"); print(t1.loc[(slice(None), "external"), ["ece", "nll", "slope", "citl"]])
    # error split on the native external setting: how much of the platt -> target-refit gap a label-free prior step closes
    rows = []
    for (model, setting), g in d[d.setting.str.startswith("external")].groupby(["model", "setting"]):
        m = g.groupby("calibrator")[["nll", "ece", "abs_citl"]].mean()
        for met in ["nll", "ece", "abs_citl"]:
            gap = m.loc["platt", met] - m.loc["tgt_pdc", met]
            for c in ["platt_k", "pdc_k", "platt_m", "pdc_m", "platt_em", "pdc_em"]:
                rows.append(dict(model=model, setting=setting, metric=met, calibrator=c, total_gap=gap,
                                 closed=(m.loc["platt", met] - m.loc[c, met]) / gap if gap else np.nan))
    pd.DataFrame(rows).round(4).to_csv(OUT / "rq1_gap_closed.csv", index=False)
    # EM accuracy
    em = d[d.calibrator == "pdc_k"].groupby(["model", "setting"]).apply(
        lambda g: pd.Series({"pi_true": g.pi_test.mean(), "pi_known": g.pi_known.mean(), "pi_em": g.pi_em_pdc.mean(),
                             "em_collapsed_frac": (g.pi_em_pdc < 1e-4).mean(),
                             "em_rel_err": (abs(g.pi_em_pdc - g.pi_test) / g.pi_test).mean()}), include_groups=False)
    em.round(4).to_csv(OUT / "rq1_em.csv"); print(em.round(4))
    # tests
    tests = []
    for s in settings:
        for a, b in [("pdc_m", "platt"), ("pdc_m", "platt_k"), ("pdc_m", "pdc_k"), ("pdc_k", "platt"),
                     ("platt_m", "platt"), ("pdc_m", "platt_m"), ("pdc_k", "platt_k")]:
            tests += paired(d, a, b, ["nll", "ece", "brier", "abs_citl", "slope_err"], s)
    t = pd.DataFrame(tests)
    t["p_holm"] = t.groupby(["model", "setting"]).p.transform(holm)
    t.round(5).to_csv(OUT / "rq1_tests.csv", index=False)
    # ---- RQ2: remedies x calibrator at the deployment hospital
    t2 = (d[d.calibrator.isin(["none", "platt", "pdc_k", "pdc_m", "tgt_pdc"])]
          .groupby(["model", "setting", "remedy", "calibrator"])[DEC_METRICS + ["roc_auc", "pr_auc", "nll"]].mean().round(4))
    t2.to_csv(OUT / "rq2_remedies.csv")
    tests = []
    for s in settings:
        for model, g in d[(d.setting == s)].groupby("model"):
            erm = g[(g.remedy == "erm") & (g.calibrator == "platt")].set_index(["src", "seed"])
            for rem in ["cw", "ros", "rus", "smote", "focal", "la", "erm"]:
                for cal in ["platt", "pdc_m"]:
                    if rem == "erm" and cal == "platt":
                        continue
                    x = g[(g.remedy == rem) & (g.calibrator == cal)].set_index(["src", "seed"])
                    idx = x.index.intersection(erm.index)
                    for m in ["nec", "net_benefit", "utility", "nll", "pr_auc", "roc_auc"]:
                        a, b = x.loc[idx, m].to_numpy(), erm.loc[idx, m].to_numpy()
                        p = wilcoxon(a, b).pvalue if np.any(a != b) else np.nan
                        tests.append(dict(model=model, setting=s, remedy=rem, calibrator=cal, metric=m, n=len(a),
                                          mean=a.mean(), mean_erm_platt=b.mean(), p=p))
    t = pd.DataFrame(tests)
    t["p_holm"] = t.groupby(["model", "setting"]).p.transform(holm)
    t.round(5).to_csv(OUT / "rq2_tests.csv", index=False)
    # per direction (A->B vs B->A): the label-shift assumption can hold in one direction and fail in the other
    t3 = (d[d.setting.str.startswith("external") & d.calibrator.isin(CAL_MAIN)]
          .groupby(["model", "setting", "src", "calibrator"])[["ece", "nll", "citl", "slope"]].mean().round(4))
    t3.to_csv(OUT / "rq1_by_direction.csv")
    # decision metrics: label-free calibrators against source Platt, per trained model
    tests = []
    for s in settings:
        for a, b in [("pdc_m", "platt"), ("pdc_m", "pdc_k"), ("platt", "none"), ("pdc_m", "tgt_pdc")]:
            tests += paired(d, a, b, ["nec", "net_benefit", "utility", "pat_sens", "pat_fa_rate", "alert_rate"], s)
    t = pd.DataFrame(tests)
    t["p_holm"] = t.groupby(["model", "setting"]).p.transform(holm)
    t.round(5).to_csv(OUT / "rq2_calibrator_tests.csv", index=False)
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
