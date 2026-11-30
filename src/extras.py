"""Additional results required by the paper format:
  1. learning curves (LightGBM and MLP, ERM, seed 0, both source hospitals; re-trained with logging, same settings)
  2. confusion matrices at t* = 0.05 at the deployment hospital (Platt vs PDC-M vs labelled refit)
  3. example outputs: hourly risk trajectories of one detected septic stay, one missed septic stay and one false alarm
  4. dataset sample figure: one septic stay's vital signs, measurement pattern and label window
  5. explainability of the hospital shift: hospital classifier on the features + feature-group importance
Outputs: manuscript/figures/*.pdf, results/extras.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as E  # noqa: E402
import train as TR  # noqa: E402
from calibration import Calibrators, LogFit, cv_select  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "manuscript" / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T_STAR = E.T_STAR
OUT = {}


def group_of(c):
    if c.endswith("_since"):
        return "Time since last measurement"
    if any(c.endswith(s) for s in ("_mean6", "_std6", "_min6", "_max6", "_d6")):
        return "6-h vital-sign trends"
    if c in ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime"):
        return "Demographics / admission"
    return "Last observed values"


# ----------------------------------------------------------------------------- 1. learning curves
def learning_curves():
    import lightgbm as lgb
    c = TR.load(); X, y = c["X"], c["y"]; rows = TR.split_rows(0)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    curves = {}
    for S, col in (("A", "#3182bd"), ("B", "#d95f02")):
        tr, va = rows[("train", S)], rows[("val", S)]; pi = float(y[tr].mean())
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric=["auc", "binary_logloss"], verbose=-1,
                      seed=0, num_threads=8)
        rec = {}
        dtr = lgb.Dataset(X[tr], y[tr]); dva = lgb.Dataset(X[va], y[va], reference=dtr)
        bst = lgb.train(params, dtr, 2000, valid_sets=[dtr, dva], valid_names=["train", "val"],
                        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False), lgb.record_evaluation(rec)])
        it = np.arange(1, len(rec["val"]["auc"]) + 1)
        axes[0].plot(it, rec["train"]["binary_logloss"], color=col, ls="--", lw=1, label=f"train ({S})")
        axes[0].plot(it, rec["val"]["binary_logloss"], color=col, lw=1, label=f"validation ({S})")
        axes[1].plot(it, rec["val"]["auc"], color=col, lw=1, label=f"source {S}")
        axes[1].axvline(bst.best_iteration, color=col, ls=":", lw=0.8)
        med, prep = TR.make_prep(X[tr])
        TR.train_mlp(prep(X[tr]), y[tr], X[va], y[va], "erm", 0, pi, prep)
        h = pd.DataFrame(TR.HISTORY)
        axes[2].plot(h.epoch, h.val_auroc, "o-", ms=2.5, color=col, lw=1, label=f"val AUROC ({S})")
        ax2 = axes[2].twinx() if S == "A" else ax2
        ax2.plot(h.epoch, h.train_loss, "s--", ms=2, color=col, lw=0.8, alpha=0.7)
        curves[S] = dict(gbm_best_iter=int(bst.best_iteration), gbm_val_auc=float(max(rec["val"]["auc"])),
                         mlp_epochs=int(len(h)), mlp_best_val_auc=float(h.val_auroc.max()),
                         mlp_best_epoch=int(h.epoch[h.val_auroc.idxmax()]))
    axes[0].set(title="LightGBM: log loss", xlabel="Boosting round"); axes[0].legend(frameon=False, fontsize=6)
    axes[1].set(title="LightGBM: validation AUROC", xlabel="Boosting round"); axes[1].legend(frameon=False, fontsize=6)
    axes[2].set(title="MLP (circles: val AUROC,\nsquares: train loss)", xlabel="Epoch"); ax2.set_ylabel("train loss")
    axes[2].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "learning_curves.pdf"); plt.close(fig)
    OUT["learning_curves"] = curves


# ----------------------------------------------------------------------------- shared: one deployment
def deployment(model="gbm", remedy="erm", S="B", seed=0):
    f, sp, d, septic = E.tables(); y = f.y.to_numpy(); rows = E.rows_for(f, sp, seed)
    T = "B" if S == "A" else "A"
    z = np.load(ROOT / "results" / "runs" / f"{model}_{remedy}_{S}_s{seed}.npz")
    meta = json.loads(str(z["meta"]))
    cal = Calibrators(z[f"z_cal_{S}"].astype(float), y[rows[("cal", S)]], meta["nominal_prior"])
    zt, zu = z[f"z_test_{T}"].astype(float), z[f"z_cal_{T}"].astype(float)
    rt, ru = rows[("test", T)], rows[("cal", T)]
    yt, yu = y[rt], y[ru]
    pk = float(yu.mean())
    p = {"Platt (source)": cal.predict("platt", zt, pk),
         "PDC-M (label-free)": expit(cal.flex.logit(zt) + E.matched_intercept(cal.flex.logit(zu), pk))}
    fam, _ = cv_select(zu, yu); p["Target refit (labelled)"] = expit(LogFit(fam).fit(zu, yu).logit(zt))
    return dict(f=f, rt=rt, yt=yt, d=d, septic=septic, p=p, S=S, T=T)


# ----------------------------------------------------------------------------- 2. confusion matrices
def confusion():
    dep = deployment()
    yt = dep["yt"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    cm_out = {}
    for ax, (name, p) in zip(axes, dep["p"].items()):
        a = p >= T_STAR
        cm = np.array([[np.sum(~a & (yt == 0)), np.sum(a & (yt == 0))], [np.sum(~a & (yt == 1)), np.sum(a & (yt == 1))]])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] / cm[i].sum() > 0.6 else "black")
        ax.set_xticks([0, 1], ["no alert", "alert"]); ax.set_yticks([0, 1], ["negative hour", "positive hour"])
        ax.set_title(name, fontsize=8)
        cm_out[name] = cm.tolist()
    fig.tight_layout(); fig.savefig(FIG / "confusion.pdf"); plt.close(fig)
    OUT["confusion_gbm_erm_BtoA_s0"] = cm_out


# ----------------------------------------------------------------------------- 3. example outputs
def examples():
    dep = deployment()
    f, rt, d, septic = dep["f"], dep["rt"], dep["d"], dep["septic"]
    pid = f.pid.to_numpy()[rt]; dd = d[rt]; sep = septic[rt]; yt = dep["yt"]
    pm, pp = dep["p"]["PDC-M (label-free)"], dep["p"]["Platt (source)"]
    df = pd.DataFrame({"pid": pid, "d": dd, "sep": sep, "pm": pm, "pp": pp, "y": yt})
    g = df.groupby("pid")
    # detected septic: PDC-M alert at least 3 h before onset (d <= -3); missed septic: no PDC-M alert up to d <= 3;
    # false alarm: non-septic stay with a PDC-M alert. Choose stays of 30-80 h with the clearest pattern, deterministically.
    stats = g.agg(sep=("sep", "max"), n=("y", "size"), maxm=("pm", "max"))
    first_alert = df[(df.pm >= T_STAR)].groupby("pid").d.min()
    stats["first_alert_d"] = first_alert
    cand = stats[(stats.n >= 30) & (stats.n <= 80)]
    det = cand[(cand.sep == 1) & (cand.first_alert_d <= -3) & (cand.first_alert_d >= -12)].sort_values("maxm").index
    mis = cand[(cand.sep == 1) & (cand.maxm < T_STAR)].sort_values("maxm").index
    fa = cand[(cand.sep == 0) & (cand.maxm >= T_STAR)].sort_values("maxm").index
    picks = [("Septic stay, detected in time", det[len(det) // 2]), ("Septic stay, missed", mis[len(mis) // 2]),
             ("Non-septic stay, false alarm", fa[len(fa) // 2])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    ex = {}
    for ax, (title, p_) in zip(axes, picks):
        s = df[df.pid == p_].reset_index(drop=True)
        h = np.arange(len(s))
        ax.plot(h, s.pp, color="#7f7f7f", lw=1, label="Platt (source)")
        ax.plot(h, s.pm, color="#d95f02", lw=1.2, label="PDC-M")
        ax.axhline(T_STAR, color="k", ls=":", lw=0.8)
        if s.sep.iloc[0] == 1:
            onset = int(np.argmax(s.d.values >= 0)); lab = int(np.argmax(s.y.values == 1))
            ax.axvline(onset, color="#b2182b", lw=0.8); ax.axvspan(lab, len(s) - 1, color="#fddbc7", alpha=0.5, lw=0)
        ax.set_title(title, fontsize=8); ax.set_xlabel("ICU hour")
        ex[title] = dict(pid=str(p_), hours=int(len(s)), max_pdcm=float(s.pm.max()), max_platt=float(s.pp.max()))
    axes[0].set_ylabel("Predicted hourly risk"); axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "examples.pdf"); plt.close(fig)
    OUT["examples_gbm_erm_BtoA_s0"] = ex


# ----------------------------------------------------------------------------- 4. dataset sample figure
def sample_stay():
    raw = ROOT / "data" / "raw" / "training_setA"
    pick = None
    for fpath in sorted(raw.glob("p*.psv"))[:3000]:
        s = pd.read_csv(fpath, sep="|")
        if s.SepsisLabel.max() == 1 and 40 <= len(s) <= 70 and s.SepsisLabel.idxmax() >= 20:
            pick = (fpath.stem, s); break
    name, s = pick
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    h = np.arange(len(s))
    for v, col in [("HR", "#3182bd"), ("Resp", "#31a354"), ("MAP", "#756bb1"), ("Temp", "#d95f02")]:
        axes[0].plot(h, s[v], "o-", ms=1.8, lw=0.8, color=col, label=v)
    lab = int(s.SepsisLabel.idxmax())
    for ax in axes:
        ax.axvspan(lab, len(s) - 1, color="#fddbc7", alpha=0.5, lw=0); ax.axvline(lab + 6, color="#b2182b", lw=0.8)
    axes[0].legend(frameon=False, fontsize=6, ncol=4); axes[0].set_ylabel("Value")
    labs = ["Lactate", "WBC", "Creatinine", "pH", "FiO2", "Platelets"]
    for i, v in enumerate(labs):
        m = s[v].notna().values
        axes[1].scatter(h[m], np.full(m.sum(), i), s=6, color="k")
    axes[1].set_yticks(range(len(labs)), labs, fontsize=6); axes[1].set_xlabel("ICU hour")
    axes[0].set_title("Septic stay from hospital A: label positive from 6 h before onset (shaded); onset (red line)", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "sample_stay.pdf"); plt.close(fig)
    OUT["sample_stay"] = dict(pid=name, hours=int(len(s)), first_positive_hour=lab)


# ----------------------------------------------------------------------------- 5. explainability of the shift
def explain():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    c = TR.load(); X, y, feats = c["X"], c["y"], c["feats"]
    hosp = (c["f"].hosp.to_numpy() == "B").astype(int)
    rows = TR.split_rows(0)
    tr = np.r_[rows[("train", "A")], rows[("train", "B")]]; te = np.r_[rows[("test", "A")], rows[("test", "B")]]
    rng = np.random.default_rng(0); tr = rng.choice(tr, 300_000, replace=False)
    params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=100, verbose=-1, seed=0,
                  num_threads=8)
    clf = lgb.train(params, lgb.Dataset(X[tr], hosp[tr]), 200)
    auc_h = roc_auc_score(hosp[te], clf.predict(X[te]))
    gain = pd.Series(clf.feature_importance("gain"), index=feats)
    grp_h = gain.groupby(gain.index.map(group_of)).sum() / gain.sum()
    top_h = (gain / gain.sum()).sort_values(ascending=False).head(10)
    # same, restricted to septic-negative hours only: the shift among negatives (what breaks label shift)
    neg_tr, neg_te = tr[y[tr] == 0], te[y[te] == 0]
    clf0 = lgb.train(params, lgb.Dataset(X[neg_tr], hosp[neg_tr]), 200)
    auc_h0 = roc_auc_score(hosp[neg_te], clf0.predict(X[neg_te]))
    # sepsis models: feature-group share of gain (ERM LightGBM, seed 0, both sources), re-trained with run settings
    sep_groups = {}
    for S in "AB":
        trs, vas = rows[("train", S)], rows[("val", S)]
        bst = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric="auc",
                             verbose=-1, seed=0, num_threads=8), lgb.Dataset(X[trs], y[trs]), 2000,
                        valid_sets=[lgb.Dataset(X[vas], y[vas])], callbacks=[lgb.early_stopping(50, verbose=False)])
        gs = pd.Series(bst.feature_importance("gain"), index=feats)
        sep_groups[S] = (gs.groupby(gs.index.map(group_of)).sum() / gs.sum())
    groups = sorted(grp_h.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    xg = np.arange(len(groups)); w = 0.27
    axes[0].barh(xg - w, [grp_h[g] for g in groups], w, color="#7f7f7f", label="Hospital classifier")
    axes[0].barh(xg, [sep_groups["A"][g] for g in groups], w, color="#3182bd", label="Sepsis model (trained at A)")
    axes[0].barh(xg + w, [sep_groups["B"][g] for g in groups], w, color="#d95f02", label="Sepsis model (trained at B)")
    axes[0].set_yticks(xg, groups, fontsize=7); axes[0].set_xlabel("Share of total split gain")
    axes[0].legend(frameon=False, fontsize=6, loc="lower right")
    axes[1].barh(range(10)[::-1], top_h.values, color="#7f7f7f"); axes[1].set_yticks(range(10)[::-1], top_h.index, fontsize=6.5)
    axes[1].set_xlabel("Share of gain"); axes[1].set_title("Hospital classifier: top 10 features", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "explain_shift.pdf"); plt.close(fig)
    OUT["explain"] = dict(hospital_auroc_all=float(auc_h), hospital_auroc_negative_hours=float(auc_h0),
                          hospital_group_share=grp_h.round(4).to_dict(), hospital_top10=top_h.round(4).to_dict(),
                          sepsis_group_share={k: v.round(4).to_dict() for k, v in sep_groups.items()})


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["learning_curves", "confusion", "examples", "sample_stay", "explain"]
    path = ROOT / "results" / "extras.json"
    if path.exists():
        OUT.update(json.loads(path.read_text()))
    for j in jobs:
        globals()[j](); print("done", j, flush=True)
        path.write_text(json.dumps(OUT, indent=1))
