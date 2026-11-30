"""Train one model (LightGBM or MLP) with one imbalance remedy at one source hospital, save logits for both hospitals.

Usage: python src/train.py --model gbm|mlp --remedy erm|cw|ros|rus|smote|focal|la --src A|B --seed 0..4
       python src/train.py --grid gbm|mlp      (runs every missing combination)

Saved to results/runs/{model}_{remedy}_{src}_s{seed}.npz:
  z_<split>_<hosp> : raw logit for every hourly row of that split (cal and test of both hospitals; val of source)
  meta             : training prior, nominal prior of the remedy, seconds, best iteration
Row order = order of data/hourly.parquet restricted to the split's patients (reconstructable from splits.parquet).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
import os
DATA = ROOT / "data" / os.environ.get("SEPSIS_DATA", "")
RES = ROOT / "results" / os.environ.get("SEPSIS_DATA", "")
OUT = RES / "runs"
OUT.mkdir(parents=True, exist_ok=True)
REMEDIES = ["erm", "cw", "ros", "rus", "smote", "focal", "la"]
GAMMA = 2.0  # focal-loss focusing parameter (Lin et al. 2017 default)
TAU = 1.0    # logit-adjustment strength (Menon et al. 2021 default)

_cache = {}
HISTORY = []  # per-epoch MLP learning curve of the last call (used by src/extras.py)


def load():
    if not _cache:
        f = pd.read_parquet(DATA / "hourly.parquet")
        sp = pd.read_parquet(DATA / "splits.parquet")
        feats = [c for c in f.columns if c not in ("pid", "hosp", "ICULOS", "y")]
        _cache.update(f=f, sp=sp, feats=feats, X=f[feats].to_numpy(np.float32), y=f.y.to_numpy(np.int8))
    return _cache


def split_rows(seed):
    c = load()
    sp = c["sp"][c["sp"].seed == seed].set_index("pid")["split"]
    lab = c["f"].pid.map(sp).to_numpy()
    hosp = c["f"].hosp.to_numpy()
    return {(s, h): np.flatnonzero((lab == s) & (hosp == h)) for s in ("train", "val", "cal", "test") for h in "AB"}


def resample(X, y, remedy, rng, med):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if remedy == "ros":
        idx = np.concatenate([neg, rng.choice(pos, len(neg), replace=True)])
    elif remedy == "rus":
        idx = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
    elif remedy == "smote":
        from imblearn.over_sampling import SMOTE
        Xi = np.where(np.isnan(X), med, X) if np.isnan(X).any() else X  # SMOTE needs complete rows
        Xs, ys = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=int(rng.integers(1 << 30))).fit_resample(Xi, y)
        return Xs.astype(np.float32), ys.astype(np.int8)
    else:
        return X, y
    rng.shuffle(idx)
    return X[idx], y[idx]


# ----------------------------------------------------------------------------- LightGBM
def focal_obj(gamma):
    def grad(z, y):
        p = expit(z)
        g1 = gamma * p * (1 - p) ** gamma * np.log(np.clip(p, 1e-12, 1)) - (1 - p) ** (gamma + 1)
        g0 = p ** (gamma + 1) - gamma * (1 - p) * p ** gamma * np.log(np.clip(1 - p, 1e-12, 1))
        return np.where(y == 1, g1, g0)

    def obj(z, data):
        # exact focal gradient; the exact focal Hessian is near zero or negative for confident examples, which makes
        # Newton leaf values explode (seen in smoke tests: logits > 200). We use the cross-entropy curvature p(1-p)
        # as a positive surrogate Hessian: the fixed point (zero gradient) is still the focal-loss minimiser.
        y = data.get_label()
        p = expit(z)
        return grad(z, y), np.maximum(p * (1 - p), 1e-6)
    return obj


def train_gbm(Xtr, ytr, Xva, yva, remedy, seed, pi):
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  metric="auc", verbose=-1, seed=seed, num_threads=8)
    w = None
    init_tr = init_va = None
    if remedy == "cw":
        w = np.where(ytr == 1, 0.5 / pi, 0.5 / (1 - pi)).astype(np.float32)
    if remedy == "la":  # logit adjustment: train f + tau*logit(pi), predict f
        init_tr = np.full(len(ytr), TAU * logit(pi)); init_va = np.full(len(yva), TAU * logit(pi))
    if remedy == "focal":
        params["objective"] = focal_obj(GAMMA)
        init_tr = np.full(len(ytr), logit(pi)); init_va = np.full(len(yva), logit(pi))
    dtr = lgb.Dataset(Xtr, ytr, weight=w, init_score=init_tr, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, init_score=init_va, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    # focal: init_score is a fixed offset that predict() does not add back; add it so logits are on the model's scale
    off = logit(pi) if remedy == "focal" else 0.0
    return (lambda X: bst.predict(X, raw_score=True, num_iteration=bst.best_iteration) + off), bst.best_iteration


# ----------------------------------------------------------------------------- MLP
def train_mlp(Xtr, ytr, Xva, yva, remedy, seed, pi, prep):
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.tensor(Xtr, device=dev); yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xv = torch.tensor(prep(Xva), device=dev)
    d = Xt.shape[1]
    net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.ReLU(),
                        nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    with torch.no_grad():
        net[-1].bias.fill_(float(logit(pi)) if remedy in ("erm", "focal") else 0.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    wpos, wneg = (0.5 / pi, 0.5 / (1 - pi)) if remedy == "cw" else (1.0, 1.0)
    shift = TAU * float(logit(pi)) if remedy == "la" else 0.0

    def loss_fn(z, y):
        if remedy == "focal":
            p = torch.sigmoid(z)
            ce = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
            pt = torch.where(y == 1, p, 1 - p)
            return ((1 - pt) ** GAMMA * ce).mean()
        w = torch.where(y == 1, torch.tensor(wpos, device=dev), torch.tensor(wneg, device=dev))
        return (w * nn.functional.binary_cross_entropy_with_logits(z + shift, y, reduction="none")).mean()

    def predict(X):
        net.eval(); out = []
        with torch.no_grad():
            Xg = torch.tensor(prep(X), device=dev) if not torch.is_tensor(X) else X
            for i in range(0, len(Xg), 65536):
                out.append(net(Xg[i:i + 65536]).squeeze(1).float().cpu().numpy())
        net.train()
        return np.concatenate(out)

    best, best_state, bad, n, bs = -1, None, 0, len(yt), 4096
    HISTORY.clear()
    for ep in range(30):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(net(Xt[b]).squeeze(1), yt[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        auc = roc_auc_score(yva, predict(Xv))
        HISTORY.append({"epoch": ep + 1, "train_loss": tot / n, "val_auroc": auc})  # learning curve (logging only)
        if auc > best + 1e-4:
            best, bad, best_ep = auc, 0, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(best_state)
    del Xt, yt
    return predict, best_ep


def make_prep(Xtr):
    """Median imputation + missing indicators + standardisation (fitted on the source training rows)."""
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xi = np.where(np.isnan(Xtr), med, Xtr)
    mu, sd = Xi.mean(0), Xi.std(0) + 1e-6
    miss_cols = np.flatnonzero(np.isnan(Xtr).mean(0) > 0.001)

    def prep(X):
        m = np.isnan(X[:, miss_cols]).astype(np.float32)
        Z = (np.where(np.isnan(X), med, X) - mu) / sd
        return np.clip(np.c_[Z, m], -10, 10).astype(np.float32)
    return med, prep


def run(model, remedy, src, seed):
    path = OUT / f"{model}_{remedy}_{src}_s{seed}.npz"
    if path.exists():
        return
    c = load(); rows = split_rows(seed); X, y = c["X"], c["y"]
    tr, va = rows[("train", src)], rows[("val", src)]
    pi = float(y[tr].mean())
    rng = np.random.default_rng(seed)
    med, prep = make_prep(X[tr])
    t0 = time.time()
    if model == "gbm":
        # SMOTE needs complete rows, so for gbm+smote every split is median-imputed the same way
        imp = (lambda A: np.where(np.isnan(A), med, A).astype(np.float32)) if remedy == "smote" else (lambda A: A)
        Xtr, ytr = resample(imp(X[tr]), y[tr], remedy, rng, med)
        pred0, it = train_gbm(Xtr, ytr, imp(X[va]), y[va], remedy, seed, pi)
        pred = lambda A: pred0(imp(A))
    else:
        # MLP: resampling (incl. SMOTE) happens in the preprocessed space (imputed, indicators, standardised)
        Xtr, ytr = resample(prep(X[tr]), y[tr], remedy, rng, med)
        pred, it = train_mlp(Xtr, ytr, X[va], y[va], remedy, seed, pi, prep)
    secs = time.time() - t0
    del Xtr, ytr
    out = {}
    for s in ("val", "cal", "test"):
        for h in "AB":
            if s == "val" and h != src:
                continue
            out[f"z_{s}_{h}"] = pred(X[rows[(s, h)]]).astype(np.float32)
    nominal = pi if remedy in ("erm", "focal") else 0.5
    meta = dict(model=model, remedy=remedy, src=src, seed=seed, pi_train=pi, nominal_prior=nominal,
                secs=secs, best_iter=int(it))
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    print(json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid"); ap.add_argument("--model"); ap.add_argument("--remedy")
    ap.add_argument("--src"); ap.add_argument("--seed", type=int)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    if a.grid:
        for seed in range(a.seeds):
            for src in "AB":
                for rem in REMEDIES:
                    run(a.grid, rem, src, seed)
    else:
        run(a.model, a.remedy, a.src, a.seed)


if __name__ == "__main__":
    main()
