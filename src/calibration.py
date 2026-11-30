"""Post-hoc calibrators, the proposed Prior-Decoupled Calibration (PDC), and evaluation metrics.

All calibrators map a binary logit z (model log-odds) to a probability for a *target* prior.
Calibrators are fit on the calibration split, whose prevalence pi_c equals the training prevalence.

Decoupled pipeline: estimate the score log-likelihood ratio s(z) = logit P_c(y=1|z) - logit(pi_c)
on the calibration split, then deploy with sigma(s(z) + logit(pi_t)).
  platt_k / platt_em : s from affine Platt scaling (= BCTS+EM of Alexandari et al. for EM)
  pdc_k / pdc_em     : PROPOSED. s from a flexible family (affine | quadratic | beta) chosen by
                       stratified 5-fold CV log-loss on the calibration split only
  bal_k / bal_em     : ablation. affine s fitted with class-balanced weights (effective prior 1/2)
"-K" uses the known deployment prior; "-EM" estimates it from unlabelled deployment logits
(Saerens et al. 2002).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, log_expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

EPS = 1e-6


# ----------------------------------------------------------------------------- fitting helpers
def _fit_affine(z, y, w=None, fix_slope=False, no_bias=False):
    """Weighted logistic fit of y ~ sigmoid(a z + b). Returns (a, b)."""
    w = np.ones_like(z) if w is None else w
    def nll(p):
        a = 1.0 if fix_slope else p[0]
        b = 0.0 if no_bias else p[-1]
        s = a * z + b
        return np.sum(w * (np.logaddexp(0, s) - y * s)) / w.sum()
    x0 = [1.0, 0.0] if not (fix_slope or no_bias) else [0.0 if fix_slope else 1.0]
    r = minimize(nll, x0, method="L-BFGS-B")
    p = r.x
    a = 1.0 if fix_slope else p[0]
    b = 0.0 if no_bias else p[-1]
    return a, b


def balanced_weights(y):
    pi = y.mean()
    return np.where(y == 1, 0.5 / pi, 0.5 / (1 - pi))


def em_prior(s, pi0=0.5, iters=200, tol=1e-7):
    """Saerens et al. (2002) EM for the deployment prior, given LLR scores s (balanced logits)."""
    pi = pi0
    for _ in range(iters):
        new = expit(s + logit(np.clip(pi, EPS, 1 - EPS))).mean()
        if abs(new - pi) < tol:
            break
        pi = new
    return float(np.clip(pi, EPS, 1 - EPS))


class LogFit:
    """Unweighted logistic fit of y on features of z: affine [z], quadratic [z, z^2], beta [log s, log(1-s)]."""

    def __init__(self, fam, l2=1e-3):
        self.fam, self.l2 = fam, l2

    def _X(self, z):
        if self.fam == "affine":
            return z[:, None]
        if self.fam == "quad":
            zs = z / self.scale
            return np.c_[z, zs ** 2]
        if self.fam == "beta":
            return np.c_[log_expit(z), log_expit(-z)]
        raise KeyError(self.fam)

    def fit(self, z, y):
        self.scale = np.std(z) + 1e-9
        X = self._X(z); k = X.shape[1]
        def f(w):
            s = X @ w[:k] + w[k]
            return np.mean(np.logaddexp(0, s) - y * s) + self.l2 * np.sum(w[1:k] ** 2)
        def g(w):
            s = X @ w[:k] + w[k]; r = expit(s) - y
            gw = X.T @ r / len(y); gw[1:] += 2 * self.l2 * w[1:k]
            return np.r_[gw, r.mean()]
        w0 = np.zeros(k + 1); w0[0] = 1.0
        self.w = minimize(f, w0, jac=g, method="L-BFGS-B").x
        return self

    def logit(self, z):
        X = self._X(z); k = X.shape[1]
        return X @ self.w[:k] + self.w[k]


def cv_select(z, y, fams=("affine", "quad", "beta"), k=5, seed=0):
    """Choose the likelihood-ratio family by stratified k-fold CV log-loss on the calibration split."""
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), int)
    for c in (0, 1):
        idx = np.flatnonzero(y == c); rng.shuffle(idx); folds[idx] = np.arange(len(idx)) % k
    scores = {}
    for fam in fams:
        ll = 0.0
        for f in range(k):
            tr, te = folds != f, folds == f
            s = LogFit(fam).fit(z[tr], y[tr]).logit(z[te])
            ll += np.sum(np.logaddexp(0, s) - y[te] * s)
        scores[fam] = ll / len(y)
    return min(scores, key=scores.get), scores


# ----------------------------------------------------------------------------- calibrators
class Calibrators:
    """Fit every calibrator once on (z_cal, y_cal); `predict(name, z, pi_t)` returns probabilities."""

    NAMES = ["none", "ts", "platt", "iso", "pc", "platt_k", "platt_em", "pdc_k", "pdc_em", "bal_k", "bal_em"]

    def __init__(self, z_cal, y_cal, eff_prior):
        self.pi_c = float(y_cal.mean())
        self.eff_prior = eff_prior  # nominal prior implied by the training method (for pc)
        self.T = 1.0 / _fit_affine(z_cal, y_cal, no_bias=True)[0]
        self.platt = _fit_affine(z_cal, y_cal)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(z_cal, y_cal)
        self.bal = _fit_affine(z_cal, y_cal, w=balanced_weights(y_cal))
        self.family, _ = cv_select(z_cal, y_cal)
        self.flex = LogFit(self.family).fit(z_cal, y_cal)

    def predict(self, name, z, pi_t):
        lo_t, lo_c = logit(pi_t), logit(self.pi_c)
        if name == "none":
            s = z
        elif name == "ts":
            s = z / self.T
        elif name == "platt":
            s = self.platt[0] * z + self.platt[1]
        elif name == "iso":
            return np.clip(self.iso.predict(z), EPS, 1 - EPS)
        elif name == "pc":  # prior correction only, using the method's nominal training prior
            s = z - logit(self.eff_prior) + lo_t
        elif name == "platt_k":  # Platt fit at pi_c, then Bayes prior shift to the known pi_t
            s = self.platt[0] * z + self.platt[1] - lo_c + lo_t
        elif name == "platt_em":  # BCTS/Platt + EM label-shift adaptation (Alexandari et al. 2020)
            llr = self.platt[0] * z + self.platt[1] - lo_c
            s = llr + logit(em_prior(llr, self.pi_c))
        elif name == "pdc_k":  # proposed: CV-selected likelihood-ratio family + known prior
            s = self.flex.logit(z) - lo_c + lo_t
        elif name == "pdc_em":  # proposed: CV-selected likelihood-ratio family + EM prior
            llr = self.flex.logit(z) - lo_c
            s = llr + logit(em_prior(llr, self.pi_c))
        elif name == "bal_k":  # ablation: class-balanced affine LLR
            s = self.bal[0] * z + self.bal[1] + lo_t
        elif name == "bal_em":
            llr = self.bal[0] * z + self.bal[1]
            s = llr + logit(em_prior(llr, self.pi_c))
        else:
            raise KeyError(name)
        return np.clip(expit(s), EPS, 1 - EPS)


# ----------------------------------------------------------------------------- metrics
def ece_adaptive(p, y, n_bins=15):
    """Equal-mass binned ECE (Nixon et al. 2019), binary positive-class reliability."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)) / len(p))


def cal_slope_intercept(p, y):
    """Logistic recalibration slope and calibration-in-the-large (Van Calster et al. 2019)."""
    lp = logit(np.clip(p, EPS, 1 - EPS))
    a, _ = _fit_affine(lp, y)
    _, citl = _fit_affine(lp, y, fix_slope=True)
    return a, citl


def metrics(p, y, cost_fn=10.0, cost_fp=1.0):
    t = cost_fp / (cost_fp + cost_fn)  # Bayes-optimal threshold for calibrated probabilities
    yhat_t = (p >= t).astype(int)
    yhat_5 = (p >= 0.5).astype(int)
    fn = np.sum((yhat_t == 0) & (y == 1)); fp = np.sum((yhat_t == 1) & (y == 0))
    # normalise expected cost by the cost of the trivial "all negative" classifier
    nec = (cost_fn * fn + cost_fp * fp) / (cost_fn * y.sum())
    slope, citl = cal_slope_intercept(p, y)
    return {
        "ece": ece_adaptive(p, y),
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "slope": slope, "citl": citl,
        "mean_p_minus_prev": float(p.mean() - y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1_05": float(f1_score(y, yhat_5, zero_division=0)),
        "recall_05": float(yhat_5[y == 1].mean()),
        "f1_bayes": float(f1_score(y, yhat_t, zero_division=0)),
        "nec": float(nec),
    }


def shifted_indices(y, pi_t, rng, cap=20000):
    """Sample indices from a labelled pool so the subsample has prevalence pi_t."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n = int(min(cap, len(neg) / (1 - pi_t), len(pos) / pi_t))
    n_pos = int(round(pi_t * n))
    return np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n - n_pos, replace=False)])
