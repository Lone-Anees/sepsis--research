"""Check the vectorised utility against a line-by-line re-typing of compute_prediction_utility (evaluation-2019)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import utility_rows


def reference(labels, predictions, dt_early=-12, dt_optimal=-6, dt_late=3.0, max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0):
    if np.any(labels):
        is_septic = True; t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False; t_sepsis = float("inf")
    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early); b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal); b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal); b_3 = -m_3 * dt_optimal
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return np.sum(u)


rng = np.random.default_rng(0)
worst = 0.0
for k in range(3000):
    n = int(rng.integers(8, 120))
    y = np.zeros(n, int)
    if k % 2:
        y[int(rng.integers(0, n)):] = 1
    pred = (rng.random(n) < rng.random()).astype(int)
    t = np.arange(n)
    if y.any():
        d = t - (np.argmax(y) + 6.0); s = np.ones(n)
    else:
        d = np.full(n, -1e9); s = np.zeros(n)
    worst = max(worst, abs(reference(y, pred) - utility_rows(d, s, pred).sum()))
print("3000 random patients, max abs difference:", worst)
assert worst < 1e-9
