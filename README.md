# Label-free calibration of sepsis early-warning models across hospitals

Training, calibration, evaluation source code and experiment results for *"Prevalence is not the whole shift: label-free calibration of sepsis early-warning models across hospitals, with and without class-imbalance corrections"*.

## Layout
| Folder | Contents |
|---|---|
| `src/` | Data download and feature extraction (`download.py`, `data.py`), model training (`train.py`), calibrators (`calibration.py`), evaluation (`evaluate.py`), statistical analysis (`analyze.py`, `audit_recompute.py`, `extras.py`) |
| `tests/` | Check of the vectorised challenge utility against a reference implementation |
| `results/` | Saved logits for all 140 runs (`runs/`), `metrics_long.csv`, summary tables (`tables/`), and logs |

## Reproduce
The data are the PhysioNet/CinC 2019 training sets (CC BY 4.0). They are not stored in this repository.

```bash
python src/download.py      # 40,336 .psv files from the PhysioNet AWS open-data mirror
python src/data.py          # hourly causal features + stay-level splits (5 seeds)
python src/train.py --grid gbm
python src/train.py --grid mlp
python src/evaluate.py      # all calibrators x {internal, external, external 3%, external 15%}
python src/analyze.py       # tests and summary tables
python tests/test_utility.py
```
