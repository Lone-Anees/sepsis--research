"""Build the hourly feature table for the PhysioNet/CinC 2019 sepsis data, plus patient-level splits.

Each row is one ICU hour of one patient. Features use only information available up to that hour (causal):
  * last observed value of every vital sign and laboratory variable (forward fill within patient);
  * hours since that variable was last measured (NaN if never measured);
  * for the 7 bedside vitals, 6-hour rolling mean / std / min / max and the change over 6 hours;
  * demographics and admission fields: Age, Gender, Unit1, Unit2, HospAdmTime.
ICULOS (hours since ICU admission) is NOT a feature: the challenge labels are defined relative to ICU time, and
prior work shows models lean on it as a label artefact. It is kept only as a column for bookkeeping.

Splits: within each hospital, patients (not hours) are split 60 / 10 / 15 / 15 into train / val / cal / test,
stratified by whether the patient ever becomes septic, with a different random split for each seed.
Outputs: data/hourly.parquet, data/splits.parquet.
"""
import sys
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = ["EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
DEMO = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
SEEDS = range(5)
import os
LIMIT = int(os.environ.get("SEPSIS_LIMIT", "0"))  # smoke tests only
DATA = ROOT / "data" / os.environ.get("SEPSIS_DATA", "")


def load_raw():
    frames = []
    for hosp, sub in [("A", "training_setA"), ("B", "training_setB")]:
        files = sorted((RAW / sub).glob("p*.psv"))
        if LIMIT:
            files = files[:LIMIT]
        print(hosp, len(files), "patients", flush=True)
        def read(f, hosp=hosp):
            d = pd.read_csv(f, sep="|")
            d.insert(0, "pid", f.stem)
            d.insert(1, "hosp", hosp)
            return d
        with ThreadPoolExecutor(8) as ex:
            frames += list(ex.map(read, files))
    return pd.concat(frames, ignore_index=True)


def features(df):
    g = df.groupby("pid", sort=False)
    out = {"pid": df.pid.values, "hosp": df.hosp.values, "ICULOS": df.ICULOS.values,
           "y": df.SepsisLabel.values.astype(np.int8)}
    hour = g.cumcount().values  # 0,1,2,... within patient
    for v in VITALS + LABS:
        x = df[v]
        meas = x.notna()
        # index of the last measured hour, forward-filled within patient
        last_idx = pd.Series(np.where(meas, hour, np.nan)).groupby(df.pid.values, sort=False).ffill().values
        out[v] = x.groupby(df.pid, sort=False).ffill().values
        out[v + "_since"] = hour - last_idx
    for v in VITALS:
        ff = pd.Series(out[v]).groupby(df.pid.values, sort=False)
        r = ff.rolling(6, min_periods=1)
        out[v + "_mean6"] = r.mean().values
        out[v + "_std6"] = r.std().values
        out[v + "_min6"] = r.min().values
        out[v + "_max6"] = r.max().values
        out[v + "_d6"] = out[v] - ff.shift(6).values
    for v in DEMO:
        out[v] = df[v].values
    f = pd.DataFrame(out)
    num = [c for c in f.columns if c not in ("pid", "hosp")]
    f[num] = f[num].astype(np.float32)
    f["y"] = f.y.astype(np.int8)
    return f


def splits(f):
    pat = f.groupby("pid").agg(hosp=("hosp", "first"), septic=("y", "max")).reset_index()
    rows = []
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        for (h, c), grp in pat.groupby(["hosp", "septic"]):
            ids = np.array(grp.pid.tolist(), dtype=object); rng.shuffle(ids)
            n = len(ids); cut = np.round(np.cumsum([0.60, 0.10, 0.15]) * n).astype(int)
            lab = np.empty(n, dtype=object)
            lab[:cut[0]] = "train"; lab[cut[0]:cut[1]] = "val"; lab[cut[1]:cut[2]] = "cal"; lab[cut[2]:] = "test"
            rows.append(pd.DataFrame({"pid": ids, "hosp": h, "septic": c, "seed": s, "split": lab}))
    return pd.concat(rows, ignore_index=True)


def main():
    df = load_raw()
    f = features(df)
    f.to_parquet(DATA / "hourly.parquet", index=False)
    sp = splits(f)
    sp.to_parquet(DATA / "splits.parquet", index=False)
    print("rows", len(f), "features", f.shape[1] - 4, flush=True)


if __name__ == "__main__":
    sys.exit(main())
