"""Download the PhysioNet/CinC 2019 sepsis training data (CC BY 4.0) file by file.

PhysioNet offers no zip for this project, so each patient .psv is fetched from the directory listing.
Resumable: files already on disk are skipped. 32 threads, generic User-Agent.
"""
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/"  # PhysioNet AWS open-data mirror
LIST = "https://physionet.org/files/challenge-2019/1.0.0/training/"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
UA = {"User-Agent": "lit-review-script/1.0"}


def get(url, tries=5):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            if a == tries - 1:
                raise
            time.sleep(2 * (a + 1))


def one(args):
    s, name = args
    p = OUT / s / name
    if p.exists() and p.stat().st_size > 0:
        return 0
    try:
        data = get(BASE + s + "/" + name, tries=8)
    except Exception:
        return -1
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    return 1


def main():
    jobs = []
    for s in ["training_setA", "training_setB"]:
        (OUT / s).mkdir(parents=True, exist_ok=True)
        names = sorted(set(re.findall(r'href="(p\d+\.psv)"', get(LIST + s + "/", tries=20).decode())))
        print(s, len(names), "files listed", flush=True)
        jobs += [(s, n) for n in names]
    for rnd in range(5):
        res = []
        with ThreadPoolExecutor(32) as ex:
            for i, r in enumerate(ex.map(one, jobs)):
                res.append(r)
                if i % 2000 == 0:
                    print(f"round {rnd}: {i}/{len(jobs)}", flush=True)
        failed = [j for j, r in zip(jobs, res) if r < 0]
        print(f"round {rnd}: new {res.count(1)}, failed {len(failed)}", flush=True)
        if not failed:
            break
        jobs = failed
        time.sleep(30)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
