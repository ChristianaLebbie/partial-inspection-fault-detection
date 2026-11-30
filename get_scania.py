"""Download the SCANIA Component X dataset (CC BY 4.0) into data/scania.

Source: researchdata.se, dataset 2024-34, version 1 (Scania CV AB; Kharazian et al., Scientific Data 2025).
Run once from the project folder:   python get_scania.py
Set  ALL=1  to also fetch the validation/test files (about 410 MB more).
A file that already exists with the right size is skipped, so the script can be re-run after an interruption.
"""
import os
import sys
import urllib.request
from pathlib import Path

BASE = "https://api.researchdata.se/dataset/2024-34/1/file"
OUT = Path(__file__).resolve().parent / "data" / "scania"
FILES = [("data", "train_specifications.csv"), ("data", "train_tte.csv"),
         ("documentation", "Scania_component_X_PdM.pdf"), ("data", "train_operational_readouts.csv")]
if os.environ.get("ALL"):
    FILES += [("data", f) for f in ["validation_operational_readouts.csv", "validation_specifications.csv",
                                    "validation_labels.csv", "test_operational_readouts.csv", "test_specifications.csv"]]
OUT.mkdir(parents=True, exist_ok=True)

for folder, name in FILES:
    dest = OUT / name; url = f"{BASE}/{folder}/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r:
        total = int(r.headers.get("Content-Length", 0))
        if dest.exists() and total and dest.stat().st_size == total:
            print("already complete:", name); continue
        print(f"downloading {name} ({total / 1e6:.1f} MB) ...", flush=True)
        done = 0
        with open(dest, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); done += len(b)
                if total and (done // (1 << 20)) % 100 == 0:
                    print(f"  {100 * done / total:.0f}%", flush=True)
    print("saved", dest, dest.stat().st_size, "bytes")
print("done. Files are in", OUT)
