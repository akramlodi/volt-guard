"""Download, extract and convert the CH-BatteryGen subset; split by vehicle."""
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .config import load, path

CLASSES = ("normal", "self_discharge", "high_resistance", "low_capacity")
# Column layout of every processed sample matrix and of the online buffer.
BASE_COLUMNS = ("sum_voltage", "sum_current", "soc", "charge_status", "max_temp", "min_temp")
N_BASE = len(BASE_COLUMNS)
IDX = {name: i for i, name in enumerate(BASE_COLUMNS)}
_RAW = ["SUM_VOLTAGE", "SUM_CURRENT", "SOC", "CHARGE_STATUS", "MAX_TEMP", "MIN_TEMP"]
_FILE = re.compile(r"^vin_\d+_(charge|discharge)_(\d+)\.csv$")


@dataclass
class Vehicle:
    vin: str
    label: str
    sessions: list          # list of (kind, samples[float32, N x (6 + cells)])

    @property
    def faulty(self) -> bool:
        return self.label != "normal"

    @property
    def hours(self) -> float:
        dt = load("dataset")["sample_period_s"]
        return sum(len(s) for _, s in self.sessions) * dt / 3600


def vehicle_labels() -> dict:
    return {f"vin_{n}": c for c in CLASSES for n in load("dataset")["vehicles"][c]}


def session_key(filename: str):
    """Sort key (index, charge-before-discharge), from the file name only.

    The directory must not be used: 'self_discharge' contains 'discharge'.
    """
    m = _FILE.match(filename)
    if not m:
        raise ValueError(f"unexpected telemetry file name: {filename}")
    return int(m[2]), m[1]


def _sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download() -> None:
    rel, dest = load("dataset")["release"], path("archive_dir")
    dest.mkdir(parents=True, exist_ok=True)
    for key in ("archive", "details"):
        target = dest / rel[key]
        if not target.exists():
            print(f"downloading {rel[key]} ...")
            part = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(f"{rel['base_url']}/{rel[key]}", part)
            part.rename(target)
        if _sha256(target) != rel[f"{key}_sha256"]:
            raise RuntimeError(f"checksum mismatch for {target}")


def extract() -> None:
    """Extract only the configured vehicles (macOS bsdtar reads .7z)."""
    cfg, out = load("dataset"), path("extracted_dir")
    missing = [f"{cfg['chemistry']}/{c}/{v}" for v, c in vehicle_labels().items()
               if len(list((out / cfg["chemistry"] / c / v).glob("*.csv"))) < 20]
    if not missing:
        return
    print(f"extracting {len(missing)} vehicles ...")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("\n".join(f"{m}/*" for m in missing))
        f.flush()
        subprocess.run([shutil.which("bsdtar") or "tar", "-xf",
                        str(path("archive_dir") / cfg["release"]["archive"]),
                        "-C", str(out), "-T", f.name], check=True)


def read_session(p: Path, n_cells: int) -> np.ndarray:
    df = pd.read_csv(p)
    cells = [c for c in df.columns if c.startswith("VOLT_")]
    if len(cells) != n_cells:
        raise ValueError(f"{p}: expected {n_cells} cells, found {len(cells)}")
    x = df[_RAW + [f"VOLT_{i + 1}" for i in range(n_cells)]].to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{p}: non-finite values")
    if len(df) > 1 and not (np.diff(df["TIME"]) == load("dataset")["sample_period_s"]).all():
        raise ValueError(f"{p}: irregular sampling")
    return x


def _convert(args) -> dict:
    vin, label, src, dest, n_cells = args
    files = sorted(Path(src).glob("*.csv"), key=lambda p: session_key(p.name))
    parts = [read_session(p, n_cells) for p in files]
    kinds = [session_key(p.name)[1] for p in files]
    np.savez(dest, data=np.concatenate(parts), lengths=[len(p) for p in parts],
             kinds=kinds, label=label)
    return {"vin": vin, "label": label, "sessions": len(parts), "samples": sum(map(len, parts))}


def convert() -> list:
    cfg, out = load("dataset"), path("processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(v, c, str(path("extracted_dir") / cfg["chemistry"] / c / v), str(out / f"{v}.npz"),
             cfg["n_cells"]) for v, c in vehicle_labels().items()]
    with ProcessPoolExecutor(6) as ex:
        return list(ex.map(_convert, jobs, chunksize=4))


def load_vehicle(vin: str) -> Vehicle:
    with np.load(path("processed_dir") / f"{vin}.npz") as z:
        parts = np.split(z["data"], np.cumsum(z["lengths"])[:-1])
        return Vehicle(vin, str(z["label"]), list(zip(z["kinds"].tolist(), parts)))


def make_split(labels: dict, fractions: dict, seed: int) -> dict:
    """Split vehicle IDs (never rows), stratified by class."""
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in CLASSES:
        vins = sorted((v for v, k in labels.items() if k == c), key=lambda v: int(v[4:]))
        vins = [vins[i] for i in rng.permutation(len(vins))]
        n_val, n_test = (round(len(vins) * fractions[k]) for k in ("val", "test"))
        out["test"] += vins[:n_test]
        out["val"] += vins[n_test:n_test + n_val]
        out["train"] += vins[n_test + n_val:]
    return out


def make_folds(labels: dict, k: int, seed: int) -> list:
    """Partition vehicle IDs into k folds, stratified by class."""
    rng, out, offset = np.random.default_rng(seed), [[] for _ in range(k)], 0
    for c in CLASSES:
        vins = sorted((v for v, l in labels.items() if l == c), key=lambda v: int(v[4:]))
        for n, i in enumerate(rng.permutation(len(vins))):
            out[(n + offset) % k].append(vins[i])
        offset += len(vins)          # keeps fold sizes even
    return out


def split() -> dict:
    s = load("dataset")["split"]
    return make_split(vehicle_labels(), s["fractions"], s["seed"])


def fault_details() -> dict:
    """Read fault severity per vehicle from the release .xlsx (stdlib only)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path("archive_dir") / load("dataset")["release"]["details"]) as z:
        shared = ["".join(t.text or "" for t in si.iterfind(".//m:t", ns))
                  for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iterfind("m:si", ns)]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in sheet.iterfind(".//m:row", ns):
        cells = {}
        for c in r.iterfind("m:c", ns):
            v = c.find("m:v", ns)
            if v is not None:
                cells[re.sub(r"\d", "", c.get("r"))] = shared[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(cells)
    return {r["A"].strip(): {"type": r["B"], "severity": r["C"].strip(), "cell_id": int(float(r["D"]))}
            for r in rows[1:] if r.get("A")}


def prepare() -> dict:
    """Full M1 pipeline. Writes docs/results/dataset_summary.json."""
    download()
    extract()
    rows = convert()
    dt, sp = load("dataset")["sample_period_s"], split()
    where = {v: k for k, vs in sp.items() for v in vs}
    df = pd.DataFrame(rows).assign(split=lambda d: d.vin.map(where),
                                   hours=lambda d: d.samples * dt / 3600)
    table = df.groupby(["split", "label"]).agg(
        vehicles=("vin", "size"), sessions=("sessions", "sum"),
        samples=("samples", "sum"), hours=("hours", "sum")).round(1).reset_index()
    summary = {"dataset": "CH-BatteryGen v1.0, 28-cell LFP subset",
               "vehicles": len(df), "samples": int(df.samples.sum()),
               "hours": round(float(df.hours.sum()), 1),
               "by_split": table.to_dict("records"), "split_vehicles": sp}
    write_result("dataset_summary.json", summary)
    print(table.to_string(index=False))
    return summary


def write_result(name: str, obj) -> Path:
    out = path("results_dir")
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    p.write_text(json.dumps(obj, indent=2) + "\n")
    return p
