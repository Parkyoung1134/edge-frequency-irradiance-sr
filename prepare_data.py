"""Build the small Git sample and optionally stage the complete local datasets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATASETS = {
    "cerra": {
        "source": PROJECT / "data/processed/iberia_x5_raw_packed",
        "prediction": PROJECT / "results_cerra/predictions/abl_FE.npy",
        "scale_wm2": 951.2,
    },
    "nsrdb": {
        "source": PROJECT / "data/processed/nsrdb4km_bicubic",
        "prediction": PROJECT / "results/nsrdb4km_lr1e4/sr_outputs/Full/sr_wm2.npy",
        "scale_wm2": 1069.00046,
    },
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def copy_file(path: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == path.stat().st_size:
        return
    temporary = target.with_name(target.name + ".part")
    shutil.copyfile(path, temporary)
    os.replace(temporary, target)
    print(f"copied {target.relative_to(ROOT)}", flush=True)


def copy_full(source: Path, destination: Path) -> None:
    for path in sorted(source.rglob("*")):
        target = destination / path.relative_to(source)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        copy_file(path, target)


def build_sample(name: str, spec: dict, count: int) -> dict:
    source = spec["source"]
    sample_root = ROOT / "data/sample" / name
    splits = {}
    test_indices = None
    for split in ("train", "val", "test"):
        split_source = source / split
        arrays = {key: np.load(split_source / f"{key}.npy", mmap_mode="r")
                  for key in ("lq", "gt", "time")}
        total = len(arrays["lq"])
        if any(len(array) != total for array in arrays.values()):
            raise ValueError(f"Mismatched {name}/{split} input lengths")
        indices = np.linspace(0, total - 1, min(count, total), dtype=np.int64)
        split_target = sample_root / split
        split_target.mkdir(parents=True, exist_ok=True)
        for key, array in arrays.items():
            np.save(split_target / f"{key}.npy", np.asarray(array[indices]))
        np.save(split_target / "source_indices.npy", indices)
        splits[split] = {"source_patches": total, "sample_patches": len(indices)}
        if split == "test":
            test_indices = indices

    prediction = np.load(spec["prediction"], mmap_mode="r")
    if len(prediction) != splits["test"]["source_patches"]:
        raise ValueError(f"{name} prediction does not match the test input length")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    np.save(results / f"{name}_sample_sr_wm2.npy", np.asarray(prediction[test_indices]))
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-full", action="store_true",
                        help="Also copy all training, validation, and test arrays into data/full")
    parser.add_argument("--sample-count", type=int, default=16)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")

    sample_manifest = {"selection": "evenly spaced source indices", "datasets": {}}
    for name, spec in DATASETS.items():
        if args.include_full:
            copy_full(spec["source"], ROOT / "data/full" / name)
            copy_file(spec["prediction"], ROOT / "results/full" / f"{name}_sr_wm2.npy")
        splits = build_sample(name, spec, args.sample_count)
        sample_manifest["datasets"][name] = {
            "source_dataset": str(spec["source"].relative_to(PROJECT)),
            "scale_wm2": spec["scale_wm2"],
            "splits": splits,
        }
        print(f"prepared {name}: {splits}", flush=True)

    write_json(ROOT / "data/sample/manifest.json", sample_manifest)


if __name__ == "__main__":
    main()
