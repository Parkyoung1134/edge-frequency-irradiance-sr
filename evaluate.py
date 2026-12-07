"""Evaluate global pixel error from the saved EMA checkpoint."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "basicsr_solar"))

from model import FMBESCCNet  # noqa: E402


CLIP_MAX = {"cerra": 951.2, "nsrdb": 1069.00046}
EXPECTED_SHA256 = {
    "cerra": "d8b68d6d6401db6d26ea4431effffcac8e1cf3de0aa47d905ed03c811e6e4cda",
    "nsrdb": "019be8b9d11fa68f1aa16a8bd43fcc37e0312eaee3e7db294ccf9bb34df38197",
}


def load_model(dataset, device):
    config = yaml.safe_load((ROOT / "configs" / f"{dataset}_test.yml").read_text())
    opts = dict(config["network_g"])
    opts.pop("type")
    model = FMBESCCNet(**opts)
    checkpoint = ROOT / "checkpoints" / f"{dataset}.pth"
    hasher = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    if digest != EXPECTED_SHA256[dataset]:
        raise ValueError(f"Checkpoint SHA256 mismatch: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["params_ema"], strict=True)
    model = model.to(device).eval()
    return model, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cerra", "nsrdb"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="Use the first N patches for a quick check")
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--sample", action="store_true", help="Use the included 16-patch test sample")
    data_group.add_argument("--data-root", type=Path, help="Use another dataset root containing a test/ directory")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for a small check")
    device = torch.device(args.device)
    model, config = load_model(args.dataset, device)
    if args.sample:
        data_dir = ROOT / "data" / "sample" / args.dataset / "test"
    elif args.data_root is not None:
        data_dir = args.data_root / "test"
    else:
        data_dir = ROOT / config["datasets"]["test_1"]["dataroot"]
    data_dir = data_dir.resolve()
    lq = np.load(data_dir / "lq.npy", mmap_mode="r")
    gt = np.load(data_dir / "gt.npy", mmap_mode="r")
    count = len(lq) if args.limit is None else min(args.limit, len(lq))
    if count < 1:
        raise ValueError("No patches selected")
    clip_max = np.float32(CLIP_MAX[args.dataset])
    out = None
    if args.save_predictions:
        out_dir = ROOT / "results"
        out_dir.mkdir(exist_ok=True)
        out = np.lib.format.open_memmap(
            out_dir / (f"{args.dataset}_sample_recomputed_sr_wm2.npy" if args.sample
                       else f"{args.dataset}_sr_wm2.npy"), mode="w+", dtype=np.float16,
            shape=(count,) + tuple(gt.shape[1:]),
        )
    squared_error = 0.0
    absolute_error = 0.0
    pixels = 0
    with torch.inference_mode():
        for start in range(count):
            input_tensor = torch.from_numpy(np.array(lq[start:start + 1], dtype=np.float32)).to(device)
            prediction = model(input_tensor).cpu().numpy()[0]
            # The original evaluation stored physical fields in float16.
            prediction = (prediction * clip_max).astype(np.float16)
            target = (np.asarray(gt[start], dtype=np.float32) * clip_max).astype(np.float16)
            difference = prediction.astype(np.float32) - target.astype(np.float32)
            squared_error += np.sum(np.square(difference), dtype=np.float64)
            absolute_error += np.sum(np.abs(difference), dtype=np.float64)
            pixels += difference.size
            if out is not None:
                out[start] = prediction
            if (start + 1) % 250 == 0:
                print(f"{start + 1}/{count}", flush=True)
    if out is not None:
        out.flush()
    metrics = {
        "dataset": args.dataset,
        "data_dir": str(data_dir),
        "patches": count,
        "rmse_wm2": math.sqrt(squared_error / pixels),
        "mae_wm2": absolute_error / pixels,
        "checkpoint_sha256": EXPECTED_SHA256[args.dataset],
        "prediction_dtype": "float16",
    }
    print(json.dumps(metrics, indent=2))
    if args.limit is None and not args.sample:
        (ROOT / "results" / f"{args.dataset}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
