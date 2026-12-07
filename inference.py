"""Run the released checkpoints on packed NumPy inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from model import FMBESCCNet


ROOT = Path(__file__).resolve().parent
SCALE_WM2 = {"cerra": 951.2, "nsrdb": 1069.00046}
EXPECTED_SHA256 = {
    "cerra": "d8b68d6d6401db6d26ea4431effffcac8e1cf3de0aa47d905ed03c811e6e4cda",
    "nsrdb": "019be8b9d11fa68f1aa16a8bd43fcc37e0312eaee3e7db294ccf9bb34df38197",
}


def load_model(dataset: str, device: torch.device):
    config = yaml.safe_load((ROOT / "configs" / f"{dataset}_test.yml").read_text())
    opts = dict(config["network_g"])
    opts.pop("type")
    model = FMBESCCNet(**opts)
    checkpoint = ROOT / "checkpoints" / f"{dataset}.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256[dataset]:
        raise ValueError(f"Checkpoint SHA256 mismatch: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["params_ema"], strict=True)
    return model.to(device).eval(), config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cerra", "nsrdb"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--sample", action="store_true")
    data_group.add_argument("--data-root", type=Path, help="Dataset root containing test/lq.npy")
    parser.add_argument("--output", type=Path, help="Output .npy file")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    device = torch.device(args.device)
    model, config = load_model(args.dataset, device)
    if args.sample:
        data_dir = ROOT / "data/sample" / args.dataset / "test"
    elif args.data_root is not None:
        data_dir = args.data_root / "test"
    else:
        data_dir = ROOT / config["datasets"]["test_1"]["dataroot"]
    lq = np.load(data_dir / "lq.npy", mmap_mode="r")
    count = len(lq) if args.limit is None else min(args.limit, len(lq))
    if count < 1:
        raise ValueError("No patches selected")

    default_name = (f"{args.dataset}_sample_inference_wm2.npy" if args.sample
                    else f"{args.dataset}_inference_wm2.npy")
    output = args.output or ROOT / "predictions" / default_name
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    scale = int(config["scale"])
    result = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.float16,
        shape=(count, 1, lq.shape[-2] * scale, lq.shape[-1] * scale),
    )
    with torch.inference_mode():
        for index in range(count):
            input_tensor = torch.from_numpy(np.array(lq[index:index + 1], dtype=np.float32)).to(device)
            prediction = model(input_tensor).cpu().numpy()[0]
            result[index] = (prediction * np.float32(SCALE_WM2[args.dataset])).astype(np.float16)
            if (index + 1) % 250 == 0:
                print(f"{index + 1}/{count}", flush=True)
    result.flush()
    print(json.dumps({"dataset": args.dataset, "patches": count,
                      "output": str(output), "units": "W/m2", "dtype": "float16"}, indent=2))


if __name__ == "__main__":
    main()
