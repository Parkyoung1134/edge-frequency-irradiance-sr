"""Train the FMB+ESCC model with the project's BasicSR installation."""

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "basicsr_solar"))

from model import FMBESCCNet  # noqa: E402,F401
from basicsr.train import train_pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cerra", "nsrdb"))
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], "-opt", str(ROOT / "configs" / f"{args.dataset}_train.yml")]
    train_pipeline(str(ROOT))


if __name__ == "__main__":
    main()
