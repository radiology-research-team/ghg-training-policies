"""
Run all 15 training experiments (3 architectures × 5 seeds).

Usage:
    python scripts/run_all.py --config configs/config.yaml
    python scripts/run_all.py --config configs/config.yaml --models resnet densenet
    python scripts/run_all.py --config configs/config.yaml --seeds 42 123
"""

import argparse
import subprocess
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(description="Run all training experiments")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--models", nargs="+", default=None,
                        help="Subset of models to run (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Subset of seeds to run (default: all)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    models = args.models or [m["name"] for m in cfg["models"]]
    seeds = args.seeds or cfg["training"]["seeds"]

    total = len(models) * len(seeds)
    print(f"Running {total} experiments: {models} × {seeds}")

    for i, model in enumerate(models):
        for j, seed in enumerate(seeds):
            run_num = i * len(seeds) + j + 1
            print(f"\n{'=' * 60}")
            print(f"Run {run_num}/{total}: {model}, seed {seed}")
            print(f"{'=' * 60}")

            cmd = [
                sys.executable, "scripts/train.py",
                "--config", args.config,
                "--model", model,
                "--seed", str(seed),
            ]

            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"ERROR: {model} seed {seed} failed with code {result.returncode}")
                continue

    print(f"\n{'=' * 60}")
    print(f"All {total} experiments complete.")
    print(f"Run 'python analysis/compile_results.py --log_dir logs/' to compile results.")


if __name__ == "__main__":
    main()
