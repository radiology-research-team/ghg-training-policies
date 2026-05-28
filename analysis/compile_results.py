"""
Compile results from individual training run logs into summary CSVs.

Usage:
    python analysis/compile_results.py --log_dir logs/ --output_dir results/
"""

import argparse
import os
import glob
import pandas as pd


def compile_epoch_metrics(log_dir):
    """Compile epoch-level metrics from all runs."""
    pattern = os.path.join(log_dir, "*", "epoch_metrics.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No epoch_metrics.csv files found in {log_dir}")
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def compile_perlabel_metrics(log_dir):
    """Compile per-label metrics from all runs."""
    pattern = os.path.join(log_dir, "*", "per_label_metrics.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No per_label_metrics.csv files found in {log_dir}")
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Compile results from training logs")
    parser.add_argument("--log_dir", type=str, default="logs/")
    parser.add_argument("--output_dir", type=str, default="results/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Compile epoch metrics
    print("Compiling epoch metrics...")
    epoch_df = compile_epoch_metrics(args.log_dir)
    epoch_path = os.path.join(args.output_dir, "loss_per_epoch.csv")
    epoch_df.to_csv(epoch_path, index=False)
    print(f"  Saved: {epoch_path} ({len(epoch_df)} rows)")

    # Compile per-label metrics
    print("Compiling per-label metrics...")
    perlabel_df = compile_perlabel_metrics(args.log_dir)
    perlabel_path = os.path.join(args.output_dir, "metrics_per_label.csv")
    perlabel_df.to_csv(perlabel_path, index=False)
    print(f"  Saved: {perlabel_path} ({len(perlabel_df)} rows)")

    # Summary
    models = epoch_df["model"].unique()
    seeds = epoch_df["seed"].unique()
    epochs = epoch_df["epoch"].unique()
    print(f"\nSummary: {len(models)} models, {len(seeds)} seeds, "
          f"{len(epochs)} epochs per run")
    print(f"Models: {list(models)}")
    print(f"Seeds: {list(seeds)}")


if __name__ == "__main__":
    main()
