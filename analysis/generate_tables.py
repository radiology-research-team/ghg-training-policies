"""
Generate manuscript tables from compiled results.

Tables:
1. Carbon emissions by training policy
2. Overall performance at retrospective optimum
3. Overall performance at fixed 20 epochs

Supplemental:
S1. Per-label prevalence
S2. Training configuration (from config)
S3. Per-label metrics at retrospective optimum
S4. Per-label metrics at fixed 20 epochs

Usage:
    python analysis/generate_tables.py --results_dir results/ --output_dir tables/
"""

import argparse
import os
import numpy as np
import pandas as pd

SEEDS = [42, 123, 256, 512, 1024]
MODEL_ORDER = ["resnet", "densenet", "efficientnet"]
MODEL_LABELS = {"resnet": "ResNet-50", "densenet": "DenseNet-121",
                "efficientnet": "EfficientNet-B0"}


def get_vlm_epoch(df_loss, model, seed):
    mask = (df_loss["model"] == model) & (df_loss["seed"] == seed)
    subset = df_loss[mask].sort_values("epoch")
    return int(subset.loc[subset["val_loss"].idxmin(), "epoch"])


def get_es_epoch(df_loss, model, seed, patience=10):
    mask = (df_loss["model"] == model) & (df_loss["seed"] == seed)
    subset = df_loss[mask].sort_values("epoch")
    best_val = float("inf")
    counter = 0
    stop_ep = subset["epoch"].max()
    for _, row in subset.iterrows():
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            stop_ep = int(row["epoch"])
            break
    return stop_ep


def fmt(vals, decimals=2):
    """Format mean ± SD."""
    return f"{np.mean(vals):.{decimals}f} ± {np.std(vals, ddof=1):.{decimals}f}"


def table1_carbon(df_loss, output_dir):
    """Table 1: Carbon emissions by training policy."""
    rows = []
    for model in MODEL_ORDER:
        vlm_eps, es_eps = [], []
        co2_checkpoints, co2_fulls, co2_es_list = [], [], []

        for seed in SEEDS:
            sub = df_loss[(df_loss["model"] == model) &
                          (df_loss["seed"] == seed)].sort_values("epoch")

            vlm_ep = get_vlm_epoch(df_loss, model, seed)
            es_ep = get_es_epoch(df_loss, model, seed)
            vlm_eps.append(vlm_ep)
            es_eps.append(es_ep)

            co2_checkpoints.append(
                sub.loc[sub["val_loss"].idxmin(), "co2_kg_cum"] * 1000)
            co2_fulls.append(sub.iloc[-1]["co2_kg_cum"] * 1000)
            co2_es_list.append(
                sub[sub["epoch"] == es_ep].iloc[0]["co2_kg_cum"] * 1000)

        med_vlm = int(np.median(vlm_eps))
        med_es = int(np.median(es_eps))

        rows.append({
            "Architecture": MODEL_LABELS[model],
            "Metric": "Stop Epoch",
            "Retrospective Optimal": f"{med_vlm} ({min(vlm_eps)}-{max(vlm_eps)})",
            "Early Stopping (patience 10)": f"{med_es} ({min(es_eps)}-{max(es_eps)})",
            "Fixed 20 Epochs": "20",
        })
        rows.append({
            "Architecture": "",
            "Metric": "CO2eq at Deployed Checkpoint (g)",
            "Retrospective Optimal": fmt(co2_checkpoints),
            "Early Stopping (patience 10)": fmt(co2_checkpoints),
            "Fixed 20 Epochs": fmt(co2_fulls),
        })
        rows.append({
            "Architecture": "",
            "Metric": "Total CO2eq Generated (g)",
            "Retrospective Optimal": fmt(co2_fulls),
            "Early Stopping (patience 10)": fmt(co2_es_list),
            "Fixed 20 Epochs": fmt(co2_fulls),
        })

    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, "Table1_carbon_emissions.csv")
    df.to_csv(path, index=False)
    print(f"  Saved Table 1: {path}")


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript tables")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--output_dir", type=str, default="tables/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df_loss = pd.read_csv(os.path.join(args.results_dir, "loss_per_epoch.csv"))

    print("Generating tables...")
    table1_carbon(df_loss, args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
