"""
Generate all manuscript figures from compiled results.

Figures:
1. Training curves (3x3 grid: train loss, val loss, val AUC x 3 architectures)
2. Cumulative CO2eq emissions with useful/avoidable shading
3. Per-label AUC heatmap at retrospective optimum
4. Carbon efficiency (AUC/kg CO2eq) trajectory across epochs

Usage:
    python analysis/generate_figures.py --results_dir results/ --output_dir figures/
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MaxNLocator

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 10

MODEL_ORDER = ["resnet", "densenet", "efficientnet"]
MODEL_LABELS = {"resnet": "ResNet-50", "densenet": "DenseNet-121",
                "efficientnet": "EfficientNet-B0"}
# Colors matched to manuscript Figures 1-3
COLORS = {"resnet": "#246e9d", "densenet": "#d95f02", "efficientnet": "#1b9e77"}
MARKERS = {"resnet": "o", "densenet": "s", "efficientnet": "^"}
SEEDS = [42, 123, 256, 512, 1024]


def get_vlm_epoch(df, model, seed):
    mask = (df["model"] == model) & (df["seed"] == seed)
    subset = df[mask].sort_values("epoch")
    return int(subset.loc[subset["val_loss"].idxmin(), "epoch"])


def figure1_training_curves(df_loss, output_dir):
    """3x3 grid: train loss, val loss, val AUC for each architecture."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))

    for col_idx, model in enumerate(MODEL_ORDER):
        color = COLORS[model]
        model_data = df_loss[df_loss["model"] == model]
        epochs = sorted(model_data["epoch"].unique())

        for row_idx, (metric, ylabel) in enumerate([
            ("train_loss", "Training Loss"),
            ("val_loss", "Validation Loss"),
        ]):
            ax = axes[row_idx, col_idx]
            means, stds, valid_epochs = [], [], []
            for ep in epochs:
                vals = model_data[model_data["epoch"] == ep][metric].dropna()
                if len(vals) > 0:
                    means.append(vals.mean())
                    stds.append(vals.std())
                    valid_epochs.append(ep)

            means, stds = np.array(means), np.array(stds)
            ax.plot(valid_epochs, means, color=color, linewidth=1.5)
            ax.fill_between(valid_epochs, means - stds, means + stds,
                            color=color, alpha=0.2)

            vlm_epochs = [get_vlm_epoch(df_loss, model, s) for s in SEEDS]
            median_vlm = int(np.median(vlm_epochs))
            ax.axvline(x=median_vlm, color="gray", linestyle="--", linewidth=0.8)

            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if row_idx == 0:
                ax.set_title(MODEL_LABELS[model], fontweight="bold")
            if row_idx == 2:
                ax.set_xlabel("Epoch")

        ax = axes[2, col_idx]
        ax.set_ylabel("Validation Macro AUC")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"Figure1_training_curves.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved Figure 1")


def figure2_cumulative_co2(df_loss, output_dir):
    """Cumulative CO2eq with useful/avoidable shading."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for idx, model in enumerate(MODEL_ORDER):
        ax = axes[idx]
        color = COLORS[model]
        model_data = df_loss[df_loss["model"] == model]
        epochs = sorted(model_data["epoch"].unique())

        means, stds = [], []
        for ep in epochs:
            vals = model_data[model_data["epoch"] == ep]["co2_kg_cum"] * 1000
            means.append(vals.mean())
            stds.append(vals.std())

        means, stds = np.array(means), np.array(stds)

        vlm_epochs = [get_vlm_epoch(df_loss, model, s) for s in SEEDS]
        median_vlm = int(np.median(vlm_epochs))
        co2_at_vlm = means[epochs.index(median_vlm)] if median_vlm in epochs else 0

        ax.fill_between(epochs, 0, means, where=[e <= median_vlm for e in epochs],
                        color=color, alpha=0.3, label="Useful")
        ax.fill_between(epochs, co2_at_vlm, means,
                        where=[e >= median_vlm for e in epochs],
                        color="gray", alpha=0.3, label="Avoidable")

        ax.plot(epochs, means, color=color, linewidth=1.5)
        ax.fill_between(epochs, means - stds, means + stds, color=color, alpha=0.1)

        ax.axvline(x=median_vlm, color="gray", linestyle="--", linewidth=0.8)
        ax.axhline(y=co2_at_vlm, color="gray", linestyle=":", linewidth=0.6)

        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cumulative CO₂eq (g)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"Figure2_cumulative_co2.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved Figure 2")


def figure3_perlabel_heatmap(df_perlabel, df_loss, output_dir):
    """Per-label AUC heatmap at retrospective optimum."""
    import seaborn as sns

    model_aucs = {}
    for model in MODEL_ORDER:
        aucs_by_label = {}
        for seed in SEEDS:
            vlm_ep = get_vlm_epoch(df_loss, model, seed)
            mask = ((df_perlabel["model"] == model) & (df_perlabel["seed"] == seed) &
                    (df_perlabel["epoch"] == vlm_ep) & (df_perlabel["split"] == "test"))
            for _, row in df_perlabel[mask].iterrows():
                label = row["label"]
                if label not in aucs_by_label:
                    aucs_by_label[label] = []
                aucs_by_label[label].append(row["roc_auc"])
        model_aucs[model] = {l: np.mean(v) for l, v in aucs_by_label.items()}

    all_labels = list(model_aucs[MODEL_ORDER[0]].keys())
    mean_across = {l: np.mean([model_aucs[m].get(l, 0) for m in MODEL_ORDER])
                   for l in all_labels}
    labels_order = sorted(all_labels, key=lambda x: mean_across[x], reverse=True)

    matrix = np.array([[model_aucs[m].get(l, 0) for m in MODEL_ORDER]
                        for l in labels_order])
    col_labels = [MODEL_LABELS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(6, 8))
    sns.heatmap(matrix, annot=True, fmt=".3f", cmap="YlOrRd",
                xticklabels=col_labels, yticklabels=labels_order,
                ax=ax, vmin=0.6, vmax=0.9, cbar_kws={"label": "AUC"})
    ax.set_title("Per-Label Test AUC at Retrospective Optimum")

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"Figure3_perlabel_heatmap.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved Figure 3")


def figure4_carbon_efficiency(df_loss, df_overall, output_dir):
    """Figure 4: Carbon efficiency (AUC/kg CO₂eq) across training epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for idx, model in enumerate(MODEL_ORDER):
        ax = axes[idx]
        color = COLORS[model]
        marker = MARKERS[model]
        epochs_plot = list(range(1, 21))

        effs_by_epoch = {ep: [] for ep in epochs_plot}

        for seed in SEEDS:
            sub_loss = df_loss[(df_loss["model"] == model) &
                               (df_loss["seed"] == seed)].sort_values("epoch")
            for ep in epochs_plot:
                test_mask = ((df_overall["model"] == model) &
                             (df_overall["seed"] == seed) &
                             (df_overall["epoch"] == ep) &
                             (df_overall["split"] == "test"))
                if test_mask.sum() > 0:
                    auc = df_overall[test_mask].iloc[0]["macro_roc_auc"]
                    co2_kg = sub_loss[sub_loss["epoch"] == ep].iloc[0]["co2_kg_cum"]
                    if co2_kg > 0:
                        effs_by_epoch[ep].append(auc / co2_kg)

        means = np.array([np.mean(effs_by_epoch[ep]) if effs_by_epoch[ep] else 0
                          for ep in epochs_plot])
        stds = np.array([np.std(effs_by_epoch[ep], ddof=1)
                         if len(effs_by_epoch[ep]) > 1 else 0
                         for ep in epochs_plot])

        ax.plot(epochs_plot, means, color=color, linewidth=1.5,
                marker=marker, markersize=5,
                markerfacecolor=color, markeredgecolor=color)
        ax.fill_between(epochs_plot, means - stds, means + stds,
                        color=color, alpha=0.2)

        vlm_epochs = [get_vlm_epoch(df_loss, model, s) for s in SEEDS]
        median_vlm = int(np.median(vlm_epochs))
        ax.axvline(x=median_vlm, color="gray", linestyle="--", linewidth=0.8)

        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xlabel("Epoch")
        if idx == 0:
            ax.set_ylabel("Carbon Efficiency (AUC/kg CO₂eq)")
        ax.set_xlim([0, 20])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"Figure4_carbon_efficiency.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved Figure 4")


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript figures")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--output_dir", type=str, default="figures/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df_loss = pd.read_csv(os.path.join(args.results_dir, "loss_per_epoch.csv"))

    perlabel_path = os.path.join(args.results_dir, "metrics_per_label.csv")
    df_perlabel = pd.read_csv(perlabel_path) if os.path.exists(perlabel_path) else None

    overall_path = os.path.join(args.results_dir, "metrics_overall.csv")
    df_overall = pd.read_csv(overall_path) if os.path.exists(overall_path) else None

    print("Generating figures...")
    figure1_training_curves(df_loss, args.output_dir)
    figure2_cumulative_co2(df_loss, args.output_dir)

    if df_perlabel is not None:
        figure3_perlabel_heatmap(df_perlabel, df_loss, args.output_dir)

    if df_overall is not None:
        figure4_carbon_efficiency(df_loss, df_overall, args.output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
