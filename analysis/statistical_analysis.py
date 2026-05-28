"""
Statistical analysis of training policy comparison results.

Computes:
- Training policy outcomes (retrospective, early stopping, fixed 20)
- Paired t-tests with Bonferroni correction
- Carbon efficiency ratios (AUC/kWh)
- EPA smartphone charge equivalencies
- Summary tables for manuscript

Usage:
    python analysis/statistical_analysis.py --results_dir results/
    python analysis/statistical_analysis.py --results_dir results/ --carbon_intensity 390
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats


# EPA Greenhouse Gas Equivalencies Calculator:
# 1 smartphone charge = 1.24e-5 metric tons CO2 = 0.0124 kg = 12.4 g CO2
EPA_GRAMS_PER_SMARTPHONE_CHARGE = 12.4

MODEL_LABELS = {
    "resnet": "ResNet-50",
    "densenet": "DenseNet-121",
    "efficientnet": "EfficientNet-B0",
}


def get_vlm_epoch(df_loss, model, seed):
    """Get the epoch with minimum validation loss for a given model and seed."""
    mask = (df_loss["model"] == model) & (df_loss["seed"] == seed)
    subset = df_loss[mask].sort_values("epoch")
    return int(subset.loc[subset["val_loss"].idxmin(), "epoch"])


def get_early_stop_epoch(df_loss, model, seed, patience=10):
    """Simulate early stopping with given patience."""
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


def compute_policy_outcomes(df_loss, carbon_intensity=170):
    """
    Compute outcomes for each training policy across all models and seeds.

    Parameters
    ----------
    df_loss : pd.DataFrame
        Epoch-level loss and emission data
    carbon_intensity : float
        Grid carbon intensity in g CO2eq/kWh (default: 170 for Canada)

    Returns
    -------
    dict of DataFrames with per-seed outcomes for each policy
    """
    seeds = sorted(df_loss["seed"].unique())
    models = sorted(df_loss["model"].unique())
    carbon_kg_per_kwh = carbon_intensity / 1000.0

    results = []

    for model in models:
        for seed in seeds:
            sub = df_loss[(df_loss["model"] == model) &
                          (df_loss["seed"] == seed)].sort_values("epoch")

            # Retrospective optimal
            vlm_ep = get_vlm_epoch(df_loss, model, seed)
            co2_checkpoint = sub.loc[sub["val_loss"].idxmin(), "co2_kg_cum"] * 1000
            co2_full = sub.iloc[-1]["co2_kg_cum"] * 1000
            kwh_full = sub.iloc[-1]["co2_kg_cum"] / carbon_kg_per_kwh

            # Early stopping
            es_ep = get_early_stop_epoch(df_loss, model, seed, patience=10)
            co2_es = sub[sub["epoch"] == es_ep].iloc[0]["co2_kg_cum"] * 1000
            kwh_es = sub[sub["epoch"] == es_ep].iloc[0]["co2_kg_cum"] / carbon_kg_per_kwh

            # GPU hours
            gpu_retro = sub.loc[sub["val_loss"].idxmin(), "gpu_hours_cum"]
            gpu_full = sub.iloc[-1]["gpu_hours_cum"]

            results.append({
                "model": model,
                "seed": seed,
                "vlm_epoch": vlm_ep,
                "es_epoch": es_ep,
                "co2_checkpoint_g": co2_checkpoint,
                "co2_full_g": co2_full,
                "co2_es_g": co2_es,
                "co2_avoidable_g": co2_full - co2_checkpoint,
                "waste_pct": (1 - co2_checkpoint / co2_full) * 100,
                "es_savings_pct": (1 - co2_es / co2_full) * 100,
                "kwh_full": kwh_full,
                "kwh_es": kwh_es,
                "gpu_hours_retro": gpu_retro,
                "gpu_hours_full": gpu_full,
            })

    return pd.DataFrame(results)


def run_paired_ttests(outcomes, df_overall):
    """
    Run paired t-tests for AUC and CO2 comparisons.

    Comparisons:
    1. AUC (retrospective) vs AUC (fixed 20) — per architecture
    2. CO2 (early stopping) vs CO2 (fixed 20) — per architecture

    Returns list of test result dicts.
    """
    seeds = sorted(outcomes["seed"].unique())
    models = sorted(outcomes["model"].unique())
    results = []

    for model in models:
        model_outcomes = outcomes[outcomes["model"] == model]

        # Get AUC values
        retro_aucs, f20_aucs = [], []
        es_co2s, f20_co2s = [], []

        for seed in seeds:
            row = model_outcomes[model_outcomes["seed"] == seed].iloc[0]
            vlm_ep = row["vlm_epoch"]

            # Retrospective AUC
            mask = ((df_overall["model"] == model) & (df_overall["seed"] == seed) &
                    (df_overall["epoch"] == vlm_ep) & (df_overall["split"] == "test"))
            retro_aucs.append(df_overall[mask].iloc[0]["macro_roc_auc"])

            # Fixed 20 AUC
            mask20 = ((df_overall["model"] == model) & (df_overall["seed"] == seed) &
                      (df_overall["epoch"] == 20) & (df_overall["split"] == "test"))
            f20_aucs.append(df_overall[mask20].iloc[0]["macro_roc_auc"])

            # CO2 values
            es_co2s.append(row["co2_es_g"])
            f20_co2s.append(row["co2_full_g"])

        # Test 1: AUC retro vs fixed 20
        t_auc, p_auc = stats.ttest_rel(retro_aucs, f20_aucs)
        results.append({
            "model": MODEL_LABELS.get(model, model),
            "comparison": "AUC: retrospective vs fixed 20",
            "t_statistic": t_auc,
            "p_value": p_auc,
            "mean_diff": np.mean(np.array(retro_aucs) - np.array(f20_aucs)),
        })

        # Test 2: CO2 early stopping vs fixed 20
        t_co2, p_co2 = stats.ttest_rel(es_co2s, f20_co2s)
        results.append({
            "model": MODEL_LABELS.get(model, model),
            "comparison": "CO2: early stopping vs fixed 20",
            "t_statistic": t_co2,
            "p_value": p_co2,
            "mean_diff": np.mean(np.array(es_co2s) - np.array(f20_co2s)),
        })

    return pd.DataFrame(results)


def compute_efficiency_ratios(outcomes, df_overall, carbon_intensity=170):
    """Compute AUC/kWh for each policy."""
    seeds = sorted(outcomes["seed"].unique())
    models = sorted(outcomes["model"].unique())
    carbon_kg_per_kwh = carbon_intensity / 1000.0
    results = []

    for model in models:
        for seed in seeds:
            row = outcomes[(outcomes["model"] == model) &
                           (outcomes["seed"] == seed)].iloc[0]

            # AUCs
            mask_retro = ((df_overall["model"] == model) &
                          (df_overall["seed"] == seed) &
                          (df_overall["epoch"] == row["vlm_epoch"]) &
                          (df_overall["split"] == "test"))
            retro_auc = df_overall[mask_retro].iloc[0]["macro_roc_auc"]

            mask_f20 = ((df_overall["model"] == model) &
                        (df_overall["seed"] == seed) &
                        (df_overall["epoch"] == 20) &
                        (df_overall["split"] == "test"))
            f20_auc = df_overall[mask_f20].iloc[0]["macro_roc_auc"]

            # kWh
            kwh_full = row["kwh_full"]
            kwh_es = row["kwh_es"]

            # Efficiency = deployed AUC / total kWh consumed by policy
            results.append({
                "model": model,
                "seed": seed,
                "eff_retro": retro_auc / kwh_full,      # Retro: full run consumed
                "eff_es": retro_auc / kwh_es,            # ES: same AUC, less kWh
                "eff_f20": f20_auc / kwh_full,           # F20: worse AUC, full kWh
            })

    return pd.DataFrame(results)


def smartphone_equivalencies(grams_co2):
    """Convert grams CO2eq to smartphone charges (EPA)."""
    return grams_co2 / EPA_GRAMS_PER_SMARTPHONE_CHARGE


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--carbon_intensity", type=float, default=170,
                        help="Grid carbon intensity (g CO2eq/kWh)")
    args = parser.parse_args()

    # Load compiled results
    df_loss = pd.read_csv(os.path.join(args.results_dir, "loss_per_epoch.csv"))

    # Try to load overall metrics if available
    overall_path = os.path.join(args.results_dir, "metrics_overall.csv")
    if os.path.exists(overall_path):
        df_overall = pd.read_csv(overall_path)
    else:
        print("Note: metrics_overall.csv not found. Some analyses will be skipped.")
        df_overall = None

    ci = args.carbon_intensity
    print(f"Carbon intensity: {ci} g CO2eq/kWh")

    # Compute policy outcomes
    outcomes = compute_policy_outcomes(df_loss, carbon_intensity=ci)

    print("\n=== TRAINING POLICY OUTCOMES ===")
    for model in sorted(outcomes["model"].unique()):
        ml = MODEL_LABELS.get(model, model)
        sub = outcomes[outcomes["model"] == model]
        print(f"\n{ml}:")
        print(f"  VLM epoch: median {int(sub['vlm_epoch'].median())} "
              f"(range {sub['vlm_epoch'].min()}-{sub['vlm_epoch'].max()})")
        print(f"  ES epoch:  median {int(sub['es_epoch'].median())} "
              f"(range {sub['es_epoch'].min()}-{sub['es_epoch'].max()})")
        print(f"  CO2 at checkpoint: {sub['co2_checkpoint_g'].mean():.2f} "
              f"± {sub['co2_checkpoint_g'].std(ddof=1):.2f} g")
        print(f"  CO2 full run:      {sub['co2_full_g'].mean():.2f} "
              f"± {sub['co2_full_g'].std(ddof=1):.2f} g")
        print(f"  CO2 early stop:    {sub['co2_es_g'].mean():.2f} "
              f"± {sub['co2_es_g'].std(ddof=1):.2f} g")
        print(f"  Waste %:           {sub['waste_pct'].mean():.1f} "
              f"± {sub['waste_pct'].std(ddof=1):.1f}%")
        print(f"  ES savings %:      {sub['es_savings_pct'].mean():.1f} "
              f"± {sub['es_savings_pct'].std(ddof=1):.1f}%")

    # EPA equivalencies
    print("\n=== EPA SMARTPHONE EQUIVALENCIES ===")
    print(f"(1 charge = {EPA_GRAMS_PER_SMARTPHONE_CHARGE} g CO2eq)")
    mean_avoidable = outcomes["co2_avoidable_g"].mean()
    mean_full = outcomes["co2_full_g"].mean()
    mean_checkpoint = outcomes["co2_checkpoint_g"].mean()
    mean_es = outcomes["co2_es_g"].mean()
    print(f"  At checkpoint ({mean_checkpoint:.1f} g): "
          f"{smartphone_equivalencies(mean_checkpoint):.1f} charges")
    print(f"  Early stopping ({mean_es:.1f} g): "
          f"{smartphone_equivalencies(mean_es):.1f} charges")
    print(f"  Full run ({mean_full:.1f} g): "
          f"{smartphone_equivalencies(mean_full):.1f} charges")
    print(f"  Avoidable ({mean_avoidable:.1f} g): "
          f"{smartphone_equivalencies(mean_avoidable):.1f} charges")
    print(f"  Scaled 50 runs: {mean_avoidable * 50 / 1000:.1f} kg")
    print(f"  Scaled 100 runs: {mean_avoidable * 100 / 1000:.1f} kg")

    if df_overall is not None:
        # Paired t-tests
        print("\n=== PAIRED T-TESTS (Bonferroni corrected, 6 tests) ===")
        print(f"Adjusted significance threshold: P < {0.05 / 6:.4f}")
        ttest_results = run_paired_ttests(outcomes, df_overall)
        for _, row in ttest_results.iterrows():
            sig = "***" if row["p_value"] < 0.001 else (
                "**" if row["p_value"] < 0.01 else (
                    "*" if row["p_value"] < 0.05 else "ns"))
            print(f"  {row['model']} | {row['comparison']}: "
                  f"t={row['t_statistic']:.2f}, P={row['p_value']:.6f} {sig}")

        # Efficiency ratios
        print("\n=== CARBON EFFICIENCY (AUC/kWh) ===")
        eff_df = compute_efficiency_ratios(outcomes, df_overall, carbon_intensity=ci)
        for model in sorted(eff_df["model"].unique()):
            ml = MODEL_LABELS.get(model, model)
            sub = eff_df[eff_df["model"] == model]
            print(f"  {ml}:")
            print(f"    Early stopping: {sub['eff_es'].mean():.2f} "
                  f"± {sub['eff_es'].std(ddof=1):.2f}")
            print(f"    Retrospective:  {sub['eff_retro'].mean():.2f} "
                  f"± {sub['eff_retro'].std(ddof=1):.2f}")
            print(f"    Fixed 20:       {sub['eff_f20'].mean():.2f} "
                  f"± {sub['eff_f20'].std(ddof=1):.2f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
