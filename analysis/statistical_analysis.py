"""
Statistical analysis of training policy comparison results.

Computes:
- Training policy outcomes (retrospective, early stopping, fixed 20)
- Paired t-tests with Bonferroni correction
- Carbon efficiency (AUC/kg CO₂eq)
- EPA smartphone charge equivalencies
- Summary tables for manuscript

Usage:
    python analysis/statistical_analysis.py --results_dir results/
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


def get_early_stop_epoch_maxep(df_loss, model, seed, patience, max_epoch):
    """Simulate early stopping with a given patience and maximum-epoch cap.

    Training is limited to epochs 1..max_epoch. If the patience window does
    not elapse before max_epoch, training stops at max_epoch.
    """
    mask = (df_loss["model"] == model) & (df_loss["seed"] == seed)
    subset = df_loss[mask].sort_values("epoch")
    subset = subset[subset["epoch"] <= max_epoch]

    best_val = float("inf")
    counter = 0
    stop_ep = int(subset["epoch"].max())

    for _, row in subset.iterrows():
        if int(row["epoch"]) == 0:
            continue  # epoch 0 is the pretrained baseline, not a training epoch
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            stop_ep = int(row["epoch"])
            break

    return stop_ep


def compute_sensitivity(df_loss, df_overall):
    """
    Reproduce the sensitivity analysis (Supplemental Table S5 and the
    maximum-epoch comparison reported in the Results).

    For each architecture, early-stopping emissions and deployed test AUC
    are recomputed across patience values (3, 5, 10) at a 20-epoch maximum,
    and for patience 10 at a 15-epoch maximum. Savings are expressed
    relative to fixed training at the corresponding maximum duration.

    Returns
    -------
    pd.DataFrame with per-architecture, per-configuration summary rows.
    """
    seeds = sorted(df_loss["seed"].unique())
    models = sorted(df_loss["model"].unique())
    rows = []

    def co2_g_at(sub, ep):
        return sub[sub["epoch"] == ep].iloc[0]["co2_kg_cum"] * 1000

    def best_ckpt_upto(sub, stop_ep):
        window = sub[(sub["epoch"] >= 1) & (sub["epoch"] <= stop_ep)]
        return int(window.loc[window["val_loss"].idxmin(), "epoch"])

    def deployed_auc(model, seed, ep):
        mask = ((df_overall["model"] == model) & (df_overall["seed"] == seed) &
                (df_overall["epoch"] == ep) & (df_overall["split"] == "test"))
        return df_overall[mask].iloc[0]["macro_roc_auc"] if mask.sum() else np.nan

    configs = [(3, 20), (5, 20), (10, 20), (10, 15)]

    for model in models:
        for patience, max_ep in configs:
            stops, es_co2, savings, aucs = [], [], [], []
            for seed in seeds:
                sub = df_loss[(df_loss["model"] == model) &
                              (df_loss["seed"] == seed)].sort_values("epoch")
                stop = get_early_stop_epoch_maxep(df_loss, model, seed,
                                                  patience, max_ep)
                dep = best_ckpt_upto(sub, stop)
                es = co2_g_at(sub, stop)
                fixed = co2_g_at(sub, max_ep)
                stops.append(stop)
                es_co2.append(es)
                savings.append((fixed - es) / fixed * 100.0)
                aucs.append(deployed_auc(model, seed, dep) if df_overall is not None
                            else np.nan)

            rows.append({
                "model": MODEL_LABELS.get(model, model),
                "patience": patience,
                "max_epoch": max_ep,
                "stop_epoch_median": int(np.median(stops)),
                "stop_epoch_min": int(np.min(stops)),
                "stop_epoch_max": int(np.max(stops)),
                "co2_g_mean": np.mean(es_co2),
                "co2_g_sd": np.std(es_co2, ddof=1),
                "energy_wh_mean": np.mean(es_co2) / 170.0 * 1000.0,
                "energy_wh_sd": np.std(es_co2, ddof=1) / 170.0 * 1000.0,
                "savings_pct_mean": np.mean(savings),
                "deployed_auc_mean": np.nanmean(aucs),
                "deployed_auc_sd": np.nanstd(aucs, ddof=1),
            })

    return pd.DataFrame(rows)


def compute_policy_outcomes(df_loss):
    """
    Compute outcomes for each training policy across all models and seeds.

    Returns
    -------
    pd.DataFrame with per-seed outcomes for each policy
    """
    seeds = sorted(df_loss["seed"].unique())
    models = sorted(df_loss["model"].unique())

    results = []

    for model in models:
        for seed in seeds:
            sub = df_loss[(df_loss["model"] == model) &
                          (df_loss["seed"] == seed)].sort_values("epoch")

            # Retrospective optimal
            vlm_ep = get_vlm_epoch(df_loss, model, seed)
            co2_checkpoint_g = sub.loc[sub["val_loss"].idxmin(), "co2_kg_cum"] * 1000
            co2_checkpoint_kg = sub.loc[sub["val_loss"].idxmin(), "co2_kg_cum"]
            co2_full_g = sub.iloc[-1]["co2_kg_cum"] * 1000
            co2_full_kg = sub.iloc[-1]["co2_kg_cum"]

            # Early stopping
            es_ep = get_early_stop_epoch(df_loss, model, seed, patience=10)
            co2_es_g = sub[sub["epoch"] == es_ep].iloc[0]["co2_kg_cum"] * 1000
            co2_es_kg = sub[sub["epoch"] == es_ep].iloc[0]["co2_kg_cum"]

            # GPU hours
            gpu_retro = sub.loc[sub["val_loss"].idxmin(), "gpu_hours_cum"]
            gpu_full = sub.iloc[-1]["gpu_hours_cum"]

            results.append({
                "model": model,
                "seed": seed,
                "vlm_epoch": vlm_ep,
                "es_epoch": es_ep,
                "co2_checkpoint_g": co2_checkpoint_g,
                "co2_checkpoint_kg": co2_checkpoint_kg,
                "co2_full_g": co2_full_g,
                "co2_full_kg": co2_full_kg,
                "co2_es_g": co2_es_g,
                "co2_es_kg": co2_es_kg,
                "co2_avoidable_g": co2_full_g - co2_es_g,
                "waste_pct": (1 - co2_checkpoint_g / co2_full_g) * 100,
                "es_savings_pct": (1 - co2_es_g / co2_full_g) * 100,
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
        })

        # Test 2: CO2 early stopping vs fixed 20
        t_co2, p_co2 = stats.ttest_rel(es_co2s, f20_co2s)
        results.append({
            "model": MODEL_LABELS.get(model, model),
            "comparison": "CO2: early stopping vs fixed 20",
            "t_statistic": t_co2,
            "p_value": p_co2,
        })

    return pd.DataFrame(results)


def compute_carbon_efficiency(outcomes, df_overall):
    """
    Compute carbon efficiency as AUC / kg CO₂eq for each policy.

    Two denominators are computed:
    - Total Generated: all emissions under the training policy
    - Deployed Checkpoint: emissions up to the deployed checkpoint only
    """
    seeds = sorted(outcomes["seed"].unique())
    models = sorted(outcomes["model"].unique())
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

            # Carbon efficiency = AUC / kg CO₂eq
            # Total Generated denominator
            eff_retro_total = retro_auc / row["co2_full_kg"]
            eff_es_total = retro_auc / row["co2_es_kg"]
            eff_f20_total = f20_auc / row["co2_full_kg"]

            # Deployed Checkpoint denominator
            eff_retro_ckpt = retro_auc / row["co2_checkpoint_kg"]
            eff_es_ckpt = retro_auc / row["co2_checkpoint_kg"]
            eff_f20_ckpt = f20_auc / row["co2_full_kg"]  # same as total for F20

            results.append({
                "model": model,
                "seed": seed,
                "eff_retro_total": eff_retro_total,
                "eff_es_total": eff_es_total,
                "eff_f20_total": eff_f20_total,
                "eff_retro_ckpt": eff_retro_ckpt,
                "eff_es_ckpt": eff_es_ckpt,
                "eff_f20_ckpt": eff_f20_ckpt,
            })

    return pd.DataFrame(results)


def smartphone_equivalencies(grams_co2):
    """Convert grams CO2eq to smartphone charges (EPA)."""
    return grams_co2 / EPA_GRAMS_PER_SMARTPHONE_CHARGE


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis")
    parser.add_argument("--results_dir", type=str, default="results/")
    args = parser.parse_args()

    # Load compiled results
    df_loss = pd.read_csv(os.path.join(args.results_dir, "loss_per_epoch.csv"))

    overall_path = os.path.join(args.results_dir, "metrics_overall.csv")
    df_overall = pd.read_csv(overall_path) if os.path.exists(overall_path) else None

    # Compute policy outcomes
    outcomes = compute_policy_outcomes(df_loss)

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
        print(f"  Waste %:           {sub['waste_pct'].mean():.1f}%")
        print(f"  ES savings %:      {sub['es_savings_pct'].mean():.1f}%")

    # EPA equivalencies
    print("\n=== EPA SMARTPHONE EQUIVALENCIES ===")
    print(f"(1 charge = {EPA_GRAMS_PER_SMARTPHONE_CHARGE} g CO2eq)")
    mean_avoidable = outcomes["co2_avoidable_g"].mean()
    print(f"  Avoidable per run: {mean_avoidable:.1f} g = "
          f"{smartphone_equivalencies(mean_avoidable):.1f} charges")
    print(f"  Scaled 50 runs:  {mean_avoidable * 50 / 1000:.1f} kg = "
          f"{smartphone_equivalencies(mean_avoidable * 50):.0f} charges")
    print(f"  Scaled 100 runs: {mean_avoidable * 100 / 1000:.1f} kg = "
          f"{smartphone_equivalencies(mean_avoidable * 100):.0f} charges")

    if df_overall is not None:
        # Paired t-tests
        print("\n=== PAIRED T-TESTS (Bonferroni corrected, 6 tests) ===")
        print(f"Adjusted significance threshold: P < {0.05 / 6:.4f}")
        ttest_results = run_paired_ttests(outcomes, df_overall)
        for _, row in ttest_results.iterrows():
            sig = "***" if row["p_value"] < 0.001 else "ns"
            print(f"  {row['model']} | {row['comparison']}: "
                  f"t={row['t_statistic']:.2f}, P={row['p_value']:.6f} {sig}")

        # Carbon efficiency
        print("\n=== CARBON EFFICIENCY (AUC/kg CO₂eq) ===")
        eff_df = compute_carbon_efficiency(outcomes, df_overall)
        for model in sorted(eff_df["model"].unique()):
            ml = MODEL_LABELS.get(model, model)
            sub = eff_df[eff_df["model"] == model]
            print(f"  {ml}:")
            print(f"    Early stopping (total):  {sub['eff_es_total'].mean():.1f} "
                  f"± {sub['eff_es_total'].std(ddof=1):.1f}")
            print(f"    Retrospective (total):   {sub['eff_retro_total'].mean():.1f} "
                  f"± {sub['eff_retro_total'].std(ddof=1):.1f}")
            print(f"    Fixed 20 (total):        {sub['eff_f20_total'].mean():.1f} "
                  f"± {sub['eff_f20_total'].std(ddof=1):.1f}")
            print(f"    Retro (checkpoint):      {sub['eff_retro_ckpt'].mean():.1f} "
                  f"± {sub['eff_retro_ckpt'].std(ddof=1):.1f}")
            pct = (sub['eff_es_total'].mean() / sub['eff_f20_total'].mean() - 1) * 100
            print(f"    ES vs F20 improvement:   +{pct:.0f}%")

        # Sensitivity analysis (Supplemental Table S5 + max-epoch comparison)
        print("\n=== SENSITIVITY ANALYSIS (patience 3/5/10; max-epoch 15/20) ===")
        sens = compute_sensitivity(df_loss, df_overall)
        for model_label in sens["model"].unique():
            print(f"  {model_label}:")
            msub = sens[sens["model"] == model_label]
            for _, r in msub.iterrows():
                stop_str = (f"{r['stop_epoch_median']} "
                            f"({r['stop_epoch_min']}-{r['stop_epoch_max']})")
                sav = "" if r["patience"] == 10 and r["max_epoch"] == 20 else ""
                print(f"    patience {int(r['patience'])}, max {int(r['max_epoch'])}: "
                      f"stop {stop_str}, "
                      f"{r['co2_g_mean']:.1f} ± {r['co2_g_sd']:.1f} g "
                      f"({r['energy_wh_mean']:.0f} ± {r['energy_wh_sd']:.0f} Wh), "
                      f"savings {r['savings_pct_mean']:.1f}%, "
                      f"AUC {r['deployed_auc_mean']:.3f} ± {r['deployed_auc_sd']:.3f}")

        # Save Table S5 (patience sweep at max-epoch 20) to CSV
        s5 = sens[sens["max_epoch"] == 20].copy()
        s5_out = os.path.join(args.results_dir, "TableS5_sensitivity_patience.csv")
        s5.to_csv(s5_out, index=False)
        print(f"\n  Saved: {s5_out}")

    print("\nDone.")


if __name__ == "__main__":
    main()
