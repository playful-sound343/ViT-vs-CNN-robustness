"""Paired statistics for the multi-seed results: ResNet34 vs ViT-S/16.

For every condition (clean, band dropout, band groups, sensor noise, haze) this computes
per-model means with t-based confidence intervals, a paired t-test across seeds, Cohen's d,
and Benjamini-Hochberg FDR-adjusted p-values across all conditions.

Run: python -m robustness.stats [per_seed_results.csv] [output.csv]
Defaults: results/per_seed_results.csv -> results/final_stats.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from robustness import paths

MODELS = ("ResNet34", "ViT-S/16")
CONF_LEVEL = 0.95
FDR_ALPHA = 0.05


def compute_ci(values, confidence=CONF_LEVEL):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return mean, (mean, mean)
    margin = stats.t.ppf((1 + confidence) / 2, df=len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, (mean - margin, mean + margin)


def cohens_d_paired(x, y):
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    return diff.mean() / (diff.std(ddof=1) + 1e-8)


def interpret_d(d):
    d = abs(d)
    if d < 0.2:
        return "negligible"
    if d < 0.5:
        return "small"
    if d < 0.8:
        return "medium"
    return "large"


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    long = per_seed.melt(id_vars=["seed", "model"], var_name="metric", value_name="value")
    long["metric"] = long["metric"].replace({"clean_acc": "clean"})

    rows = []
    for metric, df_m in long.groupby("metric", sort=False):
        # Pair the two models run-by-run on the same seed.
        wide = df_m.pivot(index="seed", columns="model", values="value").dropna(subset=list(MODELS))
        if len(wide) < 2:
            continue
        resnet, vit = wide[MODELS[0]].to_numpy(), wide[MODELS[1]].to_numpy()

        r_mean, r_ci = compute_ci(resnet)
        v_mean, v_ci = compute_ci(vit)
        d = cohens_d_paired(resnet, vit)
        _, p_val = stats.ttest_rel(resnet, vit)

        rows.append({
            "Metric": metric,
            "ResNet Mean (%)": r_mean * 100,
            "ResNet CI Low (%)": r_ci[0] * 100,
            "ResNet CI High (%)": r_ci[1] * 100,
            "ViT Mean (%)": v_mean * 100,
            "ViT CI Low (%)": v_ci[0] * 100,
            "ViT CI High (%)": v_ci[1] * 100,
            "Cohen_d": d,
            "Effect Size": interpret_d(d),
            "p_value": p_val,
        })

    results = pd.DataFrame(rows)
    reject, p_bh, _, _ = multipletests(results["p_value"], alpha=FDR_ALPHA, method="fdr_bh")
    results["p_value_BH"] = p_bh
    results[f"Significant (FDR<{FDR_ALPHA})"] = reject
    return results.sort_values("p_value").reset_index(drop=True)


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else paths.RESULTS_DIR / "per_seed_results.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else paths.RESULTS_DIR / "final_stats.csv"
    results = summarize(pd.read_csv(src))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(results.to_string(index=False))
    results.to_csv(dst, index=False)
    print(f"\nSaved {len(results)} conditions to {dst}")


if __name__ == "__main__":
    main()
