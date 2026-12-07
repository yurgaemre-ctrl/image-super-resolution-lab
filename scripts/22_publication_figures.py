"""Render revised figures from existing metrics and held-out predictions."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "figures/phase12"
    groups = pd.read_csv(ROOT / "metrics/variability_deciles.csv")
    predictions = np.load(
        ROOT / "outputs/calibration/M2_combined_heldout_predictions.npy"
    )
    q95 = predictions[..., 2]
    ceiling = np.nanpercentile(q95, 99)
    output.mkdir(parents=True, exist_ok=True)

    metrics = ROOT / "metrics"
    replicates = pd.read_csv(metrics / "bootstrap_replicates.csv")
    internal = pd.read_csv(metrics / "zssr_controlled_exact4x.csv")
    baselines = pd.read_csv(metrics / "controlled_exact4x.csv")
    summary = json.loads((metrics / "bootstrap_summary.json").read_text(encoding="utf-8-sig"))

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.scatter(replicates.replicate, replicates.psnr_db, label="Bootstrap replicates")
    ax.axhline(internal.psnr_db.iloc[0], linestyle="--", label="Standalone ZSSR-inspired CNN")
    ax.axhline(
        baselines.loc[baselines.method == "lanczos", "psnr_db"].iloc[0],
        linestyle=":", label="Lanczos",
    )
    ax.axhline(
        summary["ensemble_metrics"]["psnr_db"],
        linestyle="-.", label="Bootstrap ensemble",
    )
    ax.set(
        xlabel="Bootstrap replicate", ylabel="PSNR (dB)",
        title="Controlled reconstruction fidelity by bootstrap replicate",
        xticks=replicates.replicate,
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(output / "07_bootstrap_performance.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for region, group in groups.groupby("region"):
        ax.plot(group.decile, group.mean_error, marker="o", label=region)
    ax.set(
        xlabel="Realized variability quantile group",
        ylabel="Mean pixel RGB RMSE (8-bit intensity units)",
        title="Controlled reconstruction error by variability group",
        xticks=sorted(groups.decile.unique()),
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(output / "09_variability_quantile_groups.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 10), layout="constrained")
    image = ax.imshow(np.ma.masked_invalid(q95), cmap="magma", vmin=0, vmax=ceiling)
    ax.set_title("Predicted 95th percentile of controlled reconstruction error")
    ax.axis("off")
    fig.colorbar(image, ax=ax, extend="max", label="Upper q95 (8-bit intensity units)")
    fig.savefig(output / "13_predicted_upper_error_quantile.png", dpi=300)
    plt.close(fig)
    print(f"q95 color display clipped at {ceiling:.8f} intensity units")


if __name__ == "__main__":
    main()
