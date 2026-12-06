"""Step 3 - Hypothesis 1: Sensitivity to Observation Noise & Grid Resolution Overfitting.

Hypothesis 1:
  On noisy regression data (Gaussian label noise sigma in {0.0, 0.01, 0.05, 0.10}),
  fine-grained grid extension (G >= 20) degrades KAN test RMSE on the clean target more
  severely than parameter-matched MLPs and shifts KAN's optimal grid size downward
  from G >= 50 to G <= 10.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Repository root added to sys.path so the local kan package resolves directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kan import KAN, create_dataset
from kan.MLP import MLP

from project_experiments.utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    configure_torch,
    count_kan_params,
    count_mlp_params,
    ensure_output_dirs,
    eval_rmse,
    safe_refine,
    save_csv,
    save_json,
    set_seed,
)


def eval_target_2d(x: torch.Tensor) -> torch.Tensor:
    """Compute the noise-free ground truth f(x, y) = exp(sin(pi*x) + y^2)."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def aggregate_seed_metrics(sub_rows: list[dict], model_name: str, sigma: float, grid: int) -> dict:
    """Compute mean and standard deviation across seeds for one (model, sigma, grid) group."""
    # Per-seed metric lists collected via explicit iteration
    clean_rmses: list[float] = []
    noisy_rmses: list[float] = []
    overfit_ratios: list[float] = []
    for row in sub_rows:
        clean_rmses.append(row["clean_test_rmse"])
        noisy_rmses.append(row["noisy_train_rmse"])
        overfit_ratios.append(row["overfit_ratio"])
    return {
        "model": model_name,
        "sigma": sigma,
        "grid": grid,
        "params": sub_rows[0]["params"],
        "clean_test_rmse_mean": float(np.mean(clean_rmses)),
        "clean_test_rmse_std": float(np.std(clean_rmses)),
        "noisy_train_rmse_mean": float(np.mean(noisy_rmses)),
        "overfit_ratio_mean": float(np.mean(overfit_ratios)),
    }


def filter_raw_rows(raw_rows: list[dict], sigma: float, model_name: str, grid: int | None = None) -> list[dict]:
    """Filter per-seed raw rows by noise level, model label, and optional grid size."""
    # Matching records for the requested configuration
    matched: list[dict] = []
    for row in raw_rows:
        if row["sigma"] != sigma or row["model"] != model_name:
            continue
        if grid is not None and row["grid"] != grid:
            continue
        matched.append(row)
    return matched


def main() -> None:
    """Evaluate KAN grid overfitting vs iso-parameter MLPs across noise levels."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()

    print("\n=== Step 3 - H1: Noise Sensitivity & Grid Extension Overfitting ===")
    # Gaussian noise standard deviations added strictly to training labels
    noise_levels = [0.0, 0.01, 0.05, 0.10]
    # KAN spline grid sizes swept per noise level
    grids = [3, 5, 10, 20, 50, 100]
    # MLP hidden widths matched in parameters (~151, ~415, ~1477 params)
    mlp_widths = [10, 18, 36]
    # Random seeds averaged for each condition
    seeds = [0, 1, 2]
    # LBFGS optimization steps run at each KAN grid stage
    steps_per_grid = 100

    # Per-seed evaluation rows across all noise levels and architectures
    raw_rows: list[dict] = []

    for sigma in noise_levels:
        print(f"\n--- Noise sigma = {sigma:.2f} ---")
        for seed in seeds:
            # Clean reference dataset; test split stays noise-free
            ds_clean = create_dataset(
                eval_target_2d, n_var=2, train_num=1000, test_num=1000, device=device, seed=seed
            )
            # Dedicated RNG for reproducible label noise per seed
            gen = torch.Generator(device=device).manual_seed(1000 + seed)
            # Additive zero-mean Gaussian noise vector on training targets
            noise = torch.randn(ds_clean["train_label"].shape, generator=gen, device=device) * sigma
            # Training dataset uses noisy labels while test evaluation uses clean labels
            ds_noisy = {
                "train_input": ds_clean["train_input"],
                "train_label": ds_clean["train_label"] + noise,
                "test_input": ds_clean["test_input"],
                "test_label": ds_clean["test_label"],
            }

            # 1) KAN [2,5,1] trained with progressive grid extension on noisy training labels
            set_seed(seed)
            # Progressively refined KAN instance
            kan_model = None
            for idx, g in enumerate(grids):
                if idx == 0:
                    kan_model = KAN(
                        width=[2, 5, 1], grid=g, k=3, seed=seed, device=device, auto_save=False
                    ).speed()
                else:
                    kan_model = safe_refine(kan_model, g, ds_noisy["train_input"]).speed()
                kan_model.fit(ds_noisy, opt="LBFGS", steps=steps_per_grid, log=steps_per_grid)

                # Evaluate RMSE against clean test targets and noisy training targets
                clean_test_rmse = eval_rmse(kan_model, ds_clean["test_input"], ds_clean["test_label"])
                noisy_train_rmse = eval_rmse(kan_model, ds_noisy["train_input"], ds_noisy["train_label"])
                # Active spline parameter count for grid g
                p_info = count_kan_params(kan_model)
                raw_rows.append({
                    "model": "KAN [2,5,1]",
                    "sigma": sigma,
                    "seed": seed,
                    "grid": g,
                    "params": p_info["paper_spline_params"],
                    "noisy_train_rmse": noisy_train_rmse,
                    "clean_test_rmse": clean_test_rmse,
                    "overfit_ratio": clean_test_rmse / max(noisy_train_rmse, 1e-12),
                })

            # 2) Iso-parameter MLP baselines trained on the identical noisy dataset
            for w in mlp_widths:
                # Two-hidden-layer MLP architecture string
                arch = [2, w, w, 1]
                set_seed(seed)
                # Baseline SiLU MLP
                mlp = MLP(width=arch, seed=seed, device=device)
                mlp.fit(ds_noisy, opt="LBFGS", steps=200, log=200)
                # Evaluate RMSE against clean test targets and noisy training targets
                clean_test_rmse = eval_rmse(mlp, ds_clean["test_input"], ds_clean["test_label"])
                noisy_train_rmse = eval_rmse(mlp, ds_noisy["train_input"], ds_noisy["train_label"])
                # Total trainable MLP parameter count
                n_params = count_mlp_params(mlp)
                raw_rows.append({
                    "model": f"MLP {arch}",
                    "sigma": sigma,
                    "seed": seed,
                    "grid": 0,
                    "params": n_params,
                    "noisy_train_rmse": noisy_train_rmse,
                    "clean_test_rmse": clean_test_rmse,
                    "overfit_ratio": clean_test_rmse / max(noisy_train_rmse, 1e-12),
                })

    # Seed-averaged metrics per (sigma, model, grid)
    summary_rows: list[dict] = []
    for sigma in noise_levels:
        for g in grids:
            kan_group = filter_raw_rows(raw_rows, sigma, "KAN [2,5,1]", grid=g)
            summary_rows.append(aggregate_seed_metrics(kan_group, "KAN [2,5,1]", sigma, g))
        for w in mlp_widths:
            arch_name = f"MLP [2, {w}, {w}, 1]"
            mlp_group = filter_raw_rows(raw_rows, sigma, arch_name)
            summary_rows.append(aggregate_seed_metrics(mlp_group, arch_name, sigma, 0))

    # Identify optimal grid size G* and best MLP per noise level
    opt_grid_by_sigma: dict[str, dict] = {}
    for sigma in noise_levels:
        # Best KAN configuration (lowest mean clean test RMSE) at this noise level
        best_kan = None
        # Fixed fine-grid G=100 KAN entry at this noise level
        g100_kan = None
        # Best MLP configuration (lowest mean clean test RMSE) at this noise level
        best_mlp = None
        for row in summary_rows:
            if row["sigma"] != sigma:
                continue
            if row["model"] == "KAN [2,5,1]":
                if best_kan is None or row["clean_test_rmse_mean"] < best_kan["clean_test_rmse_mean"]:
                    best_kan = row
                if row["grid"] == 100:
                    g100_kan = row
            elif row["model"].startswith("MLP"):
                if best_mlp is None or row["clean_test_rmse_mean"] < best_mlp["clean_test_rmse_mean"]:
                    best_mlp = row

        opt_grid_by_sigma[str(sigma)] = {
            "optimal_G": best_kan["grid"],
            "best_kan_rmse": best_kan["clean_test_rmse_mean"],
            "kan_G100_rmse": g100_kan["clean_test_rmse_mean"],
            "best_mlp_model": best_mlp["model"],
            "best_mlp_rmse": best_mlp["clean_test_rmse_mean"],
        }
        print(
            f"sigma={sigma:.2f} | Optimal G*={best_kan['grid']:3d} (RMSE={best_kan['clean_test_rmse_mean']:.4e}) | "
            f"KAN G=100 RMSE={g100_kan['clean_test_rmse_mean']:.4e} | "
            f"Best {best_mlp['model']} RMSE={best_mlp['clean_test_rmse_mean']:.4e}"
        )

    # Create 2-panel H1 summary figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Left panel: clean test RMSE vs grid size G for each noise level
    ax1 = axes[0]
    # Right panel: bar comparison of Optimal-G* KAN, G=100 KAN, and best MLP
    ax2 = axes[1]

    for sigma in noise_levels:
        # Series values collected in grid order
        gs: list[int] = []
        means: list[float] = []
        stds: list[float] = []
        for row in summary_rows:
            if row["sigma"] == sigma and row["model"] == "KAN [2,5,1]":
                gs.append(row["grid"])
                means.append(row["clean_test_rmse_mean"])
                stds.append(row["clean_test_rmse_std"])
        ax1.errorbar(gs, means, yerr=stds, marker="o", capsize=3, label=rf"KAN $\sigma={sigma}$")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("KAN Grid Size G")
    ax1.set_ylabel("Clean Test RMSE")
    ax1.set_title("H1: Optimal KAN Grid Shifts Downward Under Noise")
    ax1.legend()

    # Bar heights and x-axis tick labels built explicitly across noise levels
    best_kan_vals: list[float] = []
    g100_kan_vals: list[float] = []
    best_mlp_vals: list[float] = []
    sigma_labels: list[str] = []
    for s in noise_levels:
        sigma_key = str(s)
        best_kan_vals.append(opt_grid_by_sigma[sigma_key]["best_kan_rmse"])
        g100_kan_vals.append(opt_grid_by_sigma[sigma_key]["kan_G100_rmse"])
        best_mlp_vals.append(opt_grid_by_sigma[sigma_key]["best_mlp_rmse"])
        sigma_labels.append(rf"$\sigma={s}$")

    # Bar positions along x-axis
    x_idx = np.arange(len(noise_levels))
    # Bar width for grouped 3-model comparison
    bw = 0.25
    ax2.bar(x_idx - bw, best_kan_vals, width=bw, label="KAN (Optimal G*)")
    ax2.bar(x_idx, g100_kan_vals, width=bw, label="KAN (G=100)")
    ax2.bar(x_idx + bw, best_mlp_vals, width=bw, label="Best Iso-Param MLP")
    ax2.set_yscale("log")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(sigma_labels)
    ax2.set_ylabel("Clean Test RMSE (log scale)")
    ax2.set_title("H1: Fine-Grid KAN (G=100) vs Optimal G* vs MLP")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "h1_noise_sensitivity.png", dpi=180)
    plt.close(fig)

    save_csv(raw_rows, RESULTS_DIR / "step3_h1_raw.csv")
    save_csv(summary_rows, RESULTS_DIR / "step3_h1_summary.csv")
    save_json({"optimal_grid_summary": opt_grid_by_sigma, "summary": summary_rows}, RESULTS_DIR / "step3_h1_noise_sensitivity.json")
    print("\nSaved H1 noise sensitivity results and figure.")


if __name__ == "__main__":
    main()
