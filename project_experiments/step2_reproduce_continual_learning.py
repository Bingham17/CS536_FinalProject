"""Step 2C: Baseline Reproduction of Fig. 3.4 (Continual Learning on 5 Gaussian Peaks).

Follows tutorials/Example/Example_8_continual_learning.ipynb and Paper Section 3.5:
  - 1D regression task with 5 Gaussian peaks presented sequentially (Phases 1..5).
  - Compares KAN [1,1] (grid=200, base_fun='zero', sp_trainable=False, sb_trainable=False)
    against MLP [1,100,100,1] (SiLU) trained sequentially with LBFGS.
  - Quantifies catastrophic forgetting via per-peak RMSE after each phase.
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

from kan import KAN
from kan.MLP import MLP

from project_experiments.utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    configure_torch,
    ensure_output_dirs,
    eval_rmse,
    save_csv,
    save_json,
    set_seed,
)


def main() -> None:
    """Run the 5-phase 1D continual learning benchmark and plot Fig. 3.4."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()
    set_seed(0)

    print("\n=== Reproducing Fig. 3.4: 1D Continual Learning (5 Gaussian Peaks) ===")
    # Number of sequential Gaussian peak phases
    n_peak = 5
    # Training points sampled within each peak sub-interval
    n_num_per_peak = 100
    # Total evaluation points across [-1, 1]
    n_sample = n_peak * n_num_per_peak

    # Dense uniform evaluation grid spanning all 5 peaks
    x_grid = torch.linspace(-1.0, 1.0, steps=n_sample, device=device)
    # Evenly spaced centers for the 5 1D Gaussian peaks
    x_centers = 2.0 / n_peak * (np.arange(n_peak) - n_peak / 2.0 + 0.5)

    # Local input intervals centered on each peak for sequential training
    peak_segments: list[torch.Tensor] = []
    for center in x_centers:
        local_grid = torch.linspace(-1.0 / n_peak, 1.0 / n_peak, steps=n_num_per_peak, device=device)
        peak_segments.append(local_grid + float(center))
    # Concatenated 1D training coordinates in phase order
    x_sample = torch.stack(peak_segments).reshape(-1)

    def target_fn(x: torch.Tensor) -> torch.Tensor:
        """Evaluate the sum of the 5 narrow 1D Gaussian peaks."""
        # Accumulator tensor for peak sum
        y_val = torch.zeros_like(x)
        for c in x_centers:
            y_val = y_val + torch.exp(-((x - float(c)) ** 2) * 300.0)
        return y_val

    # Ground-truth values on the full grid and on phase sample points
    y_grid = target_fn(x_grid)
    y_sample = target_fn(x_sample)

    # Per-phase input and target slices used for sequential training and retention evals
    peak_inputs: list[torch.Tensor] = []
    peak_labels: list[torch.Tensor] = []
    for i in range(n_peak):
        start_idx = i * n_num_per_peak
        end_idx = (i + 1) * n_num_per_peak
        peak_inputs.append(x_sample[start_idx:end_idx][:, None])
        peak_labels.append(y_sample[start_idx:end_idx][:, None])

    # Spline-only KAN matching Example_8 continual learning settings (no residual SiLU)
    kan_model = KAN(
        width=[1, 1],
        grid=200,
        k=3,
        noise_scale=0.1,
        sp_trainable=False,
        sb_trainable=False,
        base_fun="zero",
        seed=0,
        device=device,
        auto_save=False,
    )
    # Wide MLP baseline with global SiLU activations
    mlp_model = MLP(width=[1, 100, 100, 1], seed=0, device=device)

    # Grid prediction trajectories stored after each training phase
    kan_preds: list[list[float]] = []
    mlp_preds: list[list[float]] = []
    # Quantitative retention records per phase
    metric_rows: list[dict] = []

    for phase in range(n_peak):
        # Dataset containing only the current phase's Gaussian peak
        ds_phase = {
            "train_input": peak_inputs[phase],
            "train_label": peak_labels[phase],
            "test_input": peak_inputs[phase],
            "test_label": peak_labels[phase],
        }
        kan_model.fit(ds_phase, opt="LBFGS", steps=100, update_grid=False, log=100)
        mlp_model.fit(ds_phase, opt="LBFGS", steps=100, log=100)

        with torch.no_grad():
            kan_preds.append(kan_model(x_grid[:, None]).cpu().numpy()[:, 0].tolist())
            mlp_preds.append(mlp_model(x_grid[:, None]).cpu().numpy()[:, 0].tolist())

        # Per-peak RMSE values for both models after finishing the current phase
        kan_peak_rmses: list[float] = []
        mlp_peak_rmses: list[float] = []
        for p in range(n_peak):
            kan_peak_rmses.append(eval_rmse(kan_model, peak_inputs[p], peak_labels[p]))
            mlp_peak_rmses.append(eval_rmse(mlp_model, peak_inputs[p], peak_labels[p]))

        # Cumulative inputs and targets over all phases seen so far (1..phase+1)
        seen_x = torch.cat(peak_inputs[: phase + 1], dim=0)
        seen_y = torch.cat(peak_labels[: phase + 1], dim=0)
        # Cumulative retention RMSE across all seen peaks
        kan_seen_rmse = eval_rmse(kan_model, seen_x, seen_y)
        mlp_seen_rmse = eval_rmse(mlp_model, seen_x, seen_y)

        # Summary dictionary for the current continual learning phase
        row: dict[str, float | int] = {
            "phase": phase + 1,
            "kan_seen_peaks_rmse": kan_seen_rmse,
            "mlp_seen_peaks_rmse": mlp_seen_rmse,
            "kan_current_peak_rmse": kan_peak_rmses[phase],
            "mlp_current_peak_rmse": mlp_peak_rmses[phase],
            "kan_prev_peaks_mean_rmse": float(np.mean(kan_peak_rmses[:phase])) if phase > 0 else 0.0,
            "mlp_prev_peaks_mean_rmse": float(np.mean(mlp_peak_rmses[:phase])) if phase > 0 else 0.0,
        }
        for p in range(n_peak):
            row[f"kan_peak{p+1}_rmse"] = kan_peak_rmses[p]
            row[f"mlp_peak{p+1}_rmse"] = mlp_peak_rmses[p]
        metric_rows.append(row)
        print(
            f"  Phase {phase+1} | KAN seen RMSE={kan_seen_rmse:.3e} (prev={row['kan_prev_peaks_mean_rmse']:.3e}) | "
            f"MLP seen RMSE={mlp_seen_rmse:.3e} (prev={row['mlp_prev_peaks_mean_rmse']:.3e})"
        )

    # Create 3x5 panel figure comparing ground truth, KAN predictions, and MLP predictions
    fig, axes = plt.subplots(3, 5, figsize=(15, 7), sharex=True, sharey=True)
    # NumPy copies of full domain coordinates and ground-truth curve
    x_np = x_grid.cpu().numpy()
    y_np = y_grid.cpu().numpy()

    for p in range(n_peak):
        # Row 0 axis: active training slice for Phase p+1
        ax_d = axes[0, p]
        ax_d.plot(x_np, y_np, color="black", alpha=0.15)
        ax_d.plot(peak_inputs[p].cpu().numpy()[:, 0], peak_labels[p].cpu().numpy()[:, 0], color="black", lw=1.8)
        ax_d.set_title(f"Phase {p+1}")
        if p == 0:
            ax_d.set_ylabel("Data")

        # Row 1 axis: KAN prediction after Phase p+1
        ax_k = axes[1, p]
        ax_k.plot(x_np, y_np, color="black", alpha=0.15)
        ax_k.plot(x_np, kan_preds[p], color="tab:blue", lw=1.6)
        if p == 0:
            ax_k.set_ylabel("KAN [1,1]")

        # Row 2 axis: MLP prediction after Phase p+1
        ax_m = axes[2, p]
        ax_m.plot(x_np, y_np, color="black", alpha=0.15)
        ax_m.plot(x_np, mlp_preds[p], color="tab:red", lw=1.6)
        if p == 0:
            ax_m.set_ylabel("MLP [1,100,100,1]")
        ax_m.set_xlim(-1.0, 1.0)
        ax_m.set_ylim(-0.5, 1.5)

    fig.suptitle("Reproduction of Fig. 3.4: Continual Learning (5 Sequential Gaussian Peaks)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_4_continual_learning.png", dpi=180)
    plt.close(fig)

    save_json({"phases": metric_rows}, RESULTS_DIR / "step2_fig3_4_continual_learning.json")
    save_csv(metric_rows, RESULTS_DIR / "step2_fig3_4_continual_learning.csv")
    print("Saved Fig. 3.4 continual learning results and figure.")


if __name__ == "__main__":
    main()
