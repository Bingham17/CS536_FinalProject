"""Step 3 - Hypothesis 3: Generalization Boundaries (2D Continual Learning & OOD Extrapolation).

Hypothesis 3:
  (A) Multi-Dimensional Continual Learning: While 1D spline-only KANs avoid catastrophic
      forgetting via local B-splines, extending sequential peak learning to 2D with
      multi-input KANs ([2,5,1]) induces catastrophic forgetting when residual 'silu'
      activations are enabled or when shared hidden nodes couple distant spatial coordinates.
  (B) Out-of-Distribution (OOD) Extrapolation: Because B-splines are bounded on the
      training domain [-1, 1], spline-only KANs (base_fun='zero') degrade sharply outside
      [-1, 1], whereas residual 'silu' KANs and symbolic-snapped KANs extrapolate more
      accurately (with symbolic snapping achieving near-exact OOD generalization).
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
    ensure_output_dirs,
    eval_rmse,
    safe_refine,
    save_csv,
    save_json,
    set_seed,
)


def build_continual_model(name: str, device: torch.device):
    """Instantiate one of the four 2D continual learning models by name."""
    if name == "KAN [2,1,1] (zero)":
        return KAN(
            width=[2, 1, 1],
            grid=40,
            k=3,
            noise_scale=0.05,
            sp_trainable=False,
            sb_trainable=False,
            base_fun="zero",
            seed=0,
            device=device,
            auto_save=False,
        ).speed()
    if name == "KAN [2,5,1] (zero)":
        return KAN(
            width=[2, 5, 1],
            grid=40,
            k=3,
            noise_scale=0.05,
            sp_trainable=False,
            sb_trainable=False,
            base_fun="zero",
            seed=0,
            device=device,
            auto_save=False,
        ).speed()
    if name == "KAN [2,5,1] (silu)":
        return KAN(
            width=[2, 5, 1],
            grid=40,
            k=3,
            noise_scale=0.05,
            base_fun="silu",
            seed=0,
            device=device,
            auto_save=False,
        ).speed()
    if name == "MLP [2,100,100,1]":
        return MLP(width=[2, 100, 100, 1], seed=0, device=device)
    raise ValueError(f"Unknown continual learning model spec: {name}")


def eval_2d_exp_sin(x: torch.Tensor) -> torch.Tensor:
    """Compute the 2D target exp(sin(pi*x_0) + x_1^2) for OOD extrapolation tests."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def run_2d_continual_learning(device: torch.device) -> list[dict]:
    """Experiment 3A: 5 sequential 2D Gaussian peaks in [-1, 1]^2."""
    print("\n=== Step 3 - H3A: 2D Sequential Gaussian Peaks (Continual Learning) ===")
    # Five 2D peak centers arranged on corners and origin (intentionally sharing x/y coordinates)
    centers_2d = [(-0.6, -0.6), (0.6, -0.6), (0.0, 0.0), (-0.6, 0.6), (0.6, 0.6)]
    # Number of sequential training phases
    n_peaks = len(centers_2d)

    def f_2d_peaks(pts: torch.Tensor) -> torch.Tensor:
        """Evaluate the sum of the 5 narrow 2D Gaussian peaks at points `pts`."""
        # Accumulator tensor for peak outputs
        out = torch.zeros((pts.shape[0], 1), device=pts.device, dtype=pts.dtype)
        for cx, cy in centers_2d:
            # Squared Euclidean distance to peak center (cx, cy)
            dist_sq = (pts[:, [0]] - cx) ** 2 + (pts[:, [1]] - cy) ** 2
            out = out + torch.exp(-(dist_sq * 30.0))
        return out

    # Local 12x12 grid patch around each 2D center (non-overlapping 0.5x0.5 boxes)
    peak_inputs: list[torch.Tensor] = []
    peak_labels: list[torch.Tensor] = []
    for cx, cy in centers_2d:
        # 1D coordinate ticks around the current peak center
        gx = torch.linspace(cx - 0.25, cx + 0.25, steps=12, device=device)
        gy = torch.linspace(cy - 0.25, cy + 0.25, steps=12, device=device)
        # 2D Cartesian patch flattened to (144, 2)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        peak_inputs.append(pts)
        peak_labels.append(f_2d_peaks(pts))

    # Model names evaluated sequentially on the 5 2D peaks
    model_names = [
        "KAN [2,1,1] (zero)",
        "KAN [2,5,1] (zero)",
        "KAN [2,5,1] (silu)",
        "MLP [2,100,100,1]",
    ]

    # Per-phase retention rows across all four models
    rows: list[dict] = []
    for name in model_names:
        set_seed(0)
        # Fresh model instance for this continual learning sequence
        model = build_continual_model(name, device)
        # Final phase summary row saved for console printing
        final_row: dict = {}
        for phase in range(n_peaks):
            # Dataset restricted strictly to the current phase's 2D box
            ds_phase = {
                "train_input": peak_inputs[phase],
                "train_label": peak_labels[phase],
                "test_input": peak_inputs[phase],
                "test_label": peak_labels[phase],
            }
            if name.startswith("KAN"):
                model.fit(ds_phase, opt="LBFGS", steps=80, update_grid=False, log=80)
            else:
                model.fit(ds_phase, opt="LBFGS", steps=80, log=80)

            # Evaluate RMSE on every peak 1..5 after completing the current phase
            peak_rmses: list[float] = []
            for p in range(n_peaks):
                peak_rmses.append(eval_rmse(model, peak_inputs[p], peak_labels[p]))

            # Cumulative evaluation set over all seen phases
            seen_x = torch.cat(peak_inputs[: phase + 1], dim=0)
            seen_y = torch.cat(peak_labels[: phase + 1], dim=0)
            # Cumulative RMSE on all seen peaks and mean RMSE on earlier peaks
            seen_rmse = eval_rmse(model, seen_x, seen_y)
            prev_mean = float(np.mean(peak_rmses[:phase])) if phase > 0 else 0.0
            # Metrics record for this model and phase
            row = {
                "model": name,
                "phase": phase + 1,
                "seen_peaks_rmse": seen_rmse,
                "current_peak_rmse": peak_rmses[phase],
                "prev_peaks_mean_rmse": prev_mean,
                "peak1_rmse": peak_rmses[0],
                "peak2_rmse": peak_rmses[1],
                "peak3_rmse": peak_rmses[2],
                "peak4_rmse": peak_rmses[3],
                "peak5_rmse": peak_rmses[4],
            }
            rows.append(row)
            if phase == n_peaks - 1:
                final_row = row
        print(
            f"  {name:20s} | Final Seen RMSE={final_row['seen_peaks_rmse']:.3e} | "
            f"Prev Peaks Mean RMSE={final_row['prev_peaks_mean_rmse']:.3e} | Current Peak5={final_row['current_peak_rmse']:.3e}"
        )
    return rows


def sample_annulus(n: int, r_inner: float, r_outer: float, seed: int, device: torch.device) -> torch.Tensor:
    """Sample 2D points uniformly in [-r_outer, r_outer]^2 \\ [-r_inner, r_inner]^2."""
    # Dedicated NumPy RNG for reproducible OOD sampling
    rng = np.random.default_rng(seed)
    # Accepted sample batches inside the square annulus
    pts: list[np.ndarray] = []
    # Running total of accepted points so far
    total_points = 0
    while total_points < n:
        # Candidate points drawn from the outer box [-r_outer, r_outer]^2
        cand = rng.uniform(-r_outer, r_outer, size=(n * 2, 2))
        # Boolean mask excluding points inside [-r_inner, r_inner]^2
        mask = np.max(np.abs(cand), axis=1) > r_inner
        accepted = cand[mask]
        pts.append(accepted)
        total_points += len(accepted)
    # Truncated (n, 2) array converted to the active torch dtype and device
    arr = np.concatenate(pts, axis=0)[:n]
    return torch.tensor(arr, dtype=torch.get_default_dtype(), device=device)


def run_ood_extrapolation(device: torch.device) -> list[dict]:
    """Experiment 3B: Train on [-1,1]^2 and test In-Dist vs Near-OOD vs Far-OOD."""
    print("\n=== Step 3 - H3B: Out-of-Distribution (OOD) Extrapolation ===")
    # In-distribution training and test splits on [-1, 1]^2
    ds = create_dataset(eval_2d_exp_sin, n_var=2, ranges=[-1.0, 1.0], train_num=1000, test_num=1000, device=device, seed=0)

    # Evaluation splits spanning In-Dist [-1,1]^2, Near-OOD [1,1.5], and Far-OOD [1.5,2]
    x_in = ds["test_input"]
    y_in = ds["test_label"]
    x_near = sample_annulus(1000, 1.0, 1.5, seed=10, device=device)
    y_near = eval_2d_exp_sin(x_near)
    x_far = sample_annulus(1000, 1.5, 2.0, seed=20, device=device)
    y_far = eval_2d_exp_sin(x_far)

    # OOD evaluation summary rows across all four model variants
    rows: list[dict] = []

    # 1. Spline-only KAN (base_fun='zero', progressive grid refinement 3 -> 5 -> 20)
    set_seed(0)
    k_zero = KAN(width=[2, 5, 1], grid=3, k=3, base_fun="zero", seed=0, device=device, auto_save=False).speed()
    for g in [3, 5, 20]:
        if g > 3:
            k_zero = safe_refine(k_zero, g, ds["train_input"]).speed()
        k_zero.fit(ds, opt="LBFGS", steps=60, log=60)

    # 2. Residual KAN (base_fun='silu', progressive grid refinement 3 -> 5 -> 20)
    set_seed(0)
    k_silu = KAN(width=[2, 5, 1], grid=3, k=3, base_fun="silu", seed=0, device=device, auto_save=False).speed()
    for g in [3, 5, 20]:
        if g > 3:
            k_silu = safe_refine(k_silu, g, ds["train_input"]).speed()
        k_silu.fit(ds, opt="LBFGS", steps=60, log=60)

    # 3. Symbolic-snapped KAN (sparse [2,5,1] -> prune -> auto_symbolic, Fig. 2.4 workflow)
    set_seed(42)
    k_sym = KAN(width=[2, 5, 1], grid=5, k=3, seed=42, device=device, auto_save=False)
    k_sym.fit(ds, opt="LBFGS", steps=50, lamb=0.01, lamb_entropy=2.0, log=50)
    k_sym = k_sym.prune(node_th=1e-2, edge_th=3e-2)
    k_sym.fit(ds, opt="LBFGS", steps=50, log=50)
    k_sym.auto_symbolic(lib=["x", "x^2", "sin", "cos", "exp", "log"], verbose=0)
    k_sym.fit(ds, opt="LBFGS", steps=50, log=50)

    # 4. MLP [2, 20, 20, 1] baseline
    set_seed(0)
    mlp = MLP(width=[2, 20, 20, 1], seed=0, device=device)
    mlp.fit(ds, opt="LBFGS", steps=200, log=200)

    # Named models evaluated identically on In-Dist, Near-OOD, and Far-OOD domains
    models = [
        ("KAN (base='zero')", k_zero),
        ("KAN (base='silu')", k_silu),
        ("KAN (Symbolic)", k_sym),
        ("MLP [2,20,20,1]", mlp),
    ]

    for name, m in models:
        # RMSE across the three spatial regimes
        r_in = eval_rmse(m, x_in, y_in)
        r_near = eval_rmse(m, x_near, y_near)
        r_far = eval_rmse(m, x_far, y_far)
        rows.append({
            "model": name,
            "in_dist_rmse": r_in,
            "near_ood_rmse": r_near,
            "far_ood_rmse": r_far,
            "near_degradation": r_near / max(r_in, 1e-12),
            "far_degradation": r_far / max(r_in, 1e-12),
        })
        print(
            f"  {name:20s} | In-Dist={r_in:.3e} | Near-OOD [1,1.5]={r_near:.3e} | Far-OOD [1.5,2]={r_far:.3e}"
        )

    return rows


def main() -> None:
    """Execute H3A (2D continual learning) and H3B (OOD extrapolation) and plot H3 figure."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()

    # Run Experiment 3A and Experiment 3B
    cl_rows = run_2d_continual_learning(device)
    ood_rows = run_ood_extrapolation(device)

    # Plot 2-panel H3 figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: 2D continual learning retention across phases 1..5
    ax0 = axes[0]
    # Curve marker assignments for each model
    cl_styles = [
        ("KAN [2,1,1] (zero)", "o"),
        ("KAN [2,5,1] (zero)", "s"),
        ("KAN [2,5,1] (silu)", "^"),
        ("MLP [2,100,100,1]", "d"),
    ]
    for model_name, marker in cl_styles:
        # Phase indices and cumulative seen-peaks RMSEs for this model
        phases: list[int] = []
        seen_rmses: list[float] = []
        for row in cl_rows:
            if row["model"] == model_name:
                phases.append(row["phase"])
                seen_rmses.append(row["seen_peaks_rmse"])
        ax0.plot(phases, seen_rmses, marker=marker, lw=1.8, label=model_name)

    ax0.set_yscale("log")
    ax0.set_xticks([1, 2, 3, 4, 5])
    ax0.set_xlabel("Sequential Learning Phase")
    ax0.set_ylabel("Cumulative Seen-Peaks RMSE (log)")
    ax0.set_title("H3A: 2D Continual Learning (5 Gaussian Peaks)")
    ax0.legend(fontsize=8)

    # Right panel: OOD extrapolation error across the four models
    ax1 = axes[1]
    # Collect bar heights and x-axis labels explicitly
    in_dist_vals: list[float] = []
    near_ood_vals: list[float] = []
    far_ood_vals: list[float] = []
    ood_labels: list[str] = []
    for row in ood_rows:
        in_dist_vals.append(row["in_dist_rmse"])
        near_ood_vals.append(row["near_ood_rmse"])
        far_ood_vals.append(row["far_ood_rmse"])
        ood_labels.append(row["model"])

    # Grouped bar positions and width
    x_idx = np.arange(len(ood_rows))
    bw = 0.25
    ax1.bar(x_idx - bw, in_dist_vals, width=bw, label=r"In-Dist $[-1,1]^2$")
    ax1.bar(x_idx, near_ood_vals, width=bw, label=r"Near-OOD $[1,1.5]$")
    ax1.bar(x_idx + bw, far_ood_vals, width=bw, label=r"Far-OOD $[1.5,2]$")
    ax1.set_yscale("log")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(ood_labels, rotation=15, ha="right")
    ax1.set_ylabel("RMSE (log scale)")
    ax1.set_title("H3B: OOD Extrapolation Error")
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "h3_generalization_limits.png", dpi=180)
    plt.close(fig)

    save_csv(cl_rows, RESULTS_DIR / "step3_h3a_2d_continual.csv")
    save_csv(ood_rows, RESULTS_DIR / "step3_h3b_ood_extrapolation.csv")
    save_json({"continual_2d": cl_rows, "ood_extrapolation": ood_rows}, RESULTS_DIR / "step3_h3_generalization_limits.json")
    print("\nSaved H3 generalization results and figure.")


if __name__ == "__main__":
    main()
