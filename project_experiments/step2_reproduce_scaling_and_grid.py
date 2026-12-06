"""Step 2A: Baseline Reproduction of Paper Fig. 2.3 (Grid Extension) & Fig. 3.1 (Scaling Laws).

Reproduces:
  - Fig. 2.3: Staircase loss curves, U-shaped bias-variance curve, G^-3 / G^-4 scaling,
    and per-step training time vs grid size G for [2,5,1] and [2,1,1] KANs on
    f(x, y) = exp(sin(pi*x) + y^2).
  - Fig. 3.1: Test RMSE vs number of parameters for KANs vs MLPs (depths 2, 3, 4, 5)
    on four Section 3.1 toy functions, including depth-3 vs depth-2 KAN on 4D target.
"""

from __future__ import annotations

import sys
import time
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
    eval_median_rmse,
    eval_rmse,
    save_csv,
    save_json,
    set_seed,
)


def eval_bessel_1d(x: torch.Tensor) -> torch.Tensor:
    """Compute the 1D Bessel target J_0(20*x)."""
    return torch.special.bessel_j0(20.0 * x[:, [0]])


def eval_exp_sin_2d(x: torch.Tensor) -> torch.Tensor:
    """Compute the 2D target exp(sin(pi*x_0) + x_1^2)."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def eval_mul_2d(x: torch.Tensor) -> torch.Tensor:
    """Compute the 2D multiplicative target x_0 * x_1."""
    return x[:, [0]] * x[:, [1]]


def eval_comp_4d(x: torch.Tensor) -> torch.Tensor:
    """Compute the 4D compositional target exp(0.5 * (sin(pi*(x0^2+x1^2)) + sin(pi*(x2^2+x3^2))))."""
    # First radial quadratic pair in R^2
    inner_left = torch.sin(torch.pi * (x[:, [0]] ** 2 + x[:, [1]] ** 2))
    # Second radial quadratic pair in R^2
    inner_right = torch.sin(torch.pi * (x[:, [2]] ** 2 + x[:, [3]] ** 2))
    return torch.exp(0.5 * (inner_left + inner_right))


def extract_float_array(rows: list[dict], key: str) -> np.ndarray:
    """Extract a numeric column from a list of stage dictionaries as a NumPy float array."""
    # Collected values preserving stage order
    values: list[float] = []
    for row in rows:
        values.append(float(row[key]))
    return np.array(values, dtype=float)


def run_grid_extension_fig2_3(device: torch.device) -> dict:
    """Reproduce Fig. 2.3 on f(x, y) = exp(sin(pi*x) + y^2)."""
    print("\n=== Reproducing Fig. 2.3: Grid Extension & Staircase Loss Curves ===")
    # 2D train and test splits matching paper Fig. 2.3
    dataset = create_dataset(eval_exp_sin_2d, n_var=2, train_num=1000, test_num=1000, device=device, seed=0)

    # Sequence of spline grid intervals G used for progressive refinement
    grids = [3, 5, 10, 20, 50, 100, 200]
    # Number of LBFGS steps run at each grid stage
    steps_per_grid = 200
    # Output dictionary storing curves and per-stage summaries per architecture
    out: dict[str, dict] = {}
    # Two KAN widths compared in Fig. 2.3
    kan_variants = [("KAN [2,5,1]", [2, 5, 1]), ("KAN [2,1,1]", [2, 1, 1])]

    for label, width in kan_variants:
        set_seed(0)
        # Step-by-step training RMSE trajectory across all grid stages
        train_curve: list[float] = []
        # Step-by-step test RMSE trajectory across all grid stages
        test_curve: list[float] = []
        # Summary metrics recorded at the end of each grid refinement stage
        stage_rows: list[dict] = []
        # Model instance refined progressively from coarse to fine grids
        model = None

        for idx, g in enumerate(grids):
            if idx == 0:
                model = KAN(width=width, grid=g, k=3, seed=0, device=device, auto_save=False)
            else:
                model = model.refine(g)

            # Start timer for the current grid refinement stage
            t0 = time.perf_counter()
            # LBFGS fit history containing per-step train_loss and test_loss
            res = model.fit(dataset, opt="LBFGS", steps=steps_per_grid, log=steps_per_grid)
            # Wall-clock elapsed seconds for this stage
            elapsed = time.perf_counter() - t0

            for val in res["train_loss"]:
                train_curve.append(float(val))
            for val in res["test_loss"]:
                test_curve.append(float(val))

            # Final mean test RMSE at the end of stage g
            mean_test_rmse = eval_rmse(model, dataset["test_input"], dataset["test_label"])
            # Final median test RMSE at the end of stage g
            med_test_rmse = eval_median_rmse(model, dataset["test_input"], dataset["test_label"])
            # Active parameter summary for the current spline grid
            p_info = count_kan_params(model)
            # Metrics record for stage g
            row = {
                "model": label,
                "grid": g,
                "paper_spline_params": p_info["paper_spline_params"],
                "active_trainable_params": p_info["active_trainable_params"],
                "train_rmse": float(res["train_loss"][-1]),
                "test_rmse": mean_test_rmse,
                "test_median_rmse": med_test_rmse,
                "sec_per_step": elapsed / steps_per_grid,
                "total_sec": elapsed,
            }
            stage_rows.append(row)
            print(
                f"  {label} | G={g:3d} | params={p_info['paper_spline_params']:4d} | "
                f"train={row['train_rmse']:.3e} | test={mean_test_rmse:.3e} | "
                f"med={med_test_rmse:.3e} | {row['sec_per_step']*1000:.1f} ms/step"
            )

        out[label] = {
            "train_curve": train_curve,
            "test_curve": test_curve,
            "stages": stage_rows,
        }

    # Build 2x2 figure matching Paper Fig. 2.3 layout
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    # Pair top-row axes with their corresponding model labels
    top_panels = [(axes[0, 0], "KAN [2,5,1]"), (axes[0, 1], "KAN [2,1,1]")]
    for ax, label in top_panels:
        # Full training and test loss curves
        tr = out[label]["train_curve"]
        te = out[label]["test_curve"]
        ax.plot(tr, label="train", lw=1.4)
        ax.plot(te, label="test", lw=1.4)
        for i, g in enumerate(grids):
            # Step index where grid g began
            x_pos = i * steps_per_grid
            ax.axvline(x_pos, color="gray", ls=":", lw=0.8)
            ax.text(x_pos + 15, 2e-7, f"G={g}", rotation=90, fontsize=7, color="dimgray")
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 2.0)
        ax.set_title(label)
        ax.set_xlabel("step")
        ax.set_ylabel("RMSE")
        ax.legend()

    # Bottom-left subplot: test RMSE scaling vs grid size G
    ax_sc = axes[1, 0]
    # Curve styling metadata for both KAN architectures
    series_styles = [("KAN [2,5,1]", "o", "black"), ("KAN [2,1,1]", "s", "tab:blue")]
    for label, marker, color in series_styles:
        gs = extract_float_array(out[label]["stages"], "grid")
        te = extract_float_array(out[label]["stages"], "test_rmse")
        ax_sc.loglog(gs, te, marker=marker, color=color, label=f"{label} mean RMSE")
    # Also overlay median RMSE for KAN [2,1,1] as in paper Fig. 2.3
    gs_211 = extract_float_array(out["KAN [2,1,1]"]["stages"], "grid")
    med_211 = extract_float_array(out["KAN [2,1,1]"]["stages"], "test_median_rmse")
    ax_sc.loglog(gs_211, med_211, marker="^", ls="--", color="tab:cyan", label="KAN [2,1,1] median RMSE")
    # Grid interval endpoints for plotting G^-3 and G^-4 reference slopes
    g_ref = np.array([5.0, 100.0])
    ax_sc.loglog(g_ref, 0.4 * (g_ref ** -3), "r--", alpha=0.7, label=r"$G^{-3}$ ref")
    ax_sc.loglog(g_ref, 0.8 * (g_ref ** -4), "g--", alpha=0.7, label=r"$G^{-4}$ ref")
    ax_sc.set_xlabel("grid size G")
    ax_sc.set_ylabel("test RMSE")
    ax_sc.set_title("Test RMSE Scaling vs Grid Size G")
    ax_sc.legend(fontsize=8)

    # Bottom-right subplot: wall-clock seconds per LBFGS step vs grid size G
    ax_tm = axes[1, 1]
    for label, marker, color in series_styles:
        gs = extract_float_array(out[label]["stages"], "grid")
        sps = extract_float_array(out[label]["stages"], "sec_per_step")
        ax_tm.loglog(gs, sps, marker=marker, color=color, label=label)
    ax_tm.set_xlabel("grid size G")
    ax_tm.set_ylabel("training time (seconds/step)")
    ax_tm.set_title("Training Time vs Grid Size G")
    ax_tm.legend()

    fig.suptitle(r"Reproduction of Fig. 2.3: Fitting $f(x,y)=\exp(\sin(\pi x)+y^2)$", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_3_grid_extension.png", dpi=180)
    plt.close(fig)
    return out


def train_mlp_sweep(
    dataset: dict,
    n_var: int,
    depths: list[int],
    widths: list[int],
    steps: int,
    device: torch.device,
) -> list[dict]:
    """Train baseline MLPs across depths and widths using LBFGS."""
    # Result rows for every depth/width combination
    rows: list[dict] = []
    for depth in depths:
        for w in widths:
            # Construct layer width list [n_var, w, ..., w, 1] of total depth `depth`
            arch = [n_var] + [w] * (depth - 1) + [1]
            set_seed(0)
            # Baseline SiLU MLP
            mlp = MLP(width=arch, seed=0, device=device)
            # Total trainable parameters in this MLP
            n_params = count_mlp_params(mlp)
            # Start timer for MLP training
            t0 = time.perf_counter()
            mlp.fit(dataset, opt="LBFGS", steps=steps, log=steps)
            # Elapsed LBFGS wall-clock time
            elapsed = time.perf_counter() - t0
            # Final test and train RMSEs
            test_rmse = eval_rmse(mlp, dataset["test_input"], dataset["test_label"])
            train_rmse = eval_rmse(mlp, dataset["train_input"], dataset["train_label"])
            rows.append({
                "family": f"MLP (depth {depth})",
                "depth": depth,
                "width": w,
                "arch": str(arch),
                "params": n_params,
                "train_rmse": train_rmse,
                "test_rmse": test_rmse,
                "elapsed_sec": elapsed,
            })
    return rows


def run_scaling_laws_fig3_1(device: torch.device) -> list[dict]:
    """Reproduce Fig. 3.1 across 4 Section 3.1 toy functions."""
    print("\n=== Reproducing Fig. 3.1: KAN vs MLP Scaling Laws ===")
    # Benchmark configurations for the four Paper Fig. 3.1 scaling tasks
    tasks = [
        {
            "name": "bessel_1d",
            "title": r"$f(x) = J_0(20x)$",
            "n_var": 1,
            "f": eval_bessel_1d,
            "kan_configs": [("KAN [1,1] (depth 1)", [1, 1])],
            "grids": [3, 5, 10, 20, 50, 100, 200],
            "steps_per_grid": 120,
            "mlp_widths": [5, 10, 20, 50, 100],
        },
        {
            "name": "exp_sin_2d",
            "title": r"$f(x,y) = \exp(\sin(\pi x) + y^2)$",
            "n_var": 2,
            "f": eval_exp_sin_2d,
            "kan_configs": [("KAN [2,1,1] (depth 2)", [2, 1, 1])],
            "grids": [3, 5, 10, 20, 50, 100],
            "steps_per_grid": 150,
            "mlp_widths": [5, 10, 20, 50, 100],
        },
        {
            "name": "mul_2d",
            "title": r"$f(x,y) = xy$",
            "n_var": 2,
            "f": eval_mul_2d,
            "kan_configs": [("KAN [2,2,1] (depth 2)", [2, 2, 1])],
            "grids": [3, 5, 10, 20, 50, 100],
            "steps_per_grid": 150,
            "mlp_widths": [5, 10, 20, 50, 100],
        },
        {
            "name": "comp_4d",
            "title": r"$f(x_{1..4})=\exp(\frac{1}{2}(\sin(\pi(x_1^2+x_2^2))+\sin(\pi(x_3^2+x_4^2))))$",
            "n_var": 4,
            "f": eval_comp_4d,
            "kan_configs": [
                ("KAN [4,2,1,1] (depth 3)", [4, 2, 1, 1]),
                ("KAN [4,9,1] (depth 2)", [4, 9, 1]),
            ],
            "grids": [3, 5, 10, 20, 50],
            "steps_per_grid": 150,
            "mlp_widths": [5, 10, 20, 50, 100],
            "seed": 1,
        },
    ]

    # Combined scaling-law rows across all four tasks and model families
    all_rows: list[dict] = []
    # 2x2 subplot figure matching Paper Fig. 3.1
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    # Flattened axis list for iteration over the 4 tasks
    axes_flat = axes.flatten()

    for ax, task in zip(axes_flat, tasks):
        print(f"\n--- Task: {task['name']} ---")
        # Dataset with 1000 train and 1000 test points in [-1, 1]^d
        ds = create_dataset(
            task["f"], n_var=task["n_var"], train_num=1000, test_num=1000, device=device, seed=0
        )

        # Task-specific seed (seed=1 matches Example_3_deep_formula for 4D KAN)
        task_seed = task.get("seed", 0)
        for kan_label, width in task["kan_configs"]:
            set_seed(task_seed)
            # Progressively refined KAN instance
            model = None
            # Parameter counts and test RMSEs recorded along the grid schedule
            kan_params_list: list[int] = []
            kan_rmse_list: list[float] = []
            for idx, g in enumerate(task["grids"]):
                if idx == 0:
                    model = KAN(width=width, grid=g, k=3, seed=task_seed, device=device, auto_save=False)
                else:
                    model = model.refine(g)
                # Start timer for stage g
                t0 = time.perf_counter()
                model.fit(ds, opt="LBFGS", steps=task["steps_per_grid"], log=task["steps_per_grid"])
                elapsed = time.perf_counter() - t0
                # Parameter summary and train/test RMSE at grid stage g
                p_info = count_kan_params(model)
                te = eval_rmse(model, ds["test_input"], ds["test_label"])
                tr = eval_rmse(model, ds["train_input"], ds["train_label"])
                kan_params_list.append(p_info["paper_spline_params"])
                kan_rmse_list.append(te)
                all_rows.append({
                    "task": task["name"],
                    "family": kan_label,
                    "depth": len(width) - 1,
                    "width": str(width),
                    "grid": g,
                    "params": p_info["paper_spline_params"],
                    "active_trainable_params": p_info["active_trainable_params"],
                    "train_rmse": tr,
                    "test_rmse": te,
                    "elapsed_sec": elapsed,
                })
                print(
                    f"  {kan_label} | G={g:3d} | params={p_info['paper_spline_params']:4d} | test_rmse={te:.3e}"
                )
            ax.loglog(kan_params_list, kan_rmse_list, marker="o", lw=2.0, label=kan_label)

        # Cap MLP LBFGS steps to keep parity with cumulative KAN optimization
        total_mlp_steps = min(400, len(task["grids"]) * task["steps_per_grid"])
        # MLP depth/width sweep results on the same dataset
        mlp_rows = train_mlp_sweep(
            ds,
            n_var=task["n_var"],
            depths=[2, 3, 4, 5],
            widths=task["mlp_widths"],
            steps=total_mlp_steps,
            device=device,
        )
        for row in mlp_rows:
            row["task"] = task["name"]
            row["grid"] = 0
            row["active_trainable_params"] = row["params"]
            all_rows.append(row)

        for depth in [2, 3, 4, 5]:
            # Parameter counts and test RMSEs for MLPs of the current depth
            depth_params: list[int] = []
            depth_rmses: list[float] = []
            for row in mlp_rows:
                if row["depth"] == depth:
                    depth_params.append(row["params"])
                    depth_rmses.append(row["test_rmse"])
            ax.loglog(
                depth_params,
                depth_rmses,
                marker="s",
                ls="--",
                alpha=0.8,
                label=f"MLP (depth {depth})",
            )

        # Find min and max parameter counts for the current task to span theory reference lines
        p_min = float("inf")
        p_max = 0.0
        for row in all_rows:
            if row["task"] == task["name"]:
                p_val = float(row["params"])
                if p_val < p_min:
                    p_min = p_val
                if p_val > p_max:
                    p_max = p_val
        # Horizontal parameter span for theoretical N^-4 and N^-(4/d) slope lines
        p_ref = np.array([max(10.0, p_min), p_max], dtype=float)
        # Anchor theory lines near upper-left for visual slope comparison
        ax.loglog(p_ref, 5.0 * (p_ref / p_ref[0]) ** (-4.0), "r:", lw=1.4, label=r"Theory KAN $N^{-4}$")
        # Intrinsic-dimension scaling exponent (4 / d) from Sharma & Kaplan
        alpha_id = 4.0 / task["n_var"]
        ax.loglog(
            p_ref,
            0.5 * (p_ref / p_ref[0]) ** (-alpha_id),
            "k:",
            lw=1.4,
            label=rf"Theory ID $N^{{-{alpha_id:.2g}}}$",
        )

        ax.set_title(task["title"], fontsize=10)
        ax.set_xlabel("Number of parameters")
        ax.set_ylabel("Test RMSE")
        ax.legend(fontsize=7, loc="lower left")

    fig.suptitle("Reproduction of Fig. 3.1: Neural Scaling Laws (KAN vs MLP)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_1_scaling_laws.png", dpi=180)
    plt.close(fig)
    return all_rows


def main() -> None:
    """Run Fig. 2.3 and Fig. 3.1 baseline reproductions and save outputs."""
    ensure_output_dirs()
    # Active PyTorch compute device
    device = configure_torch()
    if "--only-fig3-1" not in sys.argv:
        # Full Fig. 2.3 grid extension benchmark results
        fig2_3_out = run_grid_extension_fig2_3(device)
        save_json(fig2_3_out, RESULTS_DIR / "step2_fig2_3_grid_extension.json")

    # Full Fig. 3.1 scaling-law rows across 4 functions
    fig3_1_rows = run_scaling_laws_fig3_1(device)
    save_csv(fig3_1_rows, RESULTS_DIR / "step2_fig3_1_scaling_laws.csv")
    print("\nSaved Fig. 2.3 and Fig. 3.1 reproduction results and plots.")


if __name__ == "__main__":
    main()
