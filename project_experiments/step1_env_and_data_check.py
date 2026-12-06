"""Step 1: Code, Dependency, and Data Acquisition Verification.

Verifies:
  1. Python & installed package versions against pykan requirements.
  2. Official pykan module imports (KAN/MultKAN, MLP, LBFGS, feynman, spline, utils).
  3. Synthetic data pipelines (create_dataset) for toy & special functions.
  4. Feynman physics equations dataset (get_feynman_dataset) preprocessing & shapes.
  5. Baseline forward/backward pass and parameter counting for KAN and MLP.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy.special
import sympy
import torch

# Repository root added to sys.path so the local kan package resolves directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import kan
from kan import KAN, create_dataset
from kan.MLP import MLP
from kan.feynman import get_feynman_dataset

from project_experiments.utils import (
    RESULTS_DIR,
    configure_torch,
    count_kan_params,
    count_mlp_params,
    ensure_output_dirs,
    eval_rmse,
    save_json,
    set_seed,
)


def eval_toy_target(x: torch.Tensor) -> torch.Tensor:
    """Compute the 2D paper toy function exp(sin(pi*x_0) + x_1^2)."""
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)


def eval_bessel_target(x: torch.Tensor) -> torch.Tensor:
    """Compute the 1D high-frequency Bessel target J_0(20*x)."""
    return torch.special.bessel_j0(20.0 * x[:, [0]])


def eval_scipy_jv_target(x: torch.Tensor) -> torch.Tensor:
    """Evaluate Bessel function J_nu(x) via SciPy and return a column tensor."""
    # Order parameter nu along input column 0
    nu_vals = x[:, 0].cpu().numpy()
    # Argument x along input column 1
    arg_vals = x[:, 1].cpu().numpy()
    # Evaluate J_nu(x) and reshape to (N, 1)
    jv_col = scipy.special.jv(nu_vals, arg_vals)[:, None]
    return torch.from_numpy(jv_col)


def main() -> None:
    """Run environment checks, dataset smoke checks, and 10-step baseline fits."""
    ensure_output_dirs()
    # Active PyTorch compute device (CPU or CUDA)
    device = configure_torch()
    set_seed(0)

    # Core scientific Python packages expected by pykan
    packages = [
        "torch",
        "numpy",
        "sympy",
        "matplotlib",
        "scipy",
        "scikit-learn",
        "pandas",
        "PyYAML",
        "tqdm",
    ]
    # Map each package name to its installed version string
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT FOUND"

    print("=== Step 1: Environment & Repository Verification ===")
    print(f"Python: {platform.python_version()} | Platform: {platform.platform()}")
    print(f"Device: {device} | CUDA available: {torch.cuda.is_available()}")
    print(f"kan imported from: {kan.__file__}")
    print("Package versions:", versions)

    # Generate 2D toy dataset to verify create_dataset
    toy_ds = create_dataset(eval_toy_target, n_var=2, train_num=1000, test_num=1000, device=device, seed=0)
    # Generate 1D Bessel dataset to verify special-function support
    bessel_ds = create_dataset(eval_bessel_target, n_var=1, train_num=1000, test_num=1000, device=device, seed=0)

    # Subset of Feynman equations tested for preprocessing and NaN-free bounds
    feynman_names = ["I.6.20", "I.12.11", "I.16.6", "I.26.2", "I.29.16", "I.37.4"]
    # Metadata summary per verified Feynman dataset
    feynman_summary: dict[str, dict] = {}
    for eq_name in feynman_names:
        # Unpack symbolic variables, SymPy expression, callable target, and domain ranges
        symbol, expr, f_fn, ranges = get_feynman_dataset(eq_name)
        # Input dimensionality for this physics equation
        n_var = len(symbol)
        # Normalized train/test splits matching Table 2 preprocessing
        ds = create_dataset(
            f_fn,
            n_var=n_var,
            ranges=ranges,
            train_num=1000,
            test_num=1000,
            normalize_input=True,
            normalize_label=True,
            device=device,
            seed=0,
        )
        assert not torch.isnan(ds["train_input"]).any(), f"NaN in {eq_name} input"
        assert not torch.isnan(ds["train_label"]).any(), f"NaN in {eq_name} label"
        feynman_summary[eq_name] = {
            "n_var": n_var,
            "expr": str(expr),
            "ranges": str(ranges),
            "train_shape": list(ds["train_input"].shape),
            "test_shape": list(ds["test_input"].shape),
        }
        print(f"Feynman {eq_name:8s} | vars={n_var} | expr={expr}")

    # Verify SciPy Bessel J_nu(x) dataset creation (Paper Table 1 task)
    nu_x_ds = create_dataset(
        eval_scipy_jv_target,
        n_var=2,
        ranges=[[0.5, 5.0], [0.5, 5.0]],
        train_num=500,
        test_num=500,
        device=device,
        seed=0,
    )

    # Start timer for 10-step KAN smoke test
    t0 = time.perf_counter()
    # Baseline [2,5,1] KAN with cubic grid G=3
    kan_model = KAN(width=[2, 5, 1], grid=3, k=3, seed=0, device=device, auto_save=False)
    # Parameter counts for the baseline KAN
    kan_params = count_kan_params(kan_model)
    kan_model.fit(toy_ds, opt="LBFGS", steps=10, log=10)
    # Post-fit test RMSE for the smoke-test KAN
    kan_rmse = eval_rmse(kan_model, toy_ds["test_input"], toy_ds["test_label"])
    # Wall-clock runtime of the KAN smoke test
    kan_time = time.perf_counter() - t0

    # Start timer for 10-step MLP smoke test
    t1 = time.perf_counter()
    # Baseline [2,10,10,1] SiLU MLP
    mlp_model = MLP(width=[2, 10, 10, 1], seed=0, device=device)
    # Trainable parameter count for the MLP
    mlp_params = count_mlp_params(mlp_model)
    mlp_model.fit(toy_ds, opt="LBFGS", steps=10, log=10)
    # Post-fit test RMSE for the smoke-test MLP
    mlp_rmse = eval_rmse(mlp_model, toy_ds["test_input"], toy_ds["test_label"])
    # Wall-clock runtime of the MLP smoke test
    mlp_time = time.perf_counter() - t1

    # Structured verification report written to disk
    report = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "kan_module_path": str(kan.__file__),
        "packages": versions,
        "datasets_verified": {
            "toy_2d_train_shape": list(toy_ds["train_input"].shape),
            "bessel_1d_train_shape": list(bessel_ds["train_input"].shape),
            "scipy_jv_2d_train_shape": list(nu_x_ds["train_input"].shape),
            "feynman_equations": feynman_summary,
        },
        "smoke_test": {
            "kan_2_5_1_g3": {
                **kan_params,
                "test_rmse_10_steps": round(kan_rmse, 6),
                "elapsed_sec": round(kan_time, 3),
            },
            "mlp_2_10_10_1": {
                "trainable_params": mlp_params,
                "test_rmse_10_steps": round(mlp_rmse, 6),
                "elapsed_sec": round(mlp_time, 3),
            },
        },
    }
    save_json(report, RESULTS_DIR / "step1_env_report.json")
    print("\nSmoke test passed:")
    print(f"  KAN [2,5,1] G=3: {kan_params} | 10-step RMSE={kan_rmse:.4e} | {kan_time:.2f}s")
    print(f"  MLP [2,10,10,1]: params={mlp_params} | 10-step RMSE={mlp_rmse:.4e} | {mlp_time:.2f}s")
    print(f"Saved report -> {RESULTS_DIR / 'step1_env_report.json'}")


if __name__ == "__main__":
    main()
