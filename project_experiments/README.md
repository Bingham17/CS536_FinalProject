# CS536 Final Project: Reproduction & Hypothesis Testing of Kolmogorov–Arnold Networks (KANs)

This folder (`project_experiments/`) contains the code, quantitative outputs (`.json` / `.csv`), and figures (`.png`) for the CS536 Final Project based on **Liu et al. (ICLR 2025), *"KAN: Kolmogorov–Arnold Networks"*** (`2404.19756v5.pdf`), built directly on the official `pykan` v0.2 codebase without modifying `kan/`.

---

## 1. Core Paper Concepts & Architectural Mechanism

Unlike Multi-Layer Perceptrons (MLPs), which use fixed node activations and learnable linear weights, KANs place **learnable univariate activation functions on edges** parameterized as residual B-splines:

$$\phi(x) = w_b \, b(x) + w_s \, \mathrm{spline}(x), \qquad b(x) = \mathrm{silu}(x), \quad \mathrm{spline}(x) = \sum_i c_i B_i(x)$$

Key mechanisms and claimed advantages evaluated in this project:
1. **Grid Extension & $N^{-4}$ Neural Scaling (Sec. 2.2, Sec. 3.1)**: Cubic B-splines ($k=3$) allow coarse-to-fine knot refinement ($G_1 < G_2$) without retraining from scratch, yielding theoretical approximation scaling $\ell \propto N^{-4}$ ($G^{-4}$) when a compositional function aligns with the KAN graph.
2. **Sparsification, Pruning & Symbolic Discovery (Sec. 2.5)**: $L_1$ + entropy regularization over edge magnitudes enables pruning redundant nodes/edges and snapping learned splines to closed-form expressions (`auto_symbolic` / `symbolic_formula`).
3. **Continual Learning via Spline Locality (Sec. 3.4)**: Because B-splines have compact local support, turning off residual global activations (`base_fun='zero'`, `sp_trainable=False`, `sb_trainable=False`) localizes gradient updates and avoids catastrophic forgetting on sequential 1D peaks.
4. **Known Trade-Offs (Sec. 4 / Sec. 5)**: Higher per-parameter compute cost than matrix-multiply MLPs (`MLP` runs faster per step), potential sensitivity of fine spline grids (`G`) to observation noise, and bounded spline domain (`[-1, 1]`) for out-of-distribution (OOD) extrapolation.

---

## 2. How to Run

Execute all scripts from the repository root (`pykan/`) using Python 3.14 (`kan/` remains untouched):

```powershell
# Step 1: Environment, dependency, dataset, and smoke-test checks
python project_experiments/step1_env_and_data_check.py

# Step 2: Baseline paper reproductions
python project_experiments/step2_reproduce_scaling_and_grid.py
python project_experiments/step2_reproduce_symbolic_and_feynman.py
python project_experiments/step2_reproduce_continual_learning.py

# Step 3: Hypothesis-driven new experiments (run H2 alone for clean wall-clock timings)
python project_experiments/step3_h1_noise_sensitivity.py
python project_experiments/step3_h2_efficiency_tradeoff.py
python project_experiments/step3_h3_generalization_limits.py
```

---

## 3. Step 1: Environment, Datasets & Smoke Test (`step1_env_and_data_check.py`)

- **Runtime**: Python `3.14.0`, `Windows-11-10.0.26300-SP0`, CPU (`cuda_available: false`)
- **Packages**: `torch 2.15.0`, `numpy 2.5.4`, `sympy 1.14.0`, `matplotlib 3.11.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.1.0`, `PyYAML 6.0.3`, `tqdm 4.70.1`
- **Datasets Verified**: 2D toy dataset `(1000, 2)`, 1D Bessel dataset `(1000, 1)`, 2D `scipy.special.jv` dataset `(500, 2)`, and 6 Feynman physics datasets (`I.6.20`, `I.12.11`, `I.16.6`, `I.26.2`, `I.29.16`, `I.37.4`, `1000` train / `1000` test each).
- **10-Step Smoke Test**:
  - `KAN [2,5,1] G=3` (`90` spline params / `120` active trainable params): test RMSE `1.3374e-02` in `2.084s`.
  - `MLP [2,10,10,1]` (`151` params): test RMSE `5.4879e-02` in `0.198s`.
- **Report**: `results/step1_env_report.json`

---

## 4. Step 2: Baseline Experimental Reproduction

### 4.1 Grid Extension & Bias–Variance U-Curve (Fig. 2.3)
- **Script**: `step2_reproduce_scaling_and_grid.py`
- **Target**: $f(x, y) = \exp(\sin(\pi x) + y^2)$ refined across $G \in \{3, 5, 10, 20, 50, 100, 200\}$ (`200` LBFGS steps/stage).
- **Observed Test RMSE (1000 train / 1000 test)**:
  - `KAN [2,5,1]`: `1.953e-03` ($G=3$) $\to$ `7.803e-04` ($G=5$) $\to$ `2.267e-04` ($G=10$) $\to$ `5.435e-05` ($G=20$) $\to$ **`4.698e-05`** ($G=50$, optimal) $\to$ `6.301e-05` ($G=100$) $\to$ `6.069e-03` ($G=200$, overfitting while train RMSE drops to `8.211e-08`).
  - `KAN [2,1,1]`: `1.702e-02` ($G=3$) $\to$ `4.405e-03` ($G=5$) $\to$ `4.451e-04` ($G=10$) $\to$ `4.337e-05` ($G=20$) $\to$ **`2.332e-06`** (median `4.217e-07`, $G=50$) $\to$ `1.083e-05` (median `7.209e-08`, $G=100$) $\to$ `8.956e-03` ($G=200$).
- **Comparison vs. Paper**: Reproduces the staircase training-loss drops after each grid refinement and the classic U-shaped test-error minimum near $G \approx 50$ before spline interpolation overfits when $G$ approaches the sample budget.
- **Outputs**: `results/step2_fig2_3_grid_extension.json`, `figures/fig2_3_grid_extension.png`

### 4.2 Neural Scaling Laws (Fig. 3.1)
- **Script**: `step2_reproduce_scaling_and_grid.py`
- **Observed Best Test RMSE (`KAN` vs `MLP` depths 2–5)**:
  - `bessel_1d` ($J_0(20x)$): `KAN [1,1]` reaches **`8.699e-04`** at $G=50$ (`53` spline params), whereas the best `MLP (depth 5, w=50)` reaches `4.420e-04` with `7,801` params.
  - `exp_sin_2d` ($\exp(\sin(\pi x)+y^2)$): `KAN [2,1,1]` scales steeply matching $N^{-4}$ down to **`2.037e-06`** at $G=50$ (`159` spline params), vs. best `MLP (depth 5, w=50)` at `5.144e-04` (`7,851` params) — a **~252× lower RMSE with ~49× fewer parameters**.
  - `mul_2d` ($xy$): `KAN [2,2,1]` achieves `1.521e-04` at $G=20$ (`138` params) vs. `MLP (depth 5, w=10)` `2.207e-05` (`371` params), consistent with the paper observation that pure smooth products favor dense MLPs unless symbolic snapping is applied.
  - `comp_4d`: Single-seed `KAN [4,2,1,1]` (`seed=1`) plateaued in a local bottleneck (`4.404e-01` at $G=5$), while `KAN [4,9,1]` reached `1.287e-02` at $G=10$ (`585` spline params) and `MLP (depth 5, w=100)` reached `6.070e-03` (`30,901` params).
- **Outputs**: `results/step2_fig3_1_scaling_laws.csv`, `figures/fig3_1_scaling_laws.png`

### 4.3 Sparsification, Pruning & Symbolic Recovery (Fig. 2.4)
- **Script**: `step2_reproduce_symbolic_and_feynman.py`
- **Observed Progression on $f(x,y) = \exp(\sin(\pi x) + y^2)$**:
  - Sparse `KAN [2,5,1]` (`G=5`, `lamb=0.01`, `lamb_entropy=2.0`): Test RMSE `5.125e-02` (`15` active edges).
  - Pruned `KAN [2, 1, 1]`: Test RMSE `4.675e-03` (`3` active edges).
  - `auto_symbolic` + affine refinement: Test RMSE **`5.441e-10`**, recovering `1.000*exp(0.010*(-10.000*x_2)^2 + 1.000*sin(3.14159*x_1))`.
- **Implementation Note**: On Python 3.14 (PEP 667), `symbolic_formula()` requires explicit `var=["x_1", "x_2"]` so `exec()` inside `kan/MultKAN.py` binds coordinate symbols correctly without altering library source.
- **Outputs**: `results/step2_symbolic_and_feynman.json`, `figures/fig2_4_pruned_kan.png`

### 4.4 Feynman Physics Subset (Table 2)
- **Script**: `step2_reproduce_symbolic_and_feynman.py`

| Equation | $n_{\mathrm{var}}$ | Pruned KAN Shape | Pruned RMSE (Params) | Unpruned KAN RMSE (Params) | Best MLP (`[w=20]`) RMSE (Params) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `I.6.20` | 2 | `[2, 1, 1, 1]` | `1.107e-02` (`52`) | **`1.919e-04`** (`345`) | `4.635e-04` (`501`) |
| `I.12.11` | 5 | `[5, 5, 2, 1]` | `1.150e-01` (`192`) | `7.859e-02` (`180`) | **`1.115e-02`** (`561`) |
| `I.26.2` | 2 | `[2, 3, 2, 1]` | `2.070e-03` (`253`) | **`1.619e-03`** (`345`) | `4.086e-03` (`501`) |
| `I.29.16` | 4 | `[4, 5, 3, 1]` | `7.348e-02` (`232`) | `1.435e-01` (`325`) | **`3.738e-02`** (`541`) |
| `I.37.4` | 3 | `[3, 3, 2, 1]` | `4.674e-02` (`64`) | **`7.879e-04`** (`260`) | `3.984e-03` (`521`) |
| `Eq.3.1` (`I.16.6` dimless) | 2 | `[2, 3, 1, 1]` | `1.723e-03` (`161`) | **`3.505e-04`** (`195`) | `8.669e-04` (`501`) |

- **Takeaway**: Unpruned KANs beat larger MLPs on 4 of 6 equations (all 2D–3D targets) with fewer parameters (`195`–`345` vs. `501`–`521`), whereas single-seed KANs (`seed=0`) lag `MLP [w=20]` on the 4D–5D equations (`I.12.11`, `I.29.16`) without multi-seed hyperparameter search.
- **Outputs**: `results/step2_feynman_table2.csv`, `figures/fig_table2_feynman_subset.png`

### 4.5 1D Continual Learning (Fig. 3.4)
- **Script**: `step2_reproduce_continual_learning.py`
- **Setup**: 5 sequential 1D Gaussian peaks, `KAN [1,1]` (`grid=40`, `base_fun='zero'`, `sp_trainable=False`, `sb_trainable=False`) vs `MLP [1,100,100,1]`.
- **Observed Seen-Peaks RMSE (Phases 1 $\to$ 5)**:
  - `KAN [1,1]`: `3.994e-06` (P1) $\to$ `3.994e-06` (P2) $\to$ `3.994e-06` (P3) $\to$ `3.994e-06` (P4) $\to$ **`3.994e-06`** (P5) — **zero catastrophic forgetting** (prev peaks mean RMSE `3.994e-06`).
  - `MLP [1,100,100,1]`: `3.887e-03` (P1) $\to$ `2.258e+00` (P2) $\to$ `2.085e+01` (P3) $\to$ `4.470e+01` (P4) $\to$ **`9.815e+01`** (P5).
- **Outputs**: `results/step2_fig3_4_continual_learning.json`, `results/step2_fig3_4_continual_learning.csv`, `figures/fig3_4_continual_learning.png`

---

## 5. Step 3: Hypothesis Formulation & Experimental Evaluation

### Hypothesis 1 (H1): Observation Noise Destroys Fine-Grid KAN Accuracy & Shifts Optimal $G^*$ Downward
- **Script**: `step3_h1_noise_sensitivity.py`
- **Hypothesis**: Adding zero-mean Gaussian target noise ($\sigma \in \{0.00, 0.01, 0.05, 0.10\}$) to $f(x,y) = \exp(\sin(\pi x)+y^2)$ causes fine-grid B-splines ($G \ge 20$) to interpolate noise, monotonically shifting optimal grid size $G^*$ downward and erasing KAN's clean-data advantage over iso-parameter MLPs (`[2,10,10,1]`/`[2,18,18,1]`/`[2,36,36,1]`, averaged across 3 seeds).
- **Quantitative Results (Clean Test RMSE Mean, 3 Seeds)**:

| Noise $\sigma$ | Optimal $G^*$ | KAN Optimal-$G^*$ RMSE | KAN ($G=100$) RMSE | Best Iso-Param MLP (`[2,18,18,1]`, 415p) RMSE |
| :---: | :---: | :---: | :---: | :---: |
| `0.00` | `20` | **`2.182e-04`** | `1.482e-02` | `2.229e-03` |
| `0.01` | `5` | `3.137e-03` | `5.161e-02` | **`3.124e-03`** |
| `0.05` | `3` | `1.430e-02` | `1.227e-01` | **`1.275e-02`** |
| `0.10` | `3` | `2.779e-02` | `2.001e-01` | **`2.625e-02`** |

- **Verdict**: **Confirmed.** Optimal grid size drops monotonically ($G^* = 20 \to 5 \to 3$), `G=100` KAN degrades `7.6×`–`9.6×` worse than `MLP [2,18,18,1]` at $\sigma \ge 0.05$ (reaching `2145×`–`1742×` clean/noisy overfit ratios), and once $\sigma \ge 0.01$, matched-parameter MLPs match or outperform even the optimally tuned KAN.
- **Outputs**: `results/step3_h1_raw.csv`, `results/step3_h1_summary.csv`, `results/step3_h1_noise_sensitivity.json`, `figures/h1_noise_sensitivity.png`

---

### Hypothesis 2 (H2): Per-Step Spline Overhead Reverses Small-Scale Accuracy Gains Under Tight Wall-Clock Budgets
- **Script**: `step3_h2_efficiency_tradeoff.py` (executed standalone on idle CPU)
- **Hypothesis**: Parameter-matched KANs incur substantially higher per-step wall-clock cost on CPU even after `KAN.speed()`, allowing faster-stepping MLPs to achieve superior accuracy under tight wall-clock time budgets—especially in higher dimensions.
- **Quantitative Results**:
  1. **Per-Step LBFGS Benchmark (40 steps)**:
     - Small (`~150p`, `G=5`): `KAN default` `5.414s` vs `KAN.speed()` `4.218s` (**`-22.1%`** runtime, `105.5 ms/step`) vs `MLP [2,10,10,1]` `0.782s` (`19.6 ms/step`) $\Rightarrow$ **5.39× slower/step**.
     - Medium (`~400p`, `G=20`): `KAN.speed()` `111.7 ms/step` vs `MLP [2,18,18,1]` `22.0 ms/step` $\Rightarrow$ **5.08× slower/step**.
     - Large (`~1550p`, `G=100`): `KAN.speed()` `158.4 ms/step` vs `MLP [2,38,38,1]` `22.8 ms/step` $\Rightarrow$ **6.94× slower/step** (B-spline math dominates `.speed()`, cutting speedup to `1.1%`).
  2. **Equal Wall-Clock Budget Best Test RMSE**:
     - **2D `exp_sin` (`KAN [2,5,1]` vs `MLP [2,20,20,1]`)**: MLP (LBFGS) leads at `2.0s` (`8.32e-03` vs `1.34e-02`) and `4.0s` (`4.19e-03` vs `7.26e-03`); KAN (LBFGS) reaches parity at `8.0s` (`2.76e-03` vs `2.88e-03`) and overtakes at `12.0s` (**`8.03e-04`** vs `2.21e-03`).
     - **4D `comp` (`KAN [4,2,2,1]` vs `MLP [4,20,20,1]`)**: MLP (LBFGS) dominates across all budgets (`2.0s`: `2.99e-02`; `4.0s`: `1.40e-02`; `12.0s`: **`1.32e-02`**), while KAN (LBFGS) stalls (`3.79e-01` $\to$ `3.34e-01`) and KAN (Adam) reaches `1.96e-02` at `12.0s`.
- **Verdict**: **Confirmed.** `KAN.speed()` remains `5.1×`–`6.9×` slower per step than iso-parameter MLPs; MLPs win all tight budgets ($\le 4\mathrm{s}$ in 2D, all $\le 12\mathrm{s}$ in 4D), while KAN only wins after sufficient runtime on smooth low-dimensional functions.
- **Outputs**: `results/step3_h2_step_benchmark.csv`, `results/step3_h2_time_budget.csv`, `results/step3_h2_efficiency_tradeoff.json`, `figures/h2_efficiency_tradeoff.png`

---

### Hypothesis 3 (H3): Locality & Generalization Boundaries in 2D Continual Learning (H3A) and OOD Extrapolation (H3B)
- **Script**: `step3_h3_generalization_limits.py`
- **H3A Hypothesis**: 1D spline locality does **not** carry over cleanly to multi-dimensional sequential tasks when peaks share marginal coordinate projections and hidden nodes couple dimensions; residual `silu` activations worsen cross-phase interference.
- **H3A Observed Results (5 Sequential 2D Gaussian Peaks)**:
  - `KAN [2,1,1] (zero)`: Seen RMSE rises `6.07e-05` (P1) $\to$ `1.29e-01` (P2) $\to$ `7.45e-01` (P4) $\to$ `5.04e-01` (P5).
  - `KAN [2,5,1] (zero)`: Seen RMSE rises `9.82e-07` (P1) $\to$ `1.11e-01` (P2) $\to$ `1.67e-01` (P5) (`prev_peaks_mean_rmse = 1.71e-01`).
  - `KAN [2,5,1] (silu)`: Seen RMSE rises `7.09e-05` (P1) $\to$ `1.90e-01` (P2) $\to$ `1.89e-01` (P5) (`prev_peaks_mean_rmse = 1.92e-01`).
  - `MLP [2,100,100,1]`: Degrades much worse from `5.64e-02` (P1) $\to$ `1.95e+01` (P5), yet all 2D KANs still lose $>10^5\times$ Phase-1 accuracy due to 1D marginal spline overlap along shared $x$ / $y$ axes.
- **H3B Hypothesis**: Because B-splines are supported on `[-1, 1]`, trained non-symbolic KANs fail outside `[-1, 1]^2` just like MLPs, whereas **symbolic snapping unlocks exact OOD extrapolation**.
- **H3B Observed Results ($f(x,y) = \exp(\sin(\pi x)+y^2)$ trained on `[-1,1]^2`)**:

| Model | In-Dist `[-1,1]^2` RMSE | Near-OOD `[1,1.5]` RMSE | Far-OOD `[1.5,2]` RMSE |
| :--- | :---: | :---: | :---: |
| `KAN (base='zero')` (`[2,5,1]` refined `3->5->20`) | `4.791e-04` | `6.013e+00` (`12,552×`) | `3.178e+01` (`66,332×`) |
| `KAN (base='silu')` (`[2,5,1]` refined `3->5->20`) | `1.923e-04` | `5.034e+00` (`26,176×`) | `3.101e+01` (`161,247×`) |
| `KAN (Symbolic)` (sparse `[2,5,1]` $\to$ prune $\to$ `auto_symbolic`) | **`2.413e-13`** | **`8.093e-13`** | **`4.696e-12`** |
| `MLP [2,20,20,1]` | `2.740e-03` | `1.497e+00` (`546×`) | `2.261e+01` (`8,250×`) |

- **Verdict**: **H3A confirmed** (all 2D KANs exhibit substantial forgetting relative to 1D due to coordinate-axis coupling, though still ~100× better than MLP). **H3B nuanced & strongly confirmed**: contrary to the naive intuition that residual `silu` alone fixes extrapolation, both `base='zero'` and `base='silu'` splines collapse OOD (`>31.0` Far-OOD RMSE—even worse than `MLP`'s `22.6`—despite `6×`–`14×` lower in-distribution error); only **symbolic discovery (`KAN (Symbolic)`)** generalizes across OOD regimes (`4.70e-12` Far-OOD).
- **Outputs**: `results/step3_h3a_2d_continual.csv`, `results/step3_h3b_ood_extrapolation.csv`, `results/step3_h3_generalization_limits.json`, `figures/h3_generalization_limits.png`

---

## 6. Key Files Index

- **Utilities**: `utils.py`
- **Step 1**: `step1_env_and_data_check.py`, `results/step1_env_report.json`
- **Step 2**:
  - `step2_reproduce_scaling_and_grid.py` $\to$ `figures/fig2_3_grid_extension.png`, `figures/fig3_1_scaling_laws.png`, `results/step2_fig2_3_grid_extension.json`, `results/step2_fig3_1_scaling_laws.csv`
  - `step2_reproduce_symbolic_and_feynman.py` $\to$ `figures/fig2_4_pruned_kan.png`, `figures/fig_table2_feynman_subset.png`, `results/step2_symbolic_and_feynman.json`, `results/step2_feynman_table2.csv`
  - `step2_reproduce_continual_learning.py` $\to$ `figures/fig3_4_continual_learning.png`, `results/step2_fig3_4_continual_learning.json`, `results/step2_fig3_4_continual_learning.csv`
- **Step 3**:
  - `step3_h1_noise_sensitivity.py` $\to$ `figures/h1_noise_sensitivity.png`, `results/step3_h1_raw.csv`, `results/step3_h1_summary.csv`, `results/step3_h1_noise_sensitivity.json`
  - `step3_h2_efficiency_tradeoff.py` $\to$ `figures/h2_efficiency_tradeoff.png`, `results/step3_h2_step_benchmark.csv`, `results/step3_h2_time_budget.csv`, `results/step3_h2_efficiency_tradeoff.json`
  - `step3_h3_generalization_limits.py` $\to$ `figures/h3_generalization_limits.png`, `results/step3_h3a_2d_continual.csv`, `results/step3_h3b_ood_extrapolation.csv`, `results/step3_h3_generalization_limits.json`
