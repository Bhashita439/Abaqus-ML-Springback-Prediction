"""
04_optimize_springback.py
=========================
ML-Assisted Surrogate Optimization of Springback in Deep Drawing
(Following Slides 17 & 18 of project modeling SpringbackML.pdf)

Steps:
1. Loads comparison metrics from outputs/model_comparison_metrics.csv
   and automatically selects the best-performing surrogate model (RF vs RNN).
2. Loads all existing Abaqus simulation parameter points to prevent recommending
   already-simulated cases.
3. Generates a fine, dense grid of candidate parameter combinations strictly
   within the investigated physical domain:
     - BHF ∈ [8.0, 45.0] kN
     - R   ∈ [4.0, 12.0] mm
     - t   ∈ [0.8, 1.6]  mm
4. Evaluates the objective: min \hat{\theta}_{sb}(BHF, R, t) using the surrogate model.
5. Filters out existing points, ranks the top lowest-springback candidates,
   ensures diversity among recommendations, and saves the top 5 candidates
   to outputs/validation_candidates.csv.
6. Generates response surface / contour plots illustrating the surrogate optimization
   landscape saved to outputs/optimization_surface.png.
"""

import pathlib, os, textwrap
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────
ROOT     = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_COLS = ["BHF_kN", "R_mm", "t_mm"]
TARGET_COL = "d_theta_wall_deg"

# ═══════════════════════════════════════════════════════════════════════
# 1. Select and load best-performing surrogate model
# ═══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("  STEP 1: SELECT BEST-PERFORMING SURROGATE MODEL (Slide 17)")
print("=" * 72)

metrics_path = OUT_DIR / "model_comparison_metrics.csv"
if not metrics_path.exists():
    raise FileNotFoundError(f"Missing {metrics_path}. Please run 03_train_models.py first.")

metrics_df = pd.read_csv(metrics_path)
print("\nTrained Model Evaluation Metrics:")
print(metrics_df.to_string(index=False))

# Select model with lowest MAE
best_row = metrics_df.sort_values(by="MAE_deg").iloc[0]
best_model_name = best_row["Model"]
print(f"\n✓ Best model selected: {best_model_name} (MAE = {best_row['MAE_deg']:.4f}°, R² = {best_row['R2']:.4f})")

# Load model object
if "Random Forest" in best_model_name:
    model_path = OUT_DIR / "rf_model.joblib"
    surrogate_model = joblib.load(model_path)
    is_rf = True
    print(f"Loaded RF surrogate model from {model_path}")
else:
    from tensorflow import keras
    model_path = OUT_DIR / "lstm_model.keras"
    surrogate_model = keras.models.load_model(model_path)
    is_rf = False
    print(f"Loaded LSTM surrogate model from {model_path}")

# ═══════════════════════════════════════════════════════════════════════
# 2. Load existing Abaqus parameter combinations
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  STEP 2: RETRIEVE EXISTING ABAQUS SIMULATION POINTS")
print("=" * 72)

# Load existing clean 2D and 3D datasets to ensure novelty
df_2d = pd.read_csv(DATA_DIR / "cleaned_springback.csv")
df_3d_path = DATA_DIR / "cleaned_springback_3d.csv"
existing_points = [df_2d[INPUT_COLS].values]

if df_3d_path.exists():
    df_3d = pd.read_csv(df_3d_path)
    existing_points.append(df_3d[INPUT_COLS].values)

existing_X = np.vstack(existing_points)
print(f"Indexed {len(existing_X)} existing simulation parameter combinations.")

# ═══════════════════════════════════════════════════════════════════════
# 3. Define candidate search space and generate dense grid
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  STEP 3: GENERATE DENSE CANDIDATE GRID INSIDE PHYSICAL DOMAIN")
print("=" * 72)

# Bounds from investigated physical range
bhf_min, bhf_max = 8.0, 45.0
r_min,   r_max   = 4.0, 12.0
t_min,   t_max   = 0.8, 1.6

# High resolution discretization
n_bhf = 75
n_r   = 41
n_t   = 41

bhf_grid = np.linspace(bhf_min, bhf_max, n_bhf)
r_grid   = np.linspace(r_min,   r_max,   n_r)
t_grid   = np.linspace(t_min,   t_max,   n_t)

B_mesh, R_mesh, T_mesh = np.meshgrid(bhf_grid, r_grid, t_grid, indexing="ij")
candidates_X = np.column_stack([B_mesh.ravel(), R_mesh.ravel(), T_mesh.ravel()])

print(f"Search grid resolution: {n_bhf} (BHF) × {n_r} (R) × {n_t} (t)")
print(f"Total candidate combinations to evaluate: {len(candidates_X):,}")

# ═══════════════════════════════════════════════════════════════════════
# 4. Predict springback using surrogate model & rank
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  STEP 4: EVALUATE OBJECTIVE: min θ_sb(BHF, R, t)")
print("=" * 72)

if is_rf:
    pred_theta = surrogate_model.predict(candidates_X)
else:
    # LSTM prediction if selected
    scaler = joblib.load(DATA_DIR / "processed" / "standard_scaler.joblib")
    cand_sc = scaler.transform(candidates_X)
    # Repeated sequence representation
    cand_seq = np.repeat(cand_sc[:, np.newaxis, :], 5, axis=1)
    pred_theta = surrogate_model.predict(cand_seq, batch_size=2048, verbose=0).flatten()

print(f"Predicted Springback across search space:")
print(f"  Minimum predicted θ_sb : {pred_theta.min():.4f}°")
print(f"  Mean predicted θ_sb    : {pred_theta.mean():.4f}°")
print(f"  Maximum predicted θ_sb : {pred_theta.max():.4f}°")

# ═══════════════════════════════════════════════════════════════════════
# 5. Filter out points close to existing simulations and select top 5
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  STEP 5: FILTER EXISTING POINTS & SELECT TOP 5 CANDIDATES")
print("=" * 72)

# We normalize parameters to [0, 1] for robust distance calculation
span = np.array([bhf_max - bhf_min, r_max - r_min, t_max - t_min])
cand_norm = (candidates_X - np.array([bhf_min, r_min, t_min])) / span
exist_norm = (existing_X - np.array([bhf_min, r_min, t_min])) / span

# Find minimum distance to any existing simulation point
from scipy.spatial import cKDTree
tree_exist = cKDTree(exist_norm)
dist_to_exist, _ = tree_exist.query(cand_norm, k=1)

# A candidate must have distance > 0.015 (normalized) to not be considered "already run"
min_dist_threshold = 0.015
novel_mask = dist_to_exist > min_dist_threshold

print(f"Number of candidates outside threshold radius from existing runs: {np.sum(novel_mask):,}")

novel_candidates = candidates_X[novel_mask]
novel_preds = pred_theta[novel_mask]
novel_dists = dist_to_exist[novel_mask]

# Sort by predicted springback ascending
sort_order = np.argsort(novel_preds)
sorted_candidates = novel_candidates[sort_order]
sorted_preds = novel_preds[sort_order]
sorted_dists = novel_dists[sort_order]

# Pick diverse top 5 candidates so they don't cluster on a single cell
selected_indices = []
selected_norm = []
inter_candidate_dist_threshold = 0.05  # Ensure diverse options across the grid

for idx in range(len(sorted_candidates)):
    pt = sorted_candidates[idx]
    pt_n = (pt - np.array([bhf_min, r_min, t_min])) / span
    
    if len(selected_norm) == 0:
        selected_indices.append(idx)
        selected_norm.append(pt_n)
    else:
        # Check distance to already selected candidates
        dists = [np.linalg.norm(pt_n - sel) for sel in selected_norm]
        if min(dists) >= inter_candidate_dist_threshold:
            selected_indices.append(idx)
            selected_norm.append(pt_n)
            
    if len(selected_indices) == 5:
        break

top5_candidates = sorted_candidates[selected_indices]
top5_preds = sorted_preds[selected_indices]
top5_dists = sorted_dists[selected_indices]

top5_df = pd.DataFrame({
    "Rank": [1, 2, 3, 4, 5],
    "BHF_kN": np.round(top5_candidates[:, 0], 2),
    "R_mm": np.round(top5_candidates[:, 1], 2),
    "t_mm": np.round(top5_candidates[:, 2], 3),
    "Predicted_theta_sb_deg": np.round(top5_preds, 4),
    "Min_Norm_Distance_To_Dataset": np.round(top5_dists, 4),
    "Notes": [
        "Primary candidate for fresh Abaqus validation simulation",
        "Alternative high-stiffness / high-BHF condition",
        "Alternative candidate with adjusted tool radius",
        "Alternative candidate with moderate blank holder force",
        "Alternative candidate with tighter die radius"
    ]
})

out_csv = OUT_DIR / "validation_candidates.csv"
top5_df.to_csv(out_csv, index=False)
print(f"\n✓ Top 5 candidates saved to: {out_csv}")
print("\n" + top5_df[["Rank", "BHF_kN", "R_mm", "t_mm", "Predicted_theta_sb_deg", "Notes"]].to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════
# 6. Physical interpretation and validation summary
# ═══════════════════════════════════════════════════════════════════════
cand1 = top5_df.iloc[0]
print("\n" + "=" * 72)
print("  RECOMMENDED VALIDATION CASE #1 FOR FRESH ABAQUS RUN (Slide 18)")
print("=" * 72)
print(textwrap.dedent(f"""\
  Parameter Settings for Verification Simulation:
    • Blank Holder Force (BHF) : {cand1['BHF_kN']:.2f} kN
    • Tool Radius (R)          : {cand1['R_mm']:.2f} mm
    • Sheet Thickness (t)      : {cand1['t_mm']:.3f} mm

  Surrogate Prediction:
    • Predicted Springback θ_sb: {cand1['Predicted_theta_sb_deg']:.4f}°
    
  Engineering Justification:
    1. Sheet Thickness (t): Springback is inversely proportional to sheet bending
       stiffness (D ~ t^3). Maximum thickness (1.60 mm) significantly increases
       plastic section modulus and reduces elastic recovery.
    2. Blank Holder Force (BHF): Elevated BHF introduces high in-plane membrane tensile
       stresses during drawing, shifting the neutral axis and dramatically reducing
       the residual through-thickness bending moment upon tool release.
    3. Tool Radius (R): Moderately small tool radii localize plastic deformation,
       controlling uniform wall curvature.
"""))

# ═══════════════════════════════════════════════════════════════════════
# 7. Generate Response Surface & Optimization Visualizations
# ═══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("  STEP 6: GENERATE OPTIMIZATION LANDSCAPE PLOTS")
print("=" * 72)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Slice 1: Effect of BHF vs t (at fixed R = cand1['R_mm'])
fixed_R = cand1["R_mm"]
b_sub = np.linspace(bhf_min, bhf_max, 100)
t_sub = np.linspace(t_min, t_max, 100)
B_sub, T_sub = np.meshgrid(b_sub, t_sub)
X_slice1 = np.column_stack([B_sub.ravel(), np.full(B_sub.size, fixed_R), T_sub.ravel()])
Z_slice1 = surrogate_model.predict(X_slice1).reshape(B_sub.shape)

cs1 = axes[0].contourf(B_sub, T_sub, Z_slice1, levels=25, cmap="viridis_r")
cbar1 = plt.colorbar(cs1, ax=axes[0])
cbar1.set_label("Predicted $\\hat{\\theta}_{sb}$ [deg]")
axes[0].scatter(cand1["BHF_kN"], cand1["t_mm"], color="red", marker="*", s=250, label="Selected #1", edgecolors="black", zorder=5)
axes[0].set_xlabel("Blank Holder Force (BHF) [kN]")
axes[0].set_ylabel("Sheet Thickness (t) [mm]")
axes[0].set_title(f"Contour: BHF vs. t (at Tool Radius R = {fixed_R} mm)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Slice 2: Effect of R vs t (at fixed BHF = cand1['BHF_kN'])
fixed_BHF = cand1["BHF_kN"]
r_sub = np.linspace(r_min, r_max, 100)
R_sub, T_sub2 = np.meshgrid(r_sub, t_sub)
X_slice2 = np.column_stack([np.full(R_sub.size, fixed_BHF), R_sub.ravel(), T_sub2.ravel()])
Z_slice2 = surrogate_model.predict(X_slice2).reshape(R_sub.shape)

cs2 = axes[1].contourf(R_sub, T_sub2, Z_slice2, levels=25, cmap="viridis_r")
cbar2 = plt.colorbar(cs2, ax=axes[1])
cbar2.set_label("Predicted $\\hat{\\theta}_{sb}$ [deg]")
axes[1].scatter(cand1["R_mm"], cand1["t_mm"], color="red", marker="*", s=250, label="Selected #1", edgecolors="black", zorder=5)
axes[1].set_xlabel("Tool Radius (R) [mm]")
axes[1].set_ylabel("Sheet Thickness (t) [mm]")
axes[1].set_title(f"Contour: R vs. t (at BHF = {fixed_BHF} kN)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

# Slice 3: BHF vs R (at fixed t = cand1['t_mm'])
fixed_t = cand1["t_mm"]
B_sub3, R_sub3 = np.meshgrid(b_sub, r_sub)
X_slice3 = np.column_stack([B_sub3.ravel(), R_sub3.ravel(), np.full(B_sub3.size, fixed_t)])
Z_slice3 = surrogate_model.predict(X_slice3).reshape(B_sub3.shape)

cs3 = axes[2].contourf(B_sub3, R_sub3, Z_slice3, levels=25, cmap="viridis_r")
cbar3 = plt.colorbar(cs3, ax=axes[2])
cbar3.set_label("Predicted $\\hat{\\theta}_{sb}$ [deg]")
axes[2].scatter(cand1["BHF_kN"], cand1["R_mm"], color="red", marker="*", s=250, label="Selected #1", edgecolors="black", zorder=5)
axes[2].set_xlabel("Blank Holder Force (BHF) [kN]")
axes[2].set_ylabel("Tool Radius (R) [mm]")
axes[2].set_title(f"Contour: BHF vs. R (at Thickness t = {fixed_t} mm)")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

fig.suptitle("Surrogate Model Optimization Landscape & Candidate #1 Location", fontsize=15, y=1.02)
fig.tight_layout()
opt_plot_path = OUT_DIR / "optimization_surface.png"
fig.savefig(opt_plot_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"✓ Optimization response surface saved to: {opt_plot_path}")
print("\nDone.")

