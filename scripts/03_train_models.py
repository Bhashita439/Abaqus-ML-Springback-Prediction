"""
03_train_models.py
==================
Trains a Random Forest Regressor (with GridSearchCV tuning) and an
LSTM-based regression model on the preprocessed springback dataset,
evaluates both on the held-out 20 % test set using MAE / RMSE / R²,
and produces publication-quality plots.

Inputs
------
  data/processed/train_unscaled.csv
  data/processed/test_unscaled.csv
  data/processed/standard_scaler.joblib

Outputs  →  outputs/
------
  model_comparison_metrics.csv        – MAE, RMSE, R² for both models
  rf_model.joblib                     – fitted Random Forest
  lstm_model.keras                    – fitted LSTM model
  parity_plot.png                     – Predicted vs Abaqus springback
  feature_importance.png              – RF feature-importance bar chart
  residual_plots.png                  – error distributions / residuals
  training_log.txt                    – console log
"""

import pathlib, textwrap, warnings, os, sys
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # silence TF info logs

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                               # non-interactive backend
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# ── paths ──────────────────────────────────────────────────────────────
ROOT     = pathlib.Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR  = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_LINES: list[str] = []

def log(msg: str = ""):
    print(msg)
    LOG_LINES.append(msg)

# ═══════════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════════
INPUT_COLS  = ["BHF_kN", "R_mm", "t_mm"]
TARGET_COL  = "d_theta_wall_deg"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ═══════════════════════════════════════════════════════════════════════
#  1.  Load data
# ═══════════════════════════════════════════════════════════════════════
log("=" * 72)
log("  STEP 1 : LOAD DATA")
log("=" * 72)

df_train = pd.read_csv(PROC_DIR / "train_unscaled.csv")
df_test  = pd.read_csv(PROC_DIR / "test_unscaled.csv")

X_train_raw = df_train[INPUT_COLS].values
y_train     = df_train[TARGET_COL].values
X_test_raw  = df_test[INPUT_COLS].values
y_test      = df_test[TARGET_COL].values

log(f"  Train : {X_train_raw.shape[0]} samples")
log(f"  Test  : {X_test_raw.shape[0]} samples")

# Load the fitted StandardScaler for the LSTM branch
std_scaler = joblib.load(PROC_DIR / "standard_scaler.joblib")
X_train_sc = std_scaler.transform(X_train_raw)
X_test_sc  = std_scaler.transform(X_test_raw)

# ═══════════════════════════════════════════════════════════════════════
#  2.  Random Forest with hyperparameter tuning  (PDF Slide 13)
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 2 : RANDOM FOREST REGRESSOR  (with GridSearchCV)")
log("=" * 72)

rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth":    [None, 15, 25],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", 1.0],
}

log(f"\n  Parameter grid ({np.prod([len(v) for v in rf_param_grid.values()])} combos):")
for k, v in rf_param_grid.items():
    log(f"    {k}: {v}")

rf_base = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)
gs = GridSearchCV(
    rf_base,
    rf_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=0,
    return_train_score=True,
)
log("\n  Running 5-fold GridSearchCV …")
gs.fit(X_train_raw, y_train)

rf_best = gs.best_estimator_
log(f"\n  Best parameters:")
for k, v in gs.best_params_.items():
    log(f"    {k}: {v}")
log(f"  Best CV MAE: {-gs.best_score_:.4f} deg")

# Evaluate on test set
y_pred_rf = rf_best.predict(X_test_raw)
rf_mae  = mean_absolute_error(y_test, y_pred_rf)
rf_rmse = root_mean_squared_error(y_test, y_pred_rf)
rf_r2   = r2_score(y_test, y_pred_rf)

log(f"\n  ── RF Test-set metrics ──")
log(f"    MAE  = {rf_mae:.4f} deg")
log(f"    RMSE = {rf_rmse:.4f} deg")
log(f"    R²   = {rf_r2:.4f}")

# Feature importance
importances = rf_best.feature_importances_
feat_imp_df = pd.DataFrame({
    "feature": INPUT_COLS,
    "importance": importances,
}).sort_values("importance", ascending=False)
log(f"\n  Feature importances:")
for _, row in feat_imp_df.iterrows():
    bar = "█" * int(row["importance"] * 50)
    log(f"    {row['feature']:10s}  {row['importance']:.4f}  {bar}")

# Save RF model
joblib.dump(rf_best, OUT_DIR / "rf_model.joblib")
log(f"\n  ✓ Saved RF model → outputs/rf_model.joblib")

# ═══════════════════════════════════════════════════════════════════════
#  3.  LSTM-based regression model  (PDF Slide 14)
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 3 : LSTM-BASED REGRESSION MODEL")
log("=" * 72)

# ── 3a. Build sequences from ordered parameter sweeps ──────────────
#
# The PDF treats the problem as regression, but to give the RNN temporal
# structure we sort the data by (BHF, R, t) and create short sliding
# windows.  Each window of length SEQ_LEN consecutive parameter
# combinations becomes one sequence.  The target is the springback
# of the LAST element in the window.
#
# This lets the LSTM learn how springback changes as parameters are
# swept, capturing trends / gradients in the parameter space.

SEQ_LEN = 5

def make_sequences(X, y, seq_len):
    """Create overlapping sliding-window sequences."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len + 1):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len - 1])          # target = last in window
    return np.array(Xs), np.array(ys)

# Sort train by (BHF, R, t) to create meaningful parameter sweeps
sort_idx_train = np.lexsort((X_train_sc[:, 2], X_train_sc[:, 1], X_train_sc[:, 0]))
X_train_sorted = X_train_sc[sort_idx_train]
y_train_sorted = y_train[sort_idx_train]

sort_idx_test = np.lexsort((X_test_sc[:, 2], X_test_sc[:, 1], X_test_sc[:, 0]))
X_test_sorted = X_test_sc[sort_idx_test]
y_test_sorted = y_test[sort_idx_test]

X_train_seq, y_train_seq = make_sequences(X_train_sorted, y_train_sorted, SEQ_LEN)
X_test_seq,  y_test_seq  = make_sequences(X_test_sorted,  y_test_sorted,  SEQ_LEN)

log(f"\n  Sequence length : {SEQ_LEN}")
log(f"  Train sequences : {X_train_seq.shape[0]}  (shape {X_train_seq.shape})")
log(f"  Test  sequences : {X_test_seq.shape[0]}   (shape {X_test_seq.shape})")

# ── 3b. Build the LSTM model ──────────────────────────────────────
import tensorflow as tf
tf.random.set_seed(RANDOM_SEED)
from tensorflow import keras
from tensorflow.keras import layers, callbacks

n_features = X_train_seq.shape[2]

model = keras.Sequential([
    layers.Input(shape=(SEQ_LEN, n_features)),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(32, return_sequences=False),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
], name="LSTM_Springback")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"],
)

model.summary(print_fn=log)

# ── 3c. Train ──────────────────────────────────────────────────────
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6
)

EPOCHS     = 200
BATCH_SIZE = 64

log(f"\n  Training for up to {EPOCHS} epochs (batch={BATCH_SIZE}) …")
history = model.fit(
    X_train_seq, y_train_seq,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, reduce_lr],
    verbose=0,
)
best_epoch = np.argmin(history.history["val_loss"]) + 1
log(f"  Best epoch: {best_epoch}  (val_loss={min(history.history['val_loss']):.4f})")

# ── 3d. Evaluate on test sequences ────────────────────────────────
y_pred_lstm_seq = model.predict(X_test_seq, verbose=0).flatten()

lstm_mae  = mean_absolute_error(y_test_seq, y_pred_lstm_seq)
lstm_rmse = root_mean_squared_error(y_test_seq, y_pred_lstm_seq)
lstm_r2   = r2_score(y_test_seq, y_pred_lstm_seq)

log(f"\n  ── LSTM Test-set metrics ──")
log(f"    MAE  = {lstm_mae:.4f} deg")
log(f"    RMSE = {lstm_rmse:.4f} deg")
log(f"    R²   = {lstm_r2:.4f}")

# Also produce per-sample predictions on the FULL unsorted test set
# for the parity / residual plots.  For samples at the beginning of
# the test set that don't have a full window, we pad with the first
# row (zero-order hold).
def predict_full_set(model_lstm, X_sc, seq_len):
    """Return one prediction per row of X_sc (sorted internally)."""
    sort_idx = np.lexsort((X_sc[:, 2], X_sc[:, 1], X_sc[:, 0]))
    X_sorted = X_sc[sort_idx]
    windows = []
    for i in range(len(X_sorted)):
        start = max(0, i - seq_len + 1)
        window = X_sorted[start:i + 1]
        if len(window) < seq_len:
            pad = np.repeat(window[:1], seq_len - len(window), axis=0)
            window = np.vstack([pad, window])
        windows.append(window)
    windows = np.array(windows)
    preds_sorted = model_lstm.predict(windows, batch_size=256, verbose=0).flatten()
    unsort_idx = np.argsort(sort_idx)
    return preds_sorted[unsort_idx]

log("\n  Generating per-sample LSTM predictions for plots …")
y_pred_lstm_full = predict_full_set(model, X_test_sc, SEQ_LEN)

lstm_full_mae  = mean_absolute_error(y_test, y_pred_lstm_full)
lstm_full_rmse = root_mean_squared_error(y_test, y_pred_lstm_full)
lstm_full_r2   = r2_score(y_test, y_pred_lstm_full)
log(f"  LSTM full-test metrics (all {len(y_test)} samples):")
log(f"    MAE  = {lstm_full_mae:.4f}   RMSE = {lstm_full_rmse:.4f}   R² = {lstm_full_r2:.4f}")

# Save LSTM model
model.save(OUT_DIR / "lstm_model.keras")
log(f"\n  ✓ Saved LSTM model → outputs/lstm_model.keras")

# ═══════════════════════════════════════════════════════════════════════
#  4.  Comparison table  (PDF Slide 16)
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 4 : MODEL COMPARISON  (PDF Slide 16)")
log("=" * 72)

metrics_df = pd.DataFrame({
    "Model": ["Random Forest", "LSTM (sequences)", "LSTM (full test)"],
    "MAE_deg": [rf_mae, lstm_mae, lstm_full_mae],
    "RMSE_deg": [rf_rmse, lstm_rmse, lstm_full_rmse],
    "R2": [rf_r2, lstm_r2, lstm_full_r2],
})
metrics_df.to_csv(OUT_DIR / "model_comparison_metrics.csv", index=False)
log(f"\n{metrics_df.to_string(index=False)}")
log(f"\n  ✓ Saved → outputs/model_comparison_metrics.csv")

# ═══════════════════════════════════════════════════════════════════════
#  5.  Plots  (PDF Slide 16 style)
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 5 : GENERATE PLOTS")
log("=" * 72)

DPI = 200
COLORS = {"RF": "#2196F3", "LSTM": "#FF5722"}

# ── 5a. Parity plot ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, (name, y_pred, color) in zip(axes, [
    ("Random Forest", y_pred_rf, COLORS["RF"]),
    ("LSTM",          y_pred_lstm_full, COLORS["LSTM"]),
]):
    lo = min(y_test.min(), y_pred.min()) - 0.5
    hi = max(y_test.max(), y_pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal $y = x$")
    ax.scatter(y_test, y_pred, s=12, alpha=0.5, c=color, edgecolors="none")
    ax.set_xlabel("Abaqus Springback [deg]", fontsize=12)
    ax.set_ylabel("ML Predicted Springback [deg]", fontsize=12)
    ax.set_title(f"{name}   (R²={r2_score(y_test, y_pred):.4f})", fontsize=13)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

fig.suptitle("Parity Plot — Predicted vs. Abaqus Springback", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "parity_plot.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
log("  ✓ parity_plot.png")

# ── 5b. Feature importance bar chart ───────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
feat_labels = {
    "BHF_kN": "Blank Holder\nForce (BHF)",
    "R_mm":   "Tool Radius\n(R)",
    "t_mm":   "Sheet Thickness\n(t)",
}
bars = ax.bar(
    [feat_labels.get(f, f) for f in feat_imp_df["feature"]],
    feat_imp_df["importance"],
    color=["#1976D2", "#388E3C", "#F57C00"],
    edgecolor="white",
    width=0.55,
)
# Add value labels on bars
for bar, val in zip(bars, feat_imp_df["importance"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{val:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

ax.set_ylabel("Relative Importance", fontsize=12)
ax.set_title("Random Forest — Feature Importance", fontsize=14)
ax.set_ylim(0, max(importances) * 1.18)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "feature_importance.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
log("  ✓ feature_importance.png")

# ── 5c. Residual / error distribution plots ────────────────────────
residuals_rf   = y_test - y_pred_rf
residuals_lstm = y_test - y_pred_lstm_full

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Row 0: RF residuals
# (a) histogram
axes[0, 0].hist(residuals_rf, bins=40, color=COLORS["RF"], alpha=0.75,
                edgecolor="white")
axes[0, 0].axvline(0, color="k", ls="--", lw=1)
axes[0, 0].set_xlabel("Residual [deg]")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_title("RF — Residual Distribution")

# (b) residual vs BHF
axes[0, 1].scatter(X_test_raw[:, 0], residuals_rf, s=10, alpha=0.4,
                   c=COLORS["RF"], edgecolors="none")
axes[0, 1].axhline(0, color="k", ls="--", lw=1)
axes[0, 1].set_xlabel("BHF [kN]")
axes[0, 1].set_ylabel("Residual [deg]")
axes[0, 1].set_title("RF — Residual vs BHF")

# (c) residual vs t
sc = axes[0, 2].scatter(X_test_raw[:, 2], residuals_rf, s=10, alpha=0.4,
                        c=X_test_raw[:, 1], cmap="viridis", edgecolors="none")
axes[0, 2].axhline(0, color="k", ls="--", lw=1)
axes[0, 2].set_xlabel("Sheet Thickness t [mm]")
axes[0, 2].set_ylabel("Residual [deg]")
axes[0, 2].set_title("RF — Residual vs t  (colour = R)")
plt.colorbar(sc, ax=axes[0, 2], label="R [mm]")

# Row 1: LSTM residuals
axes[1, 0].hist(residuals_lstm, bins=40, color=COLORS["LSTM"], alpha=0.75,
                edgecolor="white")
axes[1, 0].axvline(0, color="k", ls="--", lw=1)
axes[1, 0].set_xlabel("Residual [deg]")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_title("LSTM — Residual Distribution")

axes[1, 1].scatter(X_test_raw[:, 0], residuals_lstm, s=10, alpha=0.4,
                   c=COLORS["LSTM"], edgecolors="none")
axes[1, 1].axhline(0, color="k", ls="--", lw=1)
axes[1, 1].set_xlabel("BHF [kN]")
axes[1, 1].set_ylabel("Residual [deg]")
axes[1, 1].set_title("LSTM — Residual vs BHF")

sc2 = axes[1, 2].scatter(X_test_raw[:, 2], residuals_lstm, s=10, alpha=0.4,
                         c=X_test_raw[:, 1], cmap="viridis", edgecolors="none")
axes[1, 2].axhline(0, color="k", ls="--", lw=1)
axes[1, 2].set_xlabel("Sheet Thickness t [mm]")
axes[1, 2].set_ylabel("Residual [deg]")
axes[1, 2].set_title("LSTM — Residual vs t  (colour = R)")
plt.colorbar(sc2, ax=axes[1, 2], label="R [mm]")

for ax in axes.flat:
    ax.grid(True, alpha=0.25)

fig.suptitle("Residual Analysis — Error Across Parameter Regions", fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "residual_plots.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
log("  ✓ residual_plots.png")

# ── 5d. Training history (bonus) ──────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(history.history["loss"],     label="Train Loss (MSE)")
ax.plot(history.history["val_loss"], label="Val Loss (MSE)")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title("LSTM Training History")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "lstm_training_history.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
log("  ✓ lstm_training_history.png")

# ═══════════════════════════════════════════════════════════════════════
#  6.  Save training log
# ═══════════════════════════════════════════════════════════════════════
log_path = OUT_DIR / "training_log.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write("\n".join(LOG_LINES))
log(f"\n  ✓ Saved training log → {log_path}")
log("\nDone.")

