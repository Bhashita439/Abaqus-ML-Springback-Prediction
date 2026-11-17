"""
02_augment_and_preprocess.py
============================
Checks augmentation needs against the PDF target (~270 cases),
explains why the existing 2-D dataset already exceeds that goal,
performs an 80/20 train-test split, and saves StandardScaler /
MinMaxScaler versions of the input features alongside unscaled splits.

Inputs
------
  data/cleaned_springback.csv          (from script 01)

Outputs  →  data/processed/
------
  train_unscaled.csv                   – 80 % training split (raw values)
  test_unscaled.csv                    – 20 % test split (raw values)
  train_standard.csv                   – training features StandardScaled
  test_standard.csv                    – test features StandardScaled
  train_minmax.csv                     – training features MinMax-scaled
  test_minmax.csv                      – test features MinMax-scaled
  standard_scaler.joblib               – fitted StandardScaler object
  minmax_scaler.joblib                 – fitted MinMaxScaler object
  preprocessing_summary.txt            – human-readable log
"""

import pathlib, textwrap, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib

# ── paths ──────────────────────────────────────────────────────────────
ROOT     = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_LINES: list[str] = []          # collect for the summary file

def log(msg: str = ""):
    """Print and record."""
    print(msg)
    SUMMARY_LINES.append(msg)

# ═══════════════════════════════════════════════════════════════════════
#  0.  Configuration
# ═══════════════════════════════════════════════════════════════════════
INPUT_COLS  = ["BHF_kN", "R_mm", "t_mm"]
TARGET_COL  = "d_theta_wall_deg"
RANDOM_SEED = 42
TEST_SIZE   = 0.20          # 80 / 20 split (PDF Slide 11)
DOE_BASE    = 27            # 3^3 full-factorial base (PDF Slide 12)
AUGMENT_TARGET = DOE_BASE * 10   # ≈ 270 (PDF Slide 12)

# ═══════════════════════════════════════════════════════════════════════
#  1.  Load cleaned dataset
# ═══════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA_DIR / "cleaned_springback.csv")
log("=" * 72)
log("  STEP 1: LOAD CLEANED DATASET")
log("=" * 72)
log(f"\n  Loaded data/cleaned_springback.csv")
log(f"  Shape: {df.shape[0]} rows  ×  {df.shape[1]} columns")
log(f"  Sets present: {sorted(df['set'].unique())}")

set_counts = df["set"].value_counts().sort_index()
for s, n in set_counts.items():
    log(f"    set {s}: {n:>5d} rows")

# Physical bounds of the input parameters
bounds = {}
for col in INPUT_COLS:
    lo, hi = df[col].min(), df[col].max()
    bounds[col] = (lo, hi)
    log(f"  {col}  range:  [{lo:.2f} , {hi:.2f}]")

# ═══════════════════════════════════════════════════════════════════════
#  2.  Augmentation assessment  (PDF Slides 11 & 12)
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 2: AUGMENTATION ASSESSMENT  (ref: PDF Slides 11 & 12)")
log("=" * 72)

# Identify the base factorial set
n_factorial = int(set_counts.get("F", 0))
n_latin     = int(set_counts.get("L", 0))
n_test      = int(set_counts.get("T", 0))
n_extended  = int(set_counts.get("X", 0))
n_total     = len(df)

log(textwrap.dedent(f"""
  The PDF's data-augmentation strategy (Slide 12) states:
      "27 base cases × 10  ≈  270 ML cases"
  where the 27 base cases come from a 3^3 full-factorial DOE on
  (BHF, R, t) with Low / Medium / High levels.

  Current dataset breakdown:
      Set F  (Full-factorial)   :   {n_factorial:>5d}  rows   (3 × 3 × 3 = 27 base combos)
      Set L  (Latin Hypercube)  :   {n_latin:>5d}  rows   (space-filling augmentation)
      Set T  (Test / validation):   {n_test:>5d}  rows   (held-out check runs)
      Set X  (Extended / extra) :  {n_extended:>5d}  rows   (further Abaqus runs)
      ─────────────────────────────────────
      Total                     :  {n_total:>5d}  rows

  Augmentation target   :  ≈ {AUGMENT_TARGET} usable cases
  Available usable cases:    {n_total} usable cases  ({n_total / AUGMENT_TARGET:.1f}× the target)
"""))

if n_total >= AUGMENT_TARGET:
    log(textwrap.dedent("""\
  ┌─────────────────────────────────────────────────────────────────────┐
  │  CONCLUSION: NO SYNTHETIC AUGMENTATION NEEDED                      │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                    │
  │  The cleaned 2-D dataset already contains 3 134 converged Abaqus   │
  │  simulations — roughly 11.6× the ~270 target from the PDF.        │
  │                                                                    │
  │  How the existing data fulfils the augmentation goal:              │
  │   • Set F (27 runs) provides the structured 3^3 factorial base.   │
  │   • Set L (99 runs) is a Latin Hypercube sample that fills gaps   │
  │     between factorial levels, exactly matching the PDF's idea of  │
  │     "additional parameter combinations [that] improve coverage    │
  │     between low, medium and high levels."                          │
  │   • Set X (2 988 runs) extends the coverage even further with     │
  │     randomly sampled (BHF, R, t) combinations, all within the    │
  │     original physical bounds.                                      │
  │   • Set T (20 runs) can be reserved for final hold-out testing.   │
  │                                                                    │
  │  Every row is a genuine, converged Abaqus simulation — not a      │
  │  synthetic interpolation — so data quality is higher than what     │
  │  synthetic augmentation would provide.                             │
  │                                                                    │
  │  Generating additional synthetic samples would be counter-         │
  │  productive: it would dilute real simulation data with             │
  │  approximated values and risk introducing modelling bias.          │
  └─────────────────────────────────────────────────────────────────────┘
"""))
else:
    # ── This branch would run if we ever had < 270 rows ──
    log("  Dataset is BELOW the ~270 target.  Generating augmented samples …\n")

    # Determine the shortfall
    n_needed = AUGMENT_TARGET - n_total
    log(f"  Need {n_needed} additional samples within physical bounds.")

    # Generate using Latin Hypercube–style uniform sampling + simple
    # interpolation of the target from nearest neighbours (k=3).
    from sklearn.neighbors import KNeighborsRegressor

    rng = np.random.default_rng(RANDOM_SEED)
    aug_inputs = np.column_stack([
        rng.uniform(bounds[c][0], bounds[c][1], size=n_needed)
        for c in INPUT_COLS
    ])

    # Fit a quick 3-NN interpolator on the existing data
    knn = KNeighborsRegressor(n_neighbors=min(3, n_total), weights="distance")
    knn.fit(df[INPUT_COLS].values, df[TARGET_COL].values)
    aug_target = knn.predict(aug_inputs)

    df_aug = pd.DataFrame(aug_inputs, columns=INPUT_COLS)
    df_aug[TARGET_COL] = aug_target
    df_aug["run_id"] = [f"AUG{i:04d}" for i in range(n_needed)]
    df_aug["set"]    = "A"       # mark as augmented

    # Carry over non-input, non-target columns as NaN so schema matches
    for col in df.columns:
        if col not in df_aug.columns:
            df_aug[col] = np.nan

    df_aug = df_aug[df.columns]      # reorder
    df = pd.concat([df, df_aug], ignore_index=True)
    log(f"  ✓  Appended {n_needed} augmented rows.  New total: {len(df)}")

# ── Verify all inputs are within physical bounds ──
log("\n  Bounds verification (all rows within physical min/max):")
all_ok = True
for col in INPUT_COLS:
    lo, hi = bounds[col]
    oob = ((df[col] < lo) | (df[col] > hi)).sum()
    status = "✓" if oob == 0 else "✗"
    log(f"    {col:12s}  [{lo:.2f}, {hi:.2f}]  out-of-bounds: {oob}  {status}")
    if oob: all_ok = False
if all_ok:
    log("  All samples are strictly within the physical parameter bounds.\n")

# ═══════════════════════════════════════════════════════════════════════
#  3.  80 / 20  Train-Test Split  (PDF Slide 11)
# ═══════════════════════════════════════════════════════════════════════
log("=" * 72)
log("  STEP 3: TRAIN / TEST SPLIT  (80 / 20)")
log("=" * 72)

# Stratify by 'set' so each subset (F, L, T, X) is proportionally
# represented in both train and test.  'set' is a small categorical
# variable, which works well for stratification.
df_train, df_test = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=df["set"],
)

log(f"\n  Total rows : {len(df)}")
log(f"  Train rows : {len(df_train)}  ({len(df_train)/len(df)*100:.1f} %)")
log(f"  Test  rows : {len(df_test)}   ({len(df_test)/len(df)*100:.1f} %)")
log(f"  Random seed: {RANDOM_SEED}")
log(f"  Stratified by 'set' column.\n")

log("  Set distribution in splits:")
log(f"  {'Set':>5s}  {'Train':>7s}  {'Test':>7s}  {'Total':>7s}")
for s in sorted(df["set"].unique()):
    n_tr = int((df_train["set"] == s).sum())
    n_te = int((df_test["set"] == s).sum())
    log(f"  {s:>5s}  {n_tr:>7d}  {n_te:>7d}  {n_tr+n_te:>7d}")

# ═══════════════════════════════════════════════════════════════════════
#  4.  Save unscaled splits
# ═══════════════════════════════════════════════════════════════════════
df_train.to_csv(PROC_DIR / "train_unscaled.csv", index=False)
df_test.to_csv(PROC_DIR / "test_unscaled.csv",   index=False)
log(f"\n  ✓  Saved unscaled splits → data/processed/train_unscaled.csv")
log(f"                            → data/processed/test_unscaled.csv")

# ═══════════════════════════════════════════════════════════════════════
#  5.  Scale input features  (PDF Slide 11: "Scale or normalize
#      numerical features for neural network training")
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 4: FEATURE SCALING")
log("=" * 72)

X_train = df_train[INPUT_COLS].values.copy()
X_test  = df_test[INPUT_COLS].values.copy()
y_train = df_train[TARGET_COL].values.copy()
y_test  = df_test[TARGET_COL].values.copy()

# ── 5a. StandardScaler  (zero mean, unit variance) ────────────────
std_scaler = StandardScaler()
X_train_std = std_scaler.fit_transform(X_train)
X_test_std  = std_scaler.transform(X_test)

log("\n  StandardScaler  (μ=0, σ=1)  — fitted on training set only")
log(f"    Feature means  (train): {std_scaler.mean_}")
log(f"    Feature stds   (train): {std_scaler.scale_}")

# ── 5b. MinMaxScaler  (map to [0, 1]) ────────────────────────────
mm_scaler = MinMaxScaler(feature_range=(0, 1))
X_train_mm = mm_scaler.fit_transform(X_train)
X_test_mm  = mm_scaler.transform(X_test)

log(f"\n  MinMaxScaler  (range [0, 1])  — fitted on training set only")
log(f"    Feature mins   (train): {mm_scaler.data_min_}")
log(f"    Feature maxes  (train): {mm_scaler.data_max_}")

# ── Helper: build a DataFrame with scaled inputs + original target ──
def _make_scaled_df(X_scaled, y, index, cols_in, col_target, df_orig):
    """Return a DataFrame with scaled inputs, raw target, plus metadata."""
    out = pd.DataFrame(X_scaled, columns=cols_in, index=index)
    out[col_target] = y
    # Keep run_id and set for traceability
    out.insert(0, "run_id", df_orig.loc[index, "run_id"].values)
    out.insert(1, "set",    df_orig.loc[index, "set"].values)
    return out

# StandardScaler CSVs
train_std_df = _make_scaled_df(
    X_train_std, y_train, df_train.index, INPUT_COLS, TARGET_COL, df)
test_std_df  = _make_scaled_df(
    X_test_std,  y_test,  df_test.index,  INPUT_COLS, TARGET_COL, df)
train_std_df.to_csv(PROC_DIR / "train_standard.csv", index=False)
test_std_df.to_csv(PROC_DIR / "test_standard.csv",   index=False)

# MinMaxScaler CSVs
train_mm_df = _make_scaled_df(
    X_train_mm, y_train, df_train.index, INPUT_COLS, TARGET_COL, df)
test_mm_df  = _make_scaled_df(
    X_test_mm,  y_test,  df_test.index,  INPUT_COLS, TARGET_COL, df)
train_mm_df.to_csv(PROC_DIR / "train_minmax.csv", index=False)
test_mm_df.to_csv(PROC_DIR / "test_minmax.csv",   index=False)

# Persist scaler objects
joblib.dump(std_scaler, PROC_DIR / "standard_scaler.joblib")
joblib.dump(mm_scaler,  PROC_DIR / "minmax_scaler.joblib")

log(f"\n  ✓  Saved StandardScaler splits:")
log(f"       data/processed/train_standard.csv  ({len(train_std_df)} rows)")
log(f"       data/processed/test_standard.csv   ({len(test_std_df)} rows)")
log(f"\n  ✓  Saved MinMaxScaler splits:")
log(f"       data/processed/train_minmax.csv    ({len(train_mm_df)} rows)")
log(f"       data/processed/test_minmax.csv     ({len(test_mm_df)} rows)")
log(f"\n  ✓  Saved fitted scaler objects:")
log(f"       data/processed/standard_scaler.joblib")
log(f"       data/processed/minmax_scaler.joblib")

# ═══════════════════════════════════════════════════════════════════════
#  6.  Quick verification
# ═══════════════════════════════════════════════════════════════════════
log("\n" + "=" * 72)
log("  STEP 5: VERIFICATION")
log("=" * 72)

log("\n  StandardScaled training features (first 3 rows):")
log(train_std_df[INPUT_COLS + [TARGET_COL]].head(3).to_string(index=False))

log("\n  MinMaxScaled training features (first 3 rows):")
log(train_mm_df[INPUT_COLS + [TARGET_COL]].head(3).to_string(index=False))

# Confirm round-trip: inverse-transform should recover originals
X_roundtrip_std = std_scaler.inverse_transform(X_train_std)
X_roundtrip_mm  = mm_scaler.inverse_transform(X_train_mm)
err_std = np.max(np.abs(X_roundtrip_std - X_train))
err_mm  = np.max(np.abs(X_roundtrip_mm  - X_train))
log(f"\n  Inverse-transform max error  (StandardScaler): {err_std:.2e}")
log(f"  Inverse-transform max error  (MinMaxScaler)  : {err_mm:.2e}")

# Target column stats in train / test
log(f"\n  Target '{TARGET_COL}' summary:")
log(f"    Train  — mean: {y_train.mean():.4f}  std: {y_train.std():.4f}  "
    f"min: {y_train.min():.4f}  max: {y_train.max():.4f}")
log(f"    Test   — mean: {y_test.mean():.4f}  std: {y_test.std():.4f}  "
    f"min: {y_test.min():.4f}  max: {y_test.max():.4f}")

# ═══════════════════════════════════════════════════════════════════════
#  7.  Write summary file
# ═══════════════════════════════════════════════════════════════════════
summary_path = PROC_DIR / "preprocessing_summary.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("\n".join(SUMMARY_LINES))
log(f"\n  ✓  Summary log → {summary_path}")

log("\nDone.")

