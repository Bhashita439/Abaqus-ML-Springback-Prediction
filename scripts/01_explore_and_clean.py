"""
01_explore_and_clean.py
=======================
Explores every CSV inside dataset/, identifies inputs / target, removes
failed runs, and writes a clean training-ready file.

Outputs
-------
  data/cleaned_springback.csv   – cleaned primary training dataset
  console                       – column names, shapes, dtypes, stats,
                                  and an explanation of how the three
                                  springback files relate to each other.
"""

import pathlib, textwrap
import pandas as pd
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
OUT_DIR  = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILES = [
    "springback_2d.csv",
    "springback_3d.csv",
    "springback_3d_with_2d.csv",
    "mesh_convergence_2d.csv",
    "failed_runs.csv",
]

# ═══════════════════════════════════════════════════════════════════════
#  1.  Load & print metadata for every CSV
# ═══════════════════════════════════════════════════════════════════════
frames = {}
for name in CSV_FILES:
    path = DATA_DIR / name
    if not path.exists():
        print(f"\n⚠  {name} not found – skipping.\n")
        continue
    df = pd.read_csv(path)
    frames[name] = df

    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  FILE:  {name}")
    print(f"  SHAPE: {df.shape[0]} rows  ×  {df.shape[1]} columns")
    print(sep)

    print("\n── Column names & dtypes ──")
    for col in df.columns:
        print(f"   {col:35s}  {str(df[col].dtype):>10s}   "
              f"(nulls: {df[col].isna().sum()})")

    # Numeric summary (transpose for readability)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        print("\n── Summary statistics (numeric columns) ──")
        print(df[num_cols].describe().T.to_string())
    print()

# ═══════════════════════════════════════════════════════════════════════
#  2.  Identify input parameters and target output
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  INPUT PARAMETERS  &  TARGET OUTPUT")
print("=" * 72)

input_params = ["BHF_kN", "R_mm", "t_mm"]
target_2d    = "d_theta_wall_deg"          # wall-angle springback (2-D)
target_3d    = "d_theta_wall_deg"          # same column name in 3-D file

extra_features_2d = [
    c for c in frames["springback_2d.csv"].columns
    if c not in input_params + ["run_id", "set", target_2d]
]
extra_features_3d = [
    c for c in frames["springback_3d.csv"].columns
    if c not in input_params + ["run_id", "set", target_3d]
]

print(textwrap.dedent(f"""\
    Primary input parameters (from PDF & CSVs):
      • BHF_kN   – Blank Holder Force  [kN]
      • R_mm     – Tool (die/punch) Radius  [mm]
      • t_mm     – Sheet Thickness  [mm]

    Target output:
      • d_theta_wall_deg  –  Springback angle θ_sb  [deg]
        (change in wall angle between drawn state and after unloading)

    Additional features in springback_2d.csv ({len(extra_features_2d)} cols):
      {extra_features_2d}

    Additional features in springback_3d.csv ({len(extra_features_3d)} cols):
      {extra_features_3d}
"""))

# ═══════════════════════════════════════════════════════════════════════
#  3.  Understand & explain how the three springback files relate
# ═══════════════════════════════════════════════════════════════════════
df_2d  = frames["springback_2d.csv"]
df_3d  = frames["springback_3d.csv"]
df_m   = frames["springback_3d_with_2d.csv"]

# Check run_id overlap
ids_2d = set(df_2d["run_id"])
ids_3d = set(df_3d["run_id"])
ids_m  = set(df_m["run_id"])

print("=" * 72)
print("  HOW THE THREE SPRINGBACK FILES RELATE")
print("=" * 72)

print(f"""
  springback_2d.csv
      • {df_2d.shape[0]} rows  –  2-D axisymmetric FEA results.
      • Each row is one (BHF, R, t) combination solved with a 2-D shell /
        axisymmetric model in Abaqus/Standard.
      • Contains {df_2d.shape[1]} columns: process inputs, springback angle,
        plus secondary outputs (flange angle change, max displacement,
        punch force, PEEQ, cup depth, stabilisation metrics, etc.).
      • Sets: {sorted(df_2d['set'].unique())}
      • d_theta_wall_deg range: {df_2d['d_theta_wall_deg'].min():.3f}  –  {df_2d['d_theta_wall_deg'].max():.3f} deg
      • This is the LARGE dataset ({df_2d.shape[0]} runs).

  springback_3d.csv
      • {df_3d.shape[0]} rows  –  3-D solid FEA results.
      • Same (BHF, R, t) combinations, but solved with the full 3-D model.
      • d_theta_wall_deg range: {df_3d['d_theta_wall_deg'].min():.3f}  –  {df_3d['d_theta_wall_deg'].max():.3f} deg
      • Contains extra columns not in the 2-D file:
          thinning_max_pct, diag_d_theta_wall_deg, diag_d_theta_flange_deg,
          diag_max_sb_disp_mm  (diagonal-direction springback metrics).
      • Punch force unit is kN (vs N/mm in the 2-D file).
      • Much smaller dataset ({df_3d.shape[0]} runs); each 3-D run is far
        more expensive computationally.

  springback_3d_with_2d.csv
      • {df_m.shape[0]} rows  –  Merged file.
      • run_ids match the 3-D file exactly: {ids_m == ids_3d}
      • Extra columns vs springback_3d.csv:
          d_theta_wall_2d_deg, d_theta_flange_2d_deg, max_sb_disp_2d_mm
        These are the corresponding 2-D springback values appended as
        features for each 3-D run, allowing direct 2-D vs 3-D comparison
        or using 2-D predictions as an input feature for the 3-D model.

  Overlap check:
      • 3-D run_ids that also appear in 2-D file: {len(ids_3d & ids_2d)} / {len(ids_3d)}
      • Merged file has exactly the same run_ids as 3-D file: {ids_m == ids_3d}
""")

# ── Which file to use as primary training set? ──
print(textwrap.dedent("""\
  ┌─────────────────────────────────────────────────────────────────────┐
  │  RECOMMENDATION – PRIMARY TRAINING SET                             │
  ├─────────────────────────────────────────────────────────────────────┤
  │  Use  springback_2d.csv  as the primary training dataset.          │
  │                                                                    │
  │  Reasons:                                                          │
  │   1. It has 3 134 successful runs – about 23× more data than the  │
  │      137 runs in the 3-D file.  ML models (especially RNNs) need  │
  │      volume.                                                       │
  │   2. The 2-D model still captures the dominant wall-angle          │
  │      springback physics (θ_sb ≈ 5–17 deg), which is the project's │
  │      target response.                                              │
  │   3. The 3-D file can serve as a secondary validation /            │
  │      cross-check set, or for training a lightweight 2-D→3-D       │
  │      correction model using springback_3d_with_2d.csv.             │
  └─────────────────────────────────────────────────────────────────────┘
"""))

# ═══════════════════════════════════════════════════════════════════════
#  4.  Filter out failed / unconverged runs
# ═══════════════════════════════════════════════════════════════════════
df_fail = frames["failed_runs.csv"]
print("=" * 72)
print("  FILTERING FAILED / UNCONVERGED RUNS")
print("=" * 72)

# Separate 2-D and 3-D failures
fail_2d_ids = set(df_fail.loc[df_fail["dim"] == 2, "run_id"])
fail_3d_ids = set(df_fail.loc[df_fail["dim"] == 3, "run_id"])

print(f"\n  Failed 2-D run_ids ({len(fail_2d_ids)}): {sorted(fail_2d_ids)}")
print(f"  Failed 3-D run_ids ({len(fail_3d_ids)}): {sorted(fail_3d_ids)}")

# Check how many actually appear in the success files
already_absent_2d = fail_2d_ids - ids_2d
already_absent_3d = fail_3d_ids - ids_3d

print(f"\n  Of these, already absent from springback_2d.csv: "
      f"{len(already_absent_2d)}  ({sorted(already_absent_2d) if already_absent_2d else 'none'})")
print(f"  Of these, already absent from springback_3d.csv:  "
      f"{len(already_absent_3d)}  ({sorted(already_absent_3d) if already_absent_3d else 'none'})")

# Remove any that slipped through
to_remove_2d = fail_2d_ids & ids_2d
to_remove_3d = fail_3d_ids & ids_3d
print(f"\n  Rows to drop from springback_2d.csv: {len(to_remove_2d)}  "
      f"{sorted(to_remove_2d) if to_remove_2d else '(none)'}")
print(f"  Rows to drop from springback_3d.csv: {len(to_remove_3d)}  "
      f"{sorted(to_remove_3d) if to_remove_3d else '(none)'}")

clean_2d = df_2d[~df_2d["run_id"].isin(fail_2d_ids)].copy()

# Also flag runs that had stabilisation warnings (stab_energy_ratio > 5%)
# or high sb_stab_ratio as a potential quality concern, but do NOT remove
# them – just annotate.
if "stab_energy_ratio" in clean_2d.columns:
    high_stab = (clean_2d["stab_energy_ratio"] > 0.05)
    print(f"\n  Runs with stab_energy_ratio > 5%: {high_stab.sum()}  "
          f"(kept, but flagged)")

# Check for NaN in the target column
target_nans = clean_2d[target_2d].isna().sum()
print(f"  NaN in target column '{target_2d}': {target_nans}")
if target_nans > 0:
    clean_2d = clean_2d.dropna(subset=[target_2d])
    print(f"  → Dropped {target_nans} rows with NaN target.")

print(f"\n  ✓  Clean 2-D dataset: {clean_2d.shape[0]} rows  ×  {clean_2d.shape[1]} cols")

# ═══════════════════════════════════════════════════════════════════════
#  5.  Quick sanity checks on the clean dataset
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SANITY CHECKS ON CLEANED DATA")
print("=" * 72)

for col in input_params + [target_2d]:
    s = clean_2d[col]
    print(f"   {col:25s}  min={s.min():10.4f}  "
          f"mean={s.mean():10.4f}  max={s.max():10.4f}  "
          f"std={s.std():10.4f}")

# Check for duplicate (BHF, R, t) rows
dup_mask = clean_2d.duplicated(subset=input_params, keep=False)
print(f"\n   Duplicate (BHF, R, t) combinations: {dup_mask.sum()}")

# ═══════════════════════════════════════════════════════════════════════
#  6.  Save cleaned dataset
# ═══════════════════════════════════════════════════════════════════════
out_path = OUT_DIR / "cleaned_springback.csv"
clean_2d.to_csv(out_path, index=False)
print(f"\n  ✓  Saved cleaned dataset → {out_path}")
print(f"     {clean_2d.shape[0]} rows  ×  {clean_2d.shape[1]} columns\n")

# ═══════════════════════════════════════════════════════════════════════
#  7.  Also save a cleaned 3-D file for optional secondary use
# ═══════════════════════════════════════════════════════════════════════
clean_3d = df_3d[~df_3d["run_id"].isin(fail_3d_ids)].copy()
out_3d = OUT_DIR / "cleaned_springback_3d.csv"
clean_3d.to_csv(out_3d, index=False)
print(f"  ✓  Saved cleaned 3-D dataset → {out_3d}")
print(f"     {clean_3d.shape[0]} rows  ×  {clean_3d.shape[1]} columns\n")

print("Done.")

