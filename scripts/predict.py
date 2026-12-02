"""
predict.py
==========
Quick CLI tool to predict Springback Angle (theta_sb) for any given
Blank Holder Force (BHF), Tool Radius (R), and Sheet Thickness (t)
using both trained Random Forest and LSTM surrogate models, plus look
up the nearest historical Abaqus simulation in the dataset.

Usage:
  1) Command-line arguments:
       python scripts/predict.py 20 6 1.2
  2) Interactive prompt loop:
       python scripts/predict.py
"""

import os
import sys
import pathlib
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import numpy as np
import pandas as pd

ROOT     = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"

BOUNDS = {
    "BHF_kN": (8.0, 45.0),
    "R_mm":   (4.0, 12.0),
    "t_mm":   (0.8, 1.6),
}


def load_artifacts():
    """Load trained RF model, LSTM model, StandardScaler, and clean dataset."""
    import tensorflow as tf

    rf_model = joblib.load(OUT_DIR / "rf_model.joblib")
    scaler   = joblib.load(DATA_DIR / "processed" / "standard_scaler.joblib")
    lstm     = tf.keras.models.load_model(OUT_DIR / "lstm_model.keras")
    clean_df = pd.read_csv(
        DATA_DIR / "cleaned_springback.csv",
        usecols=["run_id", "set", "BHF_kN", "R_mm", "t_mm", "d_theta_wall_deg"],
    )
    return rf_model, lstm, scaler, clean_df


def predict_one(bhf: float, r: float, t: float, rf_model, lstm, scaler, clean_df):
    """Predict springback angle and find nearest Abaqus simulation."""
    warnings_list = []
    if not (BOUNDS["BHF_kN"][0] <= bhf <= BOUNDS["BHF_kN"][1]):
        warnings_list.append(f"BHF={bhf} is outside trained range {BOUNDS['BHF_kN']} kN")
    if not (BOUNDS["R_mm"][0] <= r <= BOUNDS["R_mm"][1]):
        warnings_list.append(f"R={r} is outside trained range {BOUNDS['R_mm']} mm")
    if not (BOUNDS["t_mm"][0] <= t <= BOUNDS["t_mm"][1]):
        warnings_list.append(f"t={t} is outside trained range {BOUNDS['t_mm']} mm")

    x = np.array([[bhf, r, t]], dtype=float)
    pred_rf = float(rf_model.predict(x)[0])

    x_sc = scaler.transform(x)
    x_seq = np.repeat(x_sc[:, np.newaxis, :], 5, axis=1)
    pred_lstm = float(lstm.predict(x_seq, verbose=0)[0, 0])

    span = np.array([45.0 - 8.0, 12.0 - 4.0, 1.6 - 0.8])
    diffs = (clean_df[["BHF_kN", "R_mm", "t_mm"]].values - x) / span
    dists = np.linalg.norm(diffs, axis=1)
    nearest = clean_df.iloc[int(np.argmin(dists))]

    print("\n" + "=" * 64)
    print(f"  INPUTS  : BHF = {bhf:.2f} kN | R = {r:.2f} mm | t = {t:.3f} mm")
    print("=" * 64)
    for w in warnings_list:
        print(f"  [!] Warning: {w} (extrapolating)")
    print(f"  Random Forest Prediction (Primary) : {pred_rf:.4f} deg")
    print(f"  LSTM RNN Prediction                : {pred_lstm:.4f} deg")
    print(f"  Inter-model Difference             : {abs(pred_rf - pred_lstm):.4f} deg")
    print("-" * 64)
    print(
        f"  Nearest Abaqus Run : {nearest['run_id']} (Set {nearest['set']}) -> "
        f"BHF={nearest['BHF_kN']:.2f}, R={nearest['R_mm']:.2f}, t={nearest['t_mm']:.3f}"
    )
    print(f"  Actual Abaqus θ_sb : {nearest['d_theta_wall_deg']:.4f} deg")
    print("=" * 64 + "\n")


def main():
    print("Loading trained models (Random Forest & LSTM)...")
    rf_model, lstm, scaler, clean_df = load_artifacts()

    if len(sys.argv) == 4:
        bhf, r, t = map(float, sys.argv[1:4])
        predict_one(bhf, r, t, rf_model, lstm, scaler, clean_df)
        return

    if len(sys.argv) not in (1, 4):
        print("Usage: python scripts/predict.py <BHF_kN> <R_mm> <t_mm>")
        sys.exit(1)

    print("\nInteractive Springback Predictor ready! (Type 'q' to quit)")
    print("Trained physical bounds: BHF [8-45 kN], R [4-12 mm], t [0.8-1.6 mm]\n")

    while True:
        try:
            raw = input("Enter BHF R t (e.g. 20 6 1.2) or 'q': ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                print("Goodbye!")
                break
            parts = raw.replace(",", " ").split()
            if len(parts) != 3:
                print("Please enter exactly 3 numbers: BHF R t\n")
                continue
            bhf, r, t = map(float, parts)
            predict_one(bhf, r, t, rf_model, lstm, scaler, clean_df)
        except ValueError:
            print("Invalid numbers. Example: 20 6 1.2\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break


if __name__ == "__main__":
    main()
