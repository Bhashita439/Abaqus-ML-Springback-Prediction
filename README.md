# Abaqus-Based Deep Drawing & Machine Learning Springback Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Abaqus/Standard](https://img.shields.io/badge/Abaqus-Implicit%20Standard-red.svg)](https://www.3ds.com/products-services/simulia/products/abaqus/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Live-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end computational mechanics and machine learning framework for predicting and mitigating **sidewall angular springback ($\theta_{sb}$)** in sheet metal deep drawing. The project integrates high-fidelity **Abaqus/Standard** non-linear finite element simulations with **Random Forest (RF)** and **Long Short-Term Memory (LSTM)** surrogate neural networks to replace repeated trial-and-error stamping simulations with instantaneous physical predictions.

---

## 👥 Authors & Academic Context

- **Student Investigators**: **Aditya Narayan Thakur** & **Bhashita Nalluri** ([@Bhashita439](https://github.com/Bhashita439))
- **Department**: Department of Mechanical Engineering
- **Project Supervisors & Guides**: **Dr. Kaushik** & **Dr. Rahul**
- **Date**: September 2026

---

## 📌 Project Overview

In sheet metal forming, elastic recovery upon punch release alters component geometry, producing dimensional deviations that degrade assembly tolerances and increase die rework costs. Springback cannot be controlled by varying individual process variables in isolation due to coupled non-linear interactions between forming load, friction, contact geometry, and sheet flexural rigidity.

```
       [Sheet Blank (t)]
      ====================
          |          |
   [Punch (R)]   [Blank Holder (BHF)]
          |          |
          v          v
   ===========================
        [Die Cavity (R)]
```

### Governing Design Parameters & Target Output
- **Blank Holder Force ($BHF$)** $\in [8.0, 45.0]\text{ kN}$: Clamps the blank flange; induces radial tensile membrane stress that shifts the neutral axis outward and diminishes through-thickness residual bending moments.
- **Tool Shoulder Radius ($R$)** $\in [4.0, 12.0]\text{ mm}$: Punch and die corner radius; dictates plastic strain localization and curvature over the tool shoulder.
- **Sheet Thickness ($t$)** $\in [0.8, 1.6]\text{ mm}$: Governs sheet flexural rigidity ($D \propto t^3$) and plastic section modulus ($Z_p \propto t^2$).
- **Target Response ($\theta_{sb}$)** [degrees]:
  $$\theta_{sb} = \left|\theta_{\text{after unloading}} - \theta_{\text{under tool}}\right|$$

---

## 🔬 Finite Element Simulation Methodology

All simulations were solved in **Abaqus/Standard** using an **implicit quasi-static** procedure to avoid artificial dynamic inertial vibrations during springback:
1. **Step-1-Hold**: Clamping blank against the die under prescribed $BHF$ ($8$ to $45\text{ kN}$).
2. **Step-2-Draw**: Punch strokes vertically by $25.0\text{ mm}$ (cup depth) under non-linear elastoplastic contact with Coulomb friction ($\mu = 0.10$).
3. **Step-3-Springback**: Complete tool retraction and unconstrained elastic relaxation to static equilibrium.

### Dataset Quality Control & Scale
- **Raw Campaign**: 3,134 converged 2D axisymmetric simulations and 137 full 3D solid simulations.
- **Quality Control**: 23 failed runs (`failed_runs.csv`) due to excessive distortion or minimum time step limits were isolated and removed.
- **Augmentation Assessment**: Initial project target was 27 base factorial cases $\times 10 \approx 270$ cases. The available 3,134 verified FEA cases provided **11.6× the target scale**, completely eliminating the need for synthetic interpolation.
- **Splits**: 80% Train (2,507 runs) / 20% Held-Out Test (627 runs), stratified across DOE subsets.

---

## 📊 Model Benchmark & Test Set Evaluation

Both models were evaluated on the strictly unseen 20% test split (627 simulations):

| Model Architecture | MAE [deg] | RMSE [deg] | $R^2$ Score | Selection Status |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest Regressor (Tuned)** | **0.1108°** | **0.1621°** | **0.9929** | **★ Selected Primary Surrogate** |
| **LSTM RNN (Parameter Sweeps)** | 0.3812° | 0.5235° | 0.9251 | Sequence baseline model |
| **LSTM RNN (Full Test Split)** | 0.3833° | 0.5251° | 0.9250 | Full test evaluation |

> **Key Takeaway**: Random Forest achieved near-perfect predictive accuracy ($R^2 = 0.9929$, $\text{MAE} = 0.1108^\circ$), proving decisively superior for tabular physical parameter spaces.

---

## 📈 Visualizations

### Parity Plot & Feature Importance
The parity plot compares predicted vs. actual Abaqus springback against the ideal $y = x$ reference line. Feature importance demonstrates the physical dominance of sheet thickness.

| Parity Plot ($y = x$ Benchmark) | Random Forest Feature Importance |
| :---: | :---: |
| ![Parity Plot](outputs/parity_plot.png) | ![Feature Importance](outputs/feature_importance.png) |

### Residual Diagnostics & Optimization Landscape
Residual error histograms confirm zero-centered Gaussian distributions. The 2D contour slices show the surrogate response surface and Candidate #1 location.

| Residual Analysis Across Parameter Domains | Surrogate Optimization Response Surface |
| :---: | :---: |
| ![Residuals](outputs/residual_plots.png) | ![Optimization Surface](outputs/optimization_surface.png) |

---

## ⚙️ Physical Mechanisms & Feature Importance

Analysis of the Random Forest surrogate reveals the relative influence of each parameter on springback angle:

1. **Sheet Thickness ($t$) — 88.18% Relative Importance**:
   - Bending rigidity scales cubically:
     $$D = \frac{E t^3}{12(1 - \nu^2)}$$
   - Thicker sheets ($1.60\text{ mm}$) exhibit a dramatically lower ratio of elastic-to-plastic strain, suppressing springback from $16.8^\circ$ down to $\approx 5.3^\circ$.
2. **Tool Radius ($R$) — 6.26% Relative Importance**:
   - Sharper tool radii ($R = 4.0\text{ mm}$) localize severe bending strain into a tight plastic hinge, preventing broad elastic curvature along the cup wall.
3. **Blank Holder Force ($BHF$) — 5.56% Relative Importance**:
   - Higher BHF superimposes in-plane radial tension across the blank, shifting the neutral axis outward and evening out through-thickness residual stress differentials.

---

## 🎯 ML-Assisted Surrogate Optimization (Slide 17)

Evaluating 126,075 dense grid candidate combinations within the physical domain ($BHF \in [8, 45]\text{ kN}$, $R \in [4, 12]\text{ mm}$, $t \in [0.8, 1.6]\text{ mm}$) identified the top novel parameter combinations that minimize springback:

| Rank | $BHF$ [kN] | $R$ [mm] | $t$ [mm] | Predicted $\hat{\theta}_{sb}$ [deg] | Min. Distance to Dataset | Recommended Role |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **8.00** | **4.00** | **1.600** | **5.5828°** | **0.1047** | **Primary candidate for fresh Abaqus validation** |
| **#2** | 11.50 | 4.00 | 1.600 | 5.6354° | 0.0394 | Alternative high-stiffness / high-BHF condition |
| **#3** | 8.00 | 4.40 | 1.600 | 5.6451° | 0.0650 | Alternative candidate with adjusted tool radius |
| **#4** | 13.50 | 4.00 | 1.600 | 5.7319° | 0.0311 | Alternative candidate with moderate blank holder force |
| **#5** | 8.00 | 4.00 | 1.560 | 5.7325° | 0.0927 | Alternative candidate with tighter die radius |

---

## 🧪 Slide 18 Abaqus Validation Verification Table

Benchmarking against actual Abaqus finite element simulations:

| Validation Metric / Parameter | Unseen Test Set Run (`X1715`) | Campaign Global Optimum (`X1872`) | Candidate #1 (ML Recommendation) |
| :--- | :---: | :---: | :---: |
| **Selected $BHF$** | **11.69 kN** | **12.70 kN** | **8.00 kN** |
| **Selected $R$** | **4.51 mm** | **4.08 mm** | **4.00 mm** |
| **Selected $t$** | **1.577 mm** | **1.584 mm** | **1.600 mm** |
| **ML Prediction ($\hat{\theta}_{ML}$)** | **6.1555°** | **6.1141°** | **5.5828°** |
| **Abaqus Simulation Result ($\theta_{Abaqus}$)** | **5.7501°** | **5.3022°** | *Pending verification FEA* |
| **Absolute Error ($|\theta_{Abaqus} - \hat{\theta}_{ML}|$)** | **0.4054°** | **0.8118°** | *~0.0442° (vs nearest L0023)* |
| **Percentage Error** | **7.05%** | **15.31%** | *~0.79% (vs nearest L0023)* |
| **Validation Type** | Unseen 20% Test Split | Leave-One-Out Hold-Out | Parametric FEA Script Ready |

---

## 📁 Repository Structure

```
Abaqus-ML-Springback-Prediction/
├── dataset/                                # Raw Abaqus simulation data
│   ├── springback_2d.csv                   # 3,134 2D axisymmetric FEA runs
│   ├── springback_3d.csv                   # 137 3D solid FEA runs
│   ├── springback_3d_with_2d.csv           # Merged 3D dataset with 2D attributes
│   ├── mesh_convergence_2d.csv             # Element size convergence study
│   ├── failed_runs.csv                     # 23 isolated unconverged runs
│   └── summary.txt                         # Simulation campaign summary log
├── data/                                   # Processed datasets
│   ├── cleaned_springback.csv              # Curated primary dataset (3,134 rows)
│   ├── cleaned_springback_3d.csv           # Curated 3D dataset (137 rows)
│   └── processed/                          # Scaled and unscaled train/test splits
│       ├── train_unscaled.csv              # 80% train split (raw)
│       ├── test_unscaled.csv               # 20% test split (raw)
│       ├── standard_scaler.joblib          # Fitted StandardScaler
│       └── minmax_scaler.joblib            # Fitted MinMaxScaler
├── docs/                                   # Project presentation & reference materials
│   └── project modeling SpringbackML.pdf   # Original coursework proposal deck
├── outputs/                                # Deliverables, models, metrics & plots
│   ├── Updated_Springback_Presentation.pptx# Completed 22-slide presentation
│   ├── Final_Project_Report.docx           # Formatted academic report with speaking notes
│   ├── model_comparison_metrics.csv        # RF vs LSTM benchmark metrics
│   ├── slide_18_validation_table.csv       # Multi-case Abaqus validation table
│   ├── slide_18_presentation_format.csv    # Exact Slide 18 presentation table
│   ├── validation_candidates.csv           # Top 5 low-springback candidate settings
│   ├── rf_model.joblib                     # Trained Random Forest surrogate
│   ├── lstm_model.keras                    # Trained LSTM sequence surrogate
│   ├── parity_plot.png                     # Predicted vs actual parity plot
│   ├── feature_importance.png              # Relative importance bar chart
│   ├── residual_plots.png                  # Residual error distributions
│   └── optimization_surface.png            # Optimization response contours
├── scripts/                                # Modular pipeline execution scripts
│   ├── 01_explore_and_clean.py             # Data exploration, schema audit & cleaning
│   ├── 02_augment_and_preprocess.py        # Augmentation check & train-test splitting
│   ├── 03_train_models.py                  # RF tuning, LSTM training & diagnostics
│   ├── 04_optimize_springback.py           # Surrogate grid optimization (126k points)
│   ├── 05_validation_and_abaqus.py         # Slide 18 validation table compilation
│   ├── 06_generate_deliverables.py         # Auto-generates PPTX and DOCX deliverables
│   ├── predict.py                          # Quick CLI predictor for arbitrary (BHF, R, t)
│   ├── run_abaqus_validation.py            # Abaqus/Standard parametric automation script
│   └── app.py                              # Interactive Streamlit web application
├── launch_dashboard.bat                    # One-click Windows launcher for Streamlit app
├── .gitignore                              # Git exclusion rules
├── requirements.txt                        # Project dependencies
└── README.md                               # Project documentation
```

---

## 🚀 Installation & Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Bhashita439/Abaqus-ML-Springback-Prediction.git
cd Abaqus-ML-Springback-Prediction
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the End-to-End Pipeline
```bash
# Step 1: Explore & clean datasets
python scripts/01_explore_and_clean.py

# Step 2: Augmentation assessment & preprocessing
python scripts/02_augment_and_preprocess.py

# Step 3: Train Random Forest & LSTM models + generate plots
python scripts/03_train_models.py

# Step 4: ML-assisted surrogate optimization (min theta_sb)
python scripts/04_optimize_springback.py

# Step 5: Compile Slide 18 validation table & verify Abaqus script
python scripts/05_validation_and_abaqus.py

# Step 6: Generate final PowerPoint (.pptx) and Word (.docx) deliverables
python scripts/06_generate_deliverables.py
```

### 4. Launch the Interactive Streamlit Web App
```bash
python -m streamlit run scripts/app.py
# Or on Windows, simply double-click: launch_dashboard.bat
```
*The interactive app features both visual sliders and exact numeric inputs for $BHF$, $R$, and $t$, instant dual-model predictions ($\text{RF}$ vs. $\text{LSTM}$), nearest historical Abaqus run lookup, dynamic sensitivity curves, 2D response contours, and direct download buttons for all project deliverables.*

### 5. Quick Terminal Prediction (CLI)
```bash
# One-shot prediction for BHF=20 kN, R=6 mm, t=1.2 mm:
python scripts/predict.py 20 6 1.2

# Or interactive prompt mode:
python scripts/predict.py
```

### 5. Run Abaqus Validation Simulation (on workstation with Abaqus/Standard)
```bash
abaqus cae noGUI=scripts/run_abaqus_validation.py
```

---

## 📚 References
1. **Dassault Systèmes (2024)**. *Abaqus Analysis User's Guide*, SIMULIA Documentation.
2. **Breiman, L. (2001)**. *Random Forests*. Machine Learning, 45(1), 5–32.
3. **Hochreiter, S., & Schmidhuber, J. (1997)**. *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.
4. **Marciniak, Z., Duncan, J. L., & Hu, S. J. (2002)**. *Mechanics of Sheet Metal Forming*. Butterworth-Heinemann.
5. **Wagoner, R. H., Lim, H., & Lee, M. G. (2013)**. *Advanced sheet forming mechanics: Springback*. International Journal of Plasticity, 45, 3–20.

