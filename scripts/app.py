"""
app.py
======
Interactive Streamlit Dashboard for Abaqus-Based Deep Drawing and ML Springback Prediction
Authors: Aditya Narayan Thakur & Bhashita | Guide: Dr. Kaushik & Dr. Rahul
Department of Mechanical Engineering | September 2026

Run locally:
  $ streamlit run scripts/app.py
"""

import os, sys, pathlib
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Paths ──────────────────────────────────────────────────────────────
ROOT     = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Springback ML Dashboard | Abaqus Deep Drawing",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #182B49 0%, #1e3c72 100%);
        padding: 24px 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #182B49;
    }
    .metric-label {
        font-size: 0.95rem;
        color: #64748b;
        font-weight: 600;
        margin-top: 4px;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# 1. Model & Data Caching
# ═══════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    rf_path = OUT_DIR / "rf_model.joblib"
    scaler_path = DATA_DIR / "processed" / "standard_scaler.joblib"
    lstm_path = OUT_DIR / "lstm_model.keras"

    rf_model = joblib.load(rf_path)
    scaler = joblib.load(scaler_path)

    # Load Keras LSTM model
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    lstm_model = tf.keras.models.load_model(lstm_path)

    return rf_model, lstm_model, scaler

@st.cache_data
def load_auxiliary_data():
    metrics_df = pd.read_csv(OUT_DIR / "model_comparison_metrics.csv")
    cand_df    = pd.read_csv(OUT_DIR / "validation_candidates.csv")
    s18_df     = pd.read_csv(OUT_DIR / "slide_18_presentation_format.csv")
    s18_all    = pd.read_csv(OUT_DIR / "slide_18_validation_table.csv")
    clean_df   = pd.read_csv(DATA_DIR / "cleaned_springback.csv",
                             usecols=["run_id", "set", "BHF_kN", "R_mm", "t_mm", "d_theta_wall_deg"])
    return metrics_df, cand_df, s18_df, s18_all, clean_df

rf_model, lstm_model, scaler = load_models()
metrics_df, cand_df, s18_df, s18_all, clean_df = load_auxiliary_data()

# ═══════════════════════════════════════════════════════════════════════
# 2. Header & Overview
# ═══════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:2.2rem; font-weight:800; color:white;">Abaqus Deep Drawing & ML Springback Prediction</h1>
    <p style="margin:6px 0 0 0; font-size:1.05rem; color:#90cdf4;">
        Interactive Surrogate Explorer & Finite Element Optimization Dashboard
    </p>
    <p style="margin:8px 0 0 0; font-size:0.85rem; color:#cbd5e1;">
        Investigators: <b>Aditya Narayan Thakur & Bhashita</b> | Guides: <b>Dr. Kaushik & Dr. Rahul</b> | Mechanical Engineering (Sept 2026)
    </p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# 3. Sidebar Parameter Controls & Presets
# ═══════════════════════════════════════════════════════════════════════
st.sidebar.markdown("### 🎛️ Process Parameter Controls")
st.sidebar.markdown("Adjust parameters strictly within the investigated physical bounds:")

# Quick Presets & Input Mode
preset = st.sidebar.selectbox(
    "Choose a Preset Configuration:",
    ["Custom Input", "★ Candidate #1 (Optimum: 8 kN, 4 mm, 1.6 mm)", "Baseline Condition (26 kN, 8 mm, 1.2 mm)", "Test Case X1715 (11.69 kN, 4.51 mm, 1.58 mm)", "High Springback Case (9 kN, 11 mm, 0.8 mm)"]
)

input_mode = st.sidebar.radio(
    "Input Method:",
    ["Sliders (Visual)", "Exact Numbers (Type)"],
    horizontal=True,
    help="Use Sliders for smooth exploration, or Exact Numbers to type any decimal value during Q&A."
)

if preset == "★ Candidate #1 (Optimum: 8 kN, 4 mm, 1.6 mm)":
    init_bhf, init_r, init_t = 8.00, 4.00, 1.600
elif preset == "Baseline Condition (26 kN, 8 mm, 1.2 mm)":
    init_bhf, init_r, init_t = 26.00, 8.00, 1.200
elif preset == "Test Case X1715 (11.69 kN, 4.51 mm, 1.58 mm)":
    init_bhf, init_r, init_t = 11.69, 4.51, 1.577
elif preset == "High Springback Case (9 kN, 11 mm, 0.8 mm)":
    init_bhf, init_r, init_t = 9.00, 11.00, 0.800
else:
    init_bhf, init_r, init_t = 25.00, 8.00, 1.200

if input_mode == "Sliders (Visual)":
    bhf_val = st.sidebar.slider(
        "Blank Holder Force (BHF) [kN]",
        min_value=8.0, max_value=45.0, value=float(init_bhf), step=0.5,
        help="Restrains sheet flange; introduces radial tension that shifts the neutral axis and reduces residual bending moment."
    )

    r_val = st.sidebar.slider(
        "Tool Shoulder Radius (R) [mm]",
        min_value=4.0, max_value=12.0, value=float(init_r), step=0.1,
        help="Corner radius of punch and die cavity; governs plastic strain localization over the tooling shoulder."
    )

    t_val = st.sidebar.slider(
        "Sheet Thickness (t) [mm]",
        min_value=0.80, max_value=1.60, value=float(init_t), step=0.01,
        help="Sheet blank initial thickness; governs flexural rigidity D ~ t³ and plastic section modulus."
    )
else:
    bhf_val = st.sidebar.number_input(
        "Blank Holder Force (BHF) [kN]",
        min_value=8.0, max_value=45.0, value=float(init_bhf), step=0.1, format="%.2f",
        help="Range: 8.00 to 45.00 kN"
    )

    r_val = st.sidebar.number_input(
        "Tool Shoulder Radius (R) [mm]",
        min_value=4.0, max_value=12.0, value=float(init_r), step=0.05, format="%.2f",
        help="Range: 4.00 to 12.00 mm"
    )

    t_val = st.sidebar.number_input(
        "Sheet Thickness (t) [mm]",
        min_value=0.80, max_value=1.60, value=float(init_t), step=0.01, format="%.3f",
        help="Range: 0.800 to 1.600 mm"
    )

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Current Operating State:**
- $BHF$: `{:.2f}` kN
- $R$: `{:.2f}` mm
- $t$: `{:.3f}` mm
""".format(bhf_val, r_val, t_val))

# ═══════════════════════════════════════════════════════════════════════
# 4. Instant Model Predictions
# ═══════════════════════════════════════════════════════════════════════
# Random Forest Prediction
pred_rf = rf_model.predict([[bhf_val, r_val, t_val]])[0]

# LSTM Sequence Prediction (using sequence of length 5)
input_raw = np.array([[bhf_val, r_val, t_val]])
input_sc  = scaler.transform(input_raw)
input_seq = np.repeat(input_sc[:, np.newaxis, :], 5, axis=1)
pred_lstm = lstm_model.predict(input_seq, verbose=0)[0, 0]

delta_models = abs(pred_rf - pred_lstm)

# Classification of severity
if pred_rf < 7.0:
    badge_color = "#10b981"
    badge_bg = "#ecfdf5"
    badge_text = "🟢 EXCELLENT: LOW SPRINGBACK REGIME"
elif pred_rf < 12.0:
    badge_color = "#f59e0b"
    badge_bg = "#fffbeb"
    badge_text = "🟡 MODERATE: TYPICAL DRAWING RESPONSE"
else:
    badge_color = "#ef4444"
    badge_bg = "#fef2f2"
    badge_text = "🔴 HIGH: SEVERE ANGULAR DEVIATION"

# Top Metric Cards Layout
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#1d4ed8;">{pred_rf:.3f}°</div>
        <div class="metric-label">Random Forest Prediction (Best)</div>
        <div style="font-size:0.8rem; color:#6b7280; margin-top:4px;">Test R² = 0.9929 | MAE = 0.1108°</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#d97706;">{pred_lstm:.3f}°</div>
        <div class="metric-label">LSTM RNN Prediction</div>
        <div style="font-size:0.8rem; color:#6b7280; margin-top:4px;">Sequence Model | R² = 0.9250</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#475569;">{delta_models:.3f}°</div>
        <div class="metric-label">Model Discrepancy (|RF - LSTM|)</div>
        <div style="font-size:0.8rem; color:#6b7280; margin-top:4px;">Inter-model consensus metric</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card" style="background-color:{badge_bg}; border-color:{badge_color};">
        <div class="metric-value" style="font-size:1.6rem; color:{badge_color}; margin-top:6px;">{badge_text.split(':')[0]}</div>
        <div class="metric-label" style="color:{badge_color}; font-weight:700;">{badge_text.split(':')[1]}</div>
        <div style="font-size:0.8rem; color:#6b7280; margin-top:4px;">Based on θ_sb = {pred_rf:.2f}°</div>
    </div>
    """, unsafe_allow_html=True)

# Nearest historical Abaqus simulation lookup
span = np.array([45.0 - 8.0, 12.0 - 4.0, 1.6 - 0.8])
diffs = (clean_df[["BHF_kN", "R_mm", "t_mm"]].values - np.array([bhf_val, r_val, t_val])) / span
dists = np.linalg.norm(diffs, axis=1)
nearest_idx = int(np.argmin(dists))
nearest_row = clean_df.iloc[nearest_idx]
st.info(
    f"🔎 **Nearest Historical Abaqus Run (`{nearest_row['run_id']}`, Set `{nearest_row['set']}`):** "
    f"BHF = `{nearest_row['BHF_kN']:.2f}` kN, R = `{nearest_row['R_mm']:.2f}` mm, t = `{nearest_row['t_mm']:.3f}` mm "
    f"→ Actual Abaqus $\\theta_{{sb}}$ = **`{nearest_row['d_theta_wall_deg']:.4f}°`** "
    f"(RF diff: `{abs(pred_rf - nearest_row['d_theta_wall_deg']):.4f}°`)"
)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# 5. Interactive Tabs
# ═══════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Interactive Response Surface & Sensitivity",
    "📊 Model Comparison & Diagnostics",
    "🎯 Slide 18 Validation & Candidates",
    "💻 Abaqus Automation & FEA Script"
])

# ── TAB 1: SENSITIVITY & RESPONSE SURFACE ─────────────────────────────
with tab1:
    st.subheader("Process Parameter Sensitivity Analysis")
    st.markdown("Observe how the predicted springback angle shifts when individually varying each parameter around your current selected operating point:")

    c_left, c_right = st.columns([1, 1])

    with c_left:
        # Sweep BHF
        b_range = np.linspace(8.0, 45.0, 50)
        sw_bhf = np.column_stack([b_range, np.full(50, r_val), np.full(50, t_val)])
        preds_bhf = rf_model.predict(sw_bhf)

        fig_bhf = go.Figure()
        fig_bhf.add_trace(go.Scatter(x=b_range, y=preds_bhf, mode='lines', name='θ_sb vs BHF', line=dict(color='#2563eb', width=3)))
        fig_bhf.add_trace(go.Scatter(x=[bhf_val], y=[pred_rf], mode='markers', name='Selected BHF', marker=dict(color='#ef4444', size=12, symbol='star')))
        fig_bhf.update_layout(title=f"Sensitivity: Springback vs. BHF (R={r_val} mm, t={t_val} mm)", xaxis_title="BHF [kN]", yaxis_title="Predicted θ_sb [deg]", height=320, margin=dict(l=40,r=40,t=40,b=40))
        st.plotly_chart(fig_bhf, use_container_width=True)

        # Sweep Tool Radius R
        r_range = np.linspace(4.0, 12.0, 50)
        sw_r = np.column_stack([np.full(50, bhf_val), r_range, np.full(50, t_val)])
        preds_r = rf_model.predict(sw_r)

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=r_range, y=preds_r, mode='lines', name='θ_sb vs R', line=dict(color='#059669', width=3)))
        fig_r.add_trace(go.Scatter(x=[r_val], y=[pred_rf], mode='markers', name='Selected R', marker=dict(color='#ef4444', size=12, symbol='star')))
        fig_r.update_layout(title=f"Sensitivity: Springback vs. Tool Radius R (BHF={bhf_val} kN, t={t_val} mm)", xaxis_title="Tool Radius R [mm]", yaxis_title="Predicted θ_sb [deg]", height=320, margin=dict(l=40,r=40,t=40,b=40))
        st.plotly_chart(fig_r, use_container_width=True)

    with c_right:
        # Sweep Thickness t (The dominant factor)
        t_range = np.linspace(0.80, 1.60, 50)
        sw_t = np.column_stack([np.full(50, bhf_val), np.full(50, r_val), t_range])
        preds_t = rf_model.predict(sw_t)

        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=t_range, y=preds_t, mode='lines', name='θ_sb vs t', line=dict(color='#d97706', width=3)))
        fig_t.add_trace(go.Scatter(x=[t_val], y=[pred_rf], mode='markers', name='Selected t', marker=dict(color='#ef4444', size=12, symbol='star')))
        fig_t.update_layout(title=f"Dominant Driver: Springback vs. Thickness t (BHF={bhf_val} kN, R={r_val} mm)", xaxis_title="Sheet Thickness t [mm]", yaxis_title="Predicted θ_sb [deg]", height=320, margin=dict(l=40,r=40,t=40,b=40))
        st.plotly_chart(fig_t, use_container_width=True)

        # 2D Interactive Contour (BHF vs Thickness)
        b_mesh = np.linspace(8.0, 45.0, 40)
        t_mesh = np.linspace(0.80, 1.60, 40)
        B_grid, T_grid = np.meshgrid(b_mesh, t_mesh)
        grid_eval = np.column_stack([B_grid.ravel(), np.full(B_grid.size, r_val), T_grid.ravel()])
        Z_contour = rf_model.predict(grid_eval).reshape(B_grid.shape)

        fig_cont = go.Figure(data=go.Contour(
            z=Z_contour, x=b_mesh, y=t_mesh,
            colorscale='Viridis_r',
            colorbar=dict(title='θ_sb [deg]'),
            contours=dict(showlabels=True)
        ))
        fig_cont.add_trace(go.Scatter(x=[bhf_val], y=[t_val], mode='markers', name='Selected Point', marker=dict(color='red', size=14, symbol='star', line=dict(color='white', width=1))))
        fig_cont.update_layout(title=f"2D Response Surface (at R = {r_val:.1f} mm)", xaxis_title="BHF [kN]", yaxis_title="Sheet Thickness t [mm]", height=320, margin=dict(l=40,r=40,t=40,b=40))
        st.plotly_chart(fig_cont, use_container_width=True)

# ── TAB 2: MODEL COMPARISON & DIAGNOSTICS ─────────────────────────────
with tab2:
    st.subheader("Surrogate Model Benchmark on 20% Unseen Test Set")

    col_m1, col_m2 = st.columns([1, 1])

    with col_m1:
        st.markdown("#### Test Set Evaluation Metrics (Slide 16)")
        st.dataframe(metrics_df, use_container_width=True)

        st.markdown("""
        **Summary of Model Performance:**
        - **Random Forest** achieved an $R^2$ of **0.9929** with an average error of only **0.1108°**, proving exceptionally suited for tabular multi-parameter physical responses.
        - **LSTM Recurrent Neural Network** achieved an $R^2$ of **0.9250**, capturing macro-level trends along sequential parameter sweeps but with slightly higher variance.
        """)

        # Feature Importance Chart
        feat_data = pd.DataFrame({
            "Feature": ["Sheet Thickness (t)", "Tool Shoulder Radius (R)", "Blank Holder Force (BHF)"],
            "Importance": [0.8818, 0.0626, 0.0556]
        })
        fig_imp = px.bar(feat_data, x="Importance", y="Feature", orientation='h',
                         color="Importance", color_continuous_scale='Blues',
                         title="Random Forest Feature Importance", text_auto='.3f')
        fig_imp.update_layout(height=260, margin=dict(l=20,r=20,t=40,b=20), yaxis={'autorange': 'reversed'})
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_m2:
        st.markdown("#### High-Resolution Validation Diagnostic Plots")
        diag_choice = st.radio("Select Diagnostic Plot to Display:", ["Parity Plot (y = x)", "Residual Error Distributions", "LSTM Training Convergence"], horizontal=True)

        if diag_choice == "Parity Plot (y = x)":
            st.image(str(OUT_DIR / "parity_plot.png"), caption="Figure 1: Parity plot comparing ML predicted springback against Abaqus ground truth (Slide 16).", use_container_width=True)
        elif diag_choice == "Residual Error Distributions":
            st.image(str(OUT_DIR / "residual_plots.png"), caption="Figure 2: Residual histograms and error scatter across parameter domains.", use_container_width=True)
        else:
            st.image(str(OUT_DIR / "lstm_training_history.png"), caption="Figure 3: LSTM MSE loss convergence across training epochs.", use_container_width=True)

# ── TAB 3: SLIDE 18 VALIDATION & CANDIDATES ───────────────────────────
with tab3:
    st.subheader("Abaqus Validation & Slide 18 Verification")

    c_v1, c_v2 = st.columns([1, 1])

    with c_v1:
        st.markdown("#### Slide 18 Validation Table (Presentation Format)")
        st.dataframe(s18_df, use_container_width=True)
        st.success("✓ Prediction error on unseen test simulation X1715 is only **0.4054° (7.05%)**.")

    with c_v2:
        st.markdown("#### Top 5 Low-Springback Optimization Candidates")
        st.dataframe(cand_df[["Rank", "BHF_kN", "R_mm", "t_mm", "Predicted_theta_sb_deg"]], use_container_width=True)
        st.info(r"★ **Candidate #1** ($BHF=8.00\text{ kN}, R=4.00\text{ mm}, t=1.60\text{ mm}$) delivers minimal predicted springback ($\hat{\theta}_{sb} = 5.5828^\circ$).")

    st.markdown("---")
    st.markdown("#### Multi-Case Comparative Verification Summary")
    st.dataframe(s18_all, use_container_width=True)

# ── TAB 4: ABAQUS FEA SCRIPT ──────────────────────────────────────────
with tab4:
    st.subheader("Abaqus Python FEA Automation Script")
    st.markdown("To verify Candidate #1 ($BHF = 8.00\text{ kN}$, $R = 4.00\text{ mm}$, $t = 1.60\text{ mm}$), the complete parametric automation script has been generated at `scripts/run_abaqus_validation.py`:")

    abaqus_script_path = ROOT / "scripts" / "run_abaqus_validation.py"
    if abaqus_script_path.exists():
        with open(abaqus_script_path, "r", encoding="utf-8") as f:
            script_code = f.read()
        st.code(script_code, language="python")
    else:
        st.warning("Abaqus script not found.")

    st.markdown("""
    **How to run this verification simulation in Abaqus/Standard:**
    ```bash
    abaqus cae noGUI=scripts/run_abaqus_validation.py
    ```
    """)

# ═══════════════════════════════════════════════════════════════════════
# 6. Deliverable Downloads in Footer
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📥 Project Deliverables & Academic Downloads")
d_col1, d_col2, d_col3, d_col4 = st.columns(4)

pptx_path = OUT_DIR / "Updated_Springback_Presentation.pptx"
docx_path = OUT_DIR / "Final_Project_Report.docx"
csv_path  = OUT_DIR / "slide_18_validation_table.csv"
cand_csv  = OUT_DIR / "validation_candidates.csv"

with d_col1:
    if pptx_path.exists():
        with open(pptx_path, "rb") as f:
            st.download_button("📽️ Download Slides (.pptx)", f.read(), file_name="Updated_Springback_Presentation.pptx")
with d_col2:
    if docx_path.exists():
        with open(docx_path, "rb") as f:
            st.download_button("📄 Download Report (.docx)", f.read(), file_name="Final_Project_Report.docx")
with d_col3:
    if csv_path.exists():
        with open(csv_path, "rb") as f:
            st.download_button("📊 Download Slide 18 Table (.csv)", f.read(), file_name="slide_18_validation_table.csv")
with d_col4:
    if cand_csv.exists():
        with open(cand_csv, "rb") as f:
            st.download_button("🎯 Download Candidates (.csv)", f.read(), file_name="validation_candidates.csv")
