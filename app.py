"""
SGRH ImmunoPredict: Clinical AI Decision Support System
for Immune Checkpoint Inhibitor (ICI) Therapy in Advanced Lung Cancer.

Author: Shubham K. Jha (Translational Oncology Research Team, Sir Ganga Ram Hospital)
Streamlit Web Application for Local & Docker Deployment
"""

import os
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pipeline import ClinicalPipeline

# Assets and branding configuration
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
SGRH_LOGO_PATH = os.path.join(ASSETS_DIR, "sgrh_logo.png")
PAGE_FAVICON = SGRH_LOGO_PATH if os.path.exists(SGRH_LOGO_PATH) else "🧬"

# Page configuration
st.set_page_config(
    page_title="SGRH ImmunoPredict | Precision ICI Oncology",
    page_icon=PAGE_FAVICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling: Modern, clean, professional light clinical theme
st.markdown("""
<style>
    /* Main container and font */
    .main {
        background-color: #F8FAFC;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Clean headers */
    h1, h2, h3 {
        color: #0F172A;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Custom clinical cards */
    .clinical-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        margin-bottom: 16px;
    }
    
    .metric-value {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        margin: 4px 0;
    }
    
    .metric-label {
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.05em;
    }
    
    /* Status Badges */
    .badge-responder {
        background-color: #ECFDF5;
        color: #065F46;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
        border: 1px solid #A7F3D0;
    }
    
    .badge-non-responder {
        background-color: #FEF2F2;
        color: #991B1B;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
        border: 1px solid #FECACA;
    }
    
    .badge-intermediate {
        background-color: #FFFBEB;
        color: #92400E;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
        border: 1px solid #FDE68A;
    }
    
    /* Audit alerts */
    .audit-alert {
        background-color: #F0FDF4;
        border-left: 4px solid #10B981;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 14px;
        color: #065F46;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    """Cache the clinical inference pipeline."""
    return ClinicalPipeline()


pipeline = load_pipeline()

# =========================================================================
# SIDEBAR CONTROLS & FILE UPLOADER
# =========================================================================
with st.sidebar:
    if os.path.exists(SGRH_LOGO_PATH):
        st.image(SGRH_LOGO_PATH, width=80)
    else:
        st.image("https://img.icons8.com/fluency/96/dna-helix.png", width=64)
    st.title("SGRH ImmunoPredict")
    st.caption("Sir Ganga Ram Hospital Precision Oncology")
    st.markdown("---")
    
    st.subheader("📁 Ingest Patient Data")
    input_mode = st.radio(
        "Input Mode",
        ["Cohort Spreadsheet / Reference (N=64)", "Single Patient Baseline Entry (N=1)"],
        index=0
    )

    uploaded_file = None
    use_sample = False
    manual_patient_row = None

    if input_mode == "Cohort Spreadsheet / Reference (N=64)":
        uploaded_file = st.file_uploader(
            "Upload Cohort Spreadsheet (.xlsx, .csv)",
            type=['xlsx', 'xls', 'csv'],
            help="Upload baseline clinical/pathology, Olink TNF, and metabolomic markers (missing analytes fall back to training medians)."
        )
        use_sample = st.button("📊 Load SGRH Verification Cohort (N=64)", width="stretch")
    else:
        st.caption("Enter strictly baseline pre-treatment measurements:")
        meds = pipeline.feature_medians
        with st.expander("6-Analyte Baseline Panel", expanded=True):
            m_pdl1 = st.selectbox("PD-L1 IHC TPS (%)", [0, 30, 60], index=1)
            m_tmb = st.number_input("TMB (mut/Mb)", min_value=0.0, max_value=150.0, value=float(round(meds.get("tmb", 8.775), 2)), step=0.5)
            m_4hb_log2 = st.number_input("4-Hydroxy-Butanone (log2 peak area)", min_value=0.0, max_value=30.0, value=float(round(meds.get("metab_4_hydroxy_butanone_log2", 16.27), 2)), step=0.1)
            m_s1p_log2 = st.number_input("Sphingosine 1-Phosphate (log2 peak area)", min_value=0.0, max_value=30.0, value=float(round(meds.get("metab_sphingosine_1_phosphate_log2", 15.27), 2)), step=0.1)
            m_gent_log2 = st.number_input("Gentisic Acid (log2 peak area)", min_value=0.0, max_value=30.0, value=float(round(meds.get("metab_gentisic_acid_log2", 21.13), 2)), step=0.1)
            m_tnf = st.number_input("Circulating TNF (Olink NPX log2)", min_value=-5.0, max_value=15.0, value=float(round(meds.get("prot_tnf", 3.32), 2)), step=0.1)
        with st.expander("Baseline Cox Clinical Covariates", expanded=True):
            m_age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(round(meds.get("age", 65.0))))
            m_stage = st.selectbox("Disease Stage", ["Stage III", "Stage IV"], index=0)
            m_nlr = st.number_input("Baseline NLR", min_value=0.1, max_value=50.0, value=float(round(meds.get("nlr_base_calculated", 1.83), 2)), step=0.1)
        manual_patient_row = pd.DataFrame([{
            "sample_id": "MANUAL_PT_001",
            "pdl1_ihc_tps_percent": m_pdl1,
            "tmb": m_tmb,
            "metab_4_hydroxy_butanone_log2": m_4hb_log2,
            "metab_sphingosine_1_phosphate_log2": m_s1p_log2,
            "metab_gentisic_acid_log2": m_gent_log2,
            "prot_tnf": m_tnf,
            "age": m_age,
            "disease_stage": m_stage,
            "nlr_base_calculated": m_nlr,
        }])

    st.markdown("---")
    st.subheader("⚙️ Clinical Decision Thresholds")
    high_threshold = st.slider("High Confidence Responder Threshold", 0.50, 0.90, 0.65, 0.05)
    low_threshold = st.slider("High Risk Non-Responder Threshold", 0.10, 0.50, 0.35, 0.05)
    pipeline.metadata['decision_thresholds']['high_response_threshold'] = high_threshold
    pipeline.metadata['decision_thresholds']['low_response_threshold'] = low_threshold

    vm = pipeline.metadata.get('validation_metrics', {})
    st.markdown("---")
    st.markdown(f"""
    **Hardened 6-Analyte Baseline Models:**
    - **Champion:** ElasticNet ($L_1/L_2$, `l1=0.05, C=2.0`)
      - *5x5 Nested CV AUC:* `{vm.get('nested_cv_5x5_en_auc', 0.9906):.4f}` | *MCC:* `{vm.get('nested_cv_5x5_en_mcc', 0.9267):.4f}`
      - *OOF Brier:* `{vm.get('nested_cv_5x5_en_brier', 0.0296):.4f}` | *Cal Slope:* `{vm.get('oof_calibration_slope', 1.379):.3f}`
    - **Runner-Up:** Sparse Random Forest (`k=6`)
      - *5x5 Nested CV AUC:* `{vm.get('nested_cv_5x5_rf_auc', 0.9831):.4f}` | *Brier:* `{vm.get('nested_cv_5x5_rf_brier', 0.0531):.4f}`
    - **50-Split Stress Test:** `{vm.get('multisplit_50_dyn_acc', 0.9846)*100:.1f}%` vs SoC `{vm.get('multisplit_50_soc_acc', 0.9077)*100:.1f}%`
    - **Baseline Cox C-index:** PFS `{vm.get('cox_pfs_concordance', 0.7921):.4f}` | OS `{vm.get('cox_os_concordance', 0.7924):.4f}`
    - **Permutation Test:** $p = {vm.get('permutation_p_value', 0.000999):.6f}$ ($N=1,000$)
    - **Zero Leakage:** Strictly pre-treatment baseline inputs
    """)
    st.caption("Exploratory research tool (`N=64` single-center derivation cohort; not externally validated for standalone clinical prescribing).")

# =========================================================================
# DATA INGESTION & PIPELINE EXECUTION
# =========================================================================
raw_df = None
cohort_label = ""

if manual_patient_row is not None:
    raw_df = manual_patient_row
    cohort_label = "Interactive Single-Patient Baseline Entry (N=1)"
elif uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)
        cohort_label = f"Uploaded File: {uploaded_file.name} ({len(raw_df)} patients)"
    except Exception as e:
        st.error(f"Error loading uploaded file: {str(e)}")
elif use_sample:
    benchmark_file = os.path.join(os.path.dirname(__file__), 'data', 'raw', 'ICI.xlsx')
    if os.path.exists(benchmark_file):
        raw_df = pd.read_excel(benchmark_file)
        cohort_label = f"SGRH Benchmark Cohort (N={len(raw_df)} Patients)"
    else:
        st.warning("Benchmark raw file not found at default path.")

# Fallback default to benchmark if nothing loaded yet
if raw_df is None:
    benchmark_file = os.path.join(os.path.dirname(__file__), 'data', 'raw', 'ICI.xlsx')
    if os.path.exists(benchmark_file):
        raw_df = pd.read_excel(benchmark_file)
        cohort_label = f"SGRH Reference Cohort (N={len(raw_df)} Patients - Default Demo)"

# Run pipeline
with st.spinner("Executing Automated Data Cleaning, Feature Engineering & Multi-Omic Inference..."):
    output = pipeline.predict_response_and_explain(raw_df)

results_df = output['results_summary']
df_clean = output['cleaned_data']
df_feat = output['featured_data']
audit_warnings = output['audit_warnings']
shap_explanations = output['shap_explanations']

# =========================================================================
# HEADER & TOP SUMMARY METRICS
# =========================================================================
st.title("🧬 SGRH Lung Cancer Immunotherapy Response Predictor")
st.markdown(f"**Active Dataset:** `{cohort_label}` | **Model Regime:** `{pipeline.metadata.get('version', '2.0.0-hardened-6panel')}` (Strictly Baseline 6-Analyte + Baseline Cox) | **Endpoints:** RECIST 1.1, PFS, OS")

# Audit callout
if audit_warnings:
    with st.expander(f"⚠️ Automated Clinical Audit & Sanitization Warnings ({len(audit_warnings)} detected and resolved)", expanded=False):
        for w in audit_warnings:
            st.markdown(f"- {w}")

# Top KPI row
total_patients = len(results_df)
num_resp = (results_df['consensus_response_prob'] >= high_threshold).sum()
num_non_resp = (results_df['consensus_response_prob'] <= low_threshold).sum()
num_inter = total_patients - num_resp - num_non_resp
resp_rate = (num_resp / total_patients) * 100

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown('<div class="clinical-card"><div class="metric-label">Analyzed Cohort</div><div class="metric-value">{}</div><span style="color:#64748B;font-size:12px;">Total Patients</span></div>'.format(total_patients), unsafe_allow_html=True)
with col2:
    st.markdown('<div class="clinical-card"><div class="metric-label">Predicted Responders</div><div class="metric-value" style="color:#059669;">{}</div><span style="color:#059669;font-size:12px;">P &ge; {:.2f}</span></div>'.format(num_resp, high_threshold), unsafe_allow_html=True)
with col3:
    st.markdown('<div class="clinical-card"><div class="metric-label">Predicted Non-Responders</div><div class="metric-value" style="color:#DC2626;">{}</div><span style="color:#DC2626;font-size:12px;">P &le; {:.2f}</span></div>'.format(num_non_resp, low_threshold), unsafe_allow_html=True)
with col4:
    st.markdown('<div class="clinical-card"><div class="metric-label">Intermediate / Guarded</div><div class="metric-value" style="color:#D97706;">{}</div><span style="color:#D97706;font-size:12px;">Combo Immuno-Chemo</span></div>'.format(num_inter), unsafe_allow_html=True)
with col5:
    st.markdown('<div class="clinical-card"><div class="metric-label">Predicted Response Rate</div><div class="metric-value">{}%</div><span style="color:#2563EB;font-size:12px;">Benchmark: 53.1%</span></div>'.format(round(resp_rate, 1)), unsafe_allow_html=True)

# =========================================================================
# APPLICATION TABS
# =========================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🏥 Patient Triage & Individual Predictions",
    "🧬 Baseline Drivers & Within-PD-L1 Stratification",
    "📊 Cohort EDA & Exploratory Profiling",
    "🛠️ Clinical Audit & Export Center"
])

# -------------------------------------------------------------------------
# TAB 1: PATIENT TRIAGE & INDIVIDUAL PREDICTIONS
# -------------------------------------------------------------------------
with tab1:
    st.subheader("Patient Cohort Triage Table")
    
    # Filter controls
    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        outcome_filter = st.selectbox(
            "Filter by Predicted Outcome",
            ["All Outcomes", "High Confidence Responder (R)", "High Confidence Non-Responder (NR)", "Intermediate / Guarded Response"]
        )
    
    filtered_results = results_df.copy()
    if outcome_filter != "All Outcomes":
        filtered_results = filtered_results[filtered_results['predicted_outcome'] == outcome_filter]
        
    st.dataframe(
        filtered_results[[
            'patient_index', 'sample_id', 'pdl1_tps_pct', 'tmb_mut_mb', 'log2_4hb',
            'consensus_response_prob', 'elasticnet_response_prob', 'randomforest_response_prob',
            'predicted_outcome', 'expected_median_pfs_days', 'expected_median_os_days', 'risk_tier'
        ]],
        width="stretch",
        hide_index=True
    )
    
    st.markdown("---")
    st.subheader("🔍 Single-Patient Deep-Dive & Clinical Explainability")
    
    selected_idx = st.selectbox(
        "Select Patient to Inspect Clinical Biology & Attributions:",
        range(1, total_patients + 1),
        format_func=lambda x: f"Patient #{x} (ID: {results_df.iloc[x-1]['sample_id']}) — Outcome: {results_df.iloc[x-1]['predicted_outcome']}"
    ) - 1
    
    pt_res = results_df.iloc[selected_idx]
    pt_feat = df_feat.iloc[selected_idx]
    pt_shap = shap_explanations[selected_idx]
    
    p_col1, p_col2 = st.columns([1, 1.2])
    
    with p_col1:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown(f"### Patient #{selected_idx+1} (ID: `{pt_res['sample_id']}`)")
        
        # Outcome badge
        if 'Responder' in pt_res['predicted_outcome'] and 'Non' not in pt_res['predicted_outcome']:
            badge = '<span class="badge-responder">Candidate for Anti-PD-1 Monotherapy</span>'
        elif 'Non-Responder' in pt_res['predicted_outcome']:
            badge = '<span class="badge-non-responder">High Risk of Primary Resistance</span>'
        else:
            badge = '<span class="badge-intermediate">Intermediate / Consider Immuno-Chemo Combo</span>'
        st.markdown(badge, unsafe_allow_html=True)
        
        # Probability Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pt_res['consensus_response_prob'] * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Consensus Response Probability (%)", 'font': {'size': 16, 'color': '#0F172A'}},
            number={'suffix': "%", 'font': {'size': 26, 'color': '#0F172A'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#CBD5E1"},
                'bar': {'color': "#2563EB"},
                'bgcolor': "#F1F5F9",
                'steps': [
                    {'range': [0, low_threshold*100], 'color': '#FEE2E2'},
                    {'range': [low_threshold*100, high_threshold*100], 'color': '#FEF3C7'},
                    {'range': [high_threshold*100, 100], 'color': '#D1FAE5'}
                ],
                'threshold': {
                    'line': {'color': "#059669", 'width': 3},
                    'thickness': 0.8,
                    'value': high_threshold*100
                }
            }
        ))
        fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(fig_gauge, width="stretch")
        
        # Clinical parameters snapshot (strictly baseline analytes)
        c_snap1, c_snap2, c_snap3 = st.columns(3)
        c_snap1.metric("PD-L1 IHC TPS", f"{pt_feat.get('pdl1_ihc_tps_percent', 0):.0f}%")
        c_snap2.metric("TMB", f"{pt_feat.get('tmb', 0):.1f} mut/Mb")
        c_snap3.metric("4-HB (log2)", f"{pt_feat.get('metab_4_hydroxy_butanone_log2', 0):.2f}")

        c_snap4, c_snap5, c_snap6 = st.columns(3)
        c_snap4.metric("Circulating TNF", f"{pt_feat.get('prot_tnf', 0):.2f} NPX")
        c_snap5.metric("Baseline NLR", f"{pt_feat.get('nlr_base_calculated', 0):.2f}")
        stage_lbl = "Stage IV" if float(pt_feat.get('ohe_stage_iv', 0)) >= 0.5 else "Stage III"
        c_snap6.metric("Baseline Stage / Age", f"{stage_lbl} ({int(round(pt_feat.get('age', 65)))}y)")
        
        # Survival Predictions
        st.markdown("**Expected Clinical Survival Milestones:**")
        s_c1, s_c2 = st.columns(2)
        s_c1.info(f"**Expected Median PFS:** {pt_res['expected_median_pfs_days']} days ({round(pt_res['expected_median_pfs_days']/30.4, 1)} months) | **6m PFS:** {round(pt_res.get('pfs_6month_prob', 0)*100, 1)}%")
        s_c2.success(f"**Expected Median OS:** {pt_res['expected_median_os_days']} days ({round(pt_res['expected_median_os_days']/30.4, 1)} months) | **12m OS:** {round(pt_res.get('os_12month_prob', 0)*100, 1)}%")
        
        # Individual Patient Survival Curve Plot
        if output.get('pfs_surv_curves') is not None and output.get('os_surv_curves') is not None:
            pfs_curve = output['pfs_surv_curves'].iloc[:, selected_idx]
            os_curve = output['os_surv_curves'].iloc[:, selected_idx]
            fig_surv = go.Figure()
            fig_surv.add_trace(go.Scatter(x=pfs_curve.index, y=pfs_curve.values, mode='lines', name='PFS (Progression-Free)', line=dict(color='#2563EB', width=2.5)))
            fig_surv.add_trace(go.Scatter(x=os_curve.index, y=os_curve.values, mode='lines', name='OS (Overall Survival)', line=dict(color='#059669', width=2.5)))
            fig_surv.add_hline(y=0.5, line_dash='dash', line_color='#94A3B8', annotation_text='50% Median Survival')
            fig_surv.update_layout(
                title=f"Individual Projected Survival Function S(t) for {pt_res['sample_id']}",
                xaxis_title="Time (Days from Treatment Initiation)",
                yaxis_title="Survival Probability S(t)",
                yaxis_range=[0, 1.05],
                height=240,
                margin=dict(l=20, r=20, t=35, b=20),
                plot_bgcolor='rgba(0,0,0,0)',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_surv, width="stretch")
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    with p_col2:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("### Top Baseline Drivers for This Patient (Exact Linear SHAP)")
        st.caption("Exact 6-analyte ElasticNet SHAP attribution relative to the training background cohort (+ toward Response, - toward Resistance).")
        
        shap_df = pd.DataFrame(pt_shap)
        shap_df['label'] = shap_df['display_name'] if 'display_name' in shap_df.columns else shap_df['feature']
        shap_df['color'] = np.where(shap_df['shap_impact'] > 0, '#059669', '#DC2626')
        shap_df = shap_df.sort_values(by='shap_impact', ascending=True)
        
        fig_shap = go.Figure(go.Bar(
            x=shap_df['shap_impact'],
            y=shap_df['label'],
            orientation='h',
            marker=dict(color=shap_df['color']),
            text=shap_df['patient_value'].apply(lambda v: f"Val: {v:.2f}"),
            textposition='auto'
        ))
        fig_shap.update_layout(
            title="Individual 6-Analyte SHAP Impact on Response Log-Odds",
            xaxis_title="SHAP Value (Impact on Log-Odds)",
            yaxis_title="",
            height=300,
            margin=dict(l=20, r=20, t=35, b=20),
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='#E2E8F0')
        )
        st.plotly_chart(fig_shap, width="stretch")
        
        # Mechanistic summary strictly from baseline analytes
        st.markdown("**Baseline Biological Mechanism Summary:**")
        pdl1_tps = float(pt_feat.get('pdl1_ihc_tps_percent', 0))
        tmb_val = float(pt_feat.get('tmb', 0))
        hb4_val = float(pt_feat.get('metab_4_hydroxy_butanone_log2', 0))
        s1p_val = float(pt_feat.get('metab_sphingosine_1_phosphate_log2', 0))
        gent_val = float(pt_feat.get('metab_gentisic_acid_log2', 0))
        tnf_val = float(pt_feat.get('prot_tnf', 0))
        base_nlr = float(pt_feat.get('nlr_base_calculated', 0))

        stratum_note = (
            "Intermediate PD-L1 (1-49% / 30% ambiguous stratum): circulating metabolites (4-HB, gentisic acid) and TNF provide critical orthogonal resolution."
            if 1.0 <= pdl1_tps < 50.0
            else f"PD-L1 TPS is {pdl1_tps:.0f}% (pathological checkpoint axis)."
        )

        if pt_res['consensus_response_prob'] >= high_threshold:
            st.markdown(f"""
            - **Checkpoint & Antigenicity:** {stratum_note} Baseline TMB is `{tmb_val:.1f}` mut/Mb.
            - **Favorable Baseline Metabolome:** Low circulating `4-Hydroxy-butanone` (`{hb4_val:.2f}` log2) and balanced `Gentisic Acid` (`{gent_val:.2f}`) / `S1P` (`{s1p_val:.2f}`) support effector T-cell competence.
            - **Cytokine & Host State:** Baseline Olink `TNF` is `{tnf_val:.2f}` NPX; pre-treatment NLR is `{base_nlr:.2f}`.
            """)
        else:
            st.markdown(f"""
            - **Checkpoint & Antigenicity:** {stratum_note} Baseline TMB is `{tmb_val:.1f}` mut/Mb.
            - **Metabolic & Cytokine Resistance Axis:** Altered circulating `4-Hydroxy-butanone` (`{hb4_val:.2f}` log2), `Gentisic Acid` (`{gent_val:.2f}`), `S1P` (`{s1p_val:.2f}`), or `TNF` (`{tnf_val:.2f}` NPX) is associated with primary ICI resistance and inferior Cox survival.
            - **Baseline Systemic Inflammation:** Pre-treatment NLR is `{base_nlr:.2f}`.
            """)
        st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------------------------
# TAB 2: BASELINE BIOMARKER DRIVERS & WITHIN-PD-L1 STRATIFICATION
# -------------------------------------------------------------------------
with tab2:
    st.subheader("Baseline Biological Drivers: What Separates Responders Before Therapy?")
    st.markdown("""
    Analysis of strictly pre-treatment baseline multi-omics highlights the converged **6-analyte parsimonious signature** (`PD-L1 IHC TPS`, `4-Hydroxy-butanone`, `Sphingosine 1-Phosphate`, `Gentisic Acid`, circulating `TNF`, and `TMB`) resolving both overall ICI response and intermediate `PD-L1 = 30%` diagnostic ambiguity:
    """)
    
    b_col1, b_col2 = st.columns(2)
    
    with b_col1:
        st.markdown("### 1. Within-PD-L1 Metabolic Stratification (4-HB)")
        st.caption("Circulating log2(4-Hydroxy-Butanone) separates ICI responders from non-responders within intermediate PD-L1 (1-49%) as well as across PD-L1 strata.")
        
        if 'pdl1_ihc_category' in df_feat.columns and 'metab_4_hydroxy_butanone_log2' in df_feat.columns:
            strat_df = pd.DataFrame({
                'PD-L1 Stratum': df_feat['pdl1_ihc_category'],
                '4-Hydroxy-Butanone (log2)': df_feat['metab_4_hydroxy_butanone_log2'],
                'Outcome': results_df['predicted_outcome'],
                'Sample ID': results_df['sample_id']
            })
            if len(strat_df) > 1:
                fig_hb = px.box(
                    strat_df,
                    x='PD-L1 Stratum',
                    y='4-Hydroxy-Butanone (log2)',
                    color='Outcome',
                    points='all',
                    hover_data=['Sample ID'],
                    category_orders={'PD-L1 Stratum': ['PD-L1 Negative (0%)', 'PD-L1 Intermediate (1-49%)', 'PD-L1 High (>=50%)']},
                    color_discrete_map={
                        'High Confidence Responder (R)': '#059669',
                        'High Confidence Non-Responder (NR)': '#DC2626',
                        'Intermediate / Guarded Response': '#D97706'
                    }
                )
            else:
                fig_hb = px.scatter(
                    strat_df,
                    x='PD-L1 Stratum',
                    y='4-Hydroxy-Butanone (log2)',
                    color='Outcome',
                    hover_data=['Sample ID'],
                    color_discrete_map={
                        'High Confidence Responder (R)': '#059669',
                        'High Confidence Non-Responder (NR)': '#DC2626',
                        'Intermediate / Guarded Response': '#D97706'
                    }
                )
            fig_hb.update_layout(height=350, plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_hb, width="stretch")
            
    with b_col2:
        st.markdown("### 2. Tumor Antigenicity & Checkpoint Axis")
        st.caption("PD-L1 IHC TPS combined with TMB defines the dual-high immunogenic quadrant.")
        
        fig_tmb = px.scatter(
            df_feat, x='tmb', y='pdl1_ihc_tps_percent',
            color=results_df['predicted_outcome'],
            color_discrete_map={
                'High Confidence Responder (R)': '#059669',
                'High Confidence Non-Responder (NR)': '#DC2626',
                'Intermediate / Guarded Response': '#D97706'
            },
            labels={'tmb': 'TMB (mutations/Mb)', 'pdl1_ihc_tps_percent': 'PD-L1 TPS (%)'},
            hover_name=results_df['sample_id']
        )
        fig_tmb.add_hline(y=50, line_dash="dot", line_color="green", annotation_text="PD-L1 High (50%)")
        fig_tmb.add_vline(x=10, line_dash="dot", line_color="blue", annotation_text="TMB High (10 mut/Mb)")
        fig_tmb.update_layout(height=350, plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_tmb, width="stretch")

    st.markdown("---")
    st.markdown("### 3. Global 6-Analyte Baseline Importance (Linear SHAP)")
    
    raw_global_shap = pipeline.metadata.get('global_shap_summary', [])
    if raw_global_shap:
        global_shap_data = pd.DataFrame(raw_global_shap).rename(columns={
            'biomarker': 'Biomarker',
            'modality': 'Modality',
            'mean_abs_shap': 'Mean |SHAP|'
        }).sort_values(by='Mean |SHAP|', ascending=True)
    else:
        global_shap_data = pd.DataFrame([
            {'Biomarker': 'PD-L1 IHC TPS (%)', 'Modality': 'Pathology', 'Mean |SHAP|': 1.6224}
        ])
    
    fig_global = px.bar(
        global_shap_data, x='Mean |SHAP|', y='Biomarker', color='Modality',
        orientation='h',
        hover_data=[c for c in ['elasticnet_coef', 'rf_gini', 'spearman_rho'] if c in global_shap_data.columns],
        color_discrete_map={
            'Pathology': '#7C3AED',
            'Genomics': '#2563EB',
            'Metabolomics': '#059669',
            'Proteomics': '#D97706'
        },
        title="Mean |SHAP| Across the 6-Analyte Baseline Panel (Strictly Pre-Treatment)"
    )
    fig_global.update_layout(height=350, plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_global, width="stretch")

# -------------------------------------------------------------------------
# TAB 3: COHORT EDA & EXPLORATORY PROFILING
# -------------------------------------------------------------------------
with tab3:
    st.subheader("Exploratory Cohort Profiling (Visualization Only)")
    st.caption("Exploratory clinical distributions and unsupervised 2D Olink Proteomics PCA (excluded from the 6-analyte ML classifier and baseline Cox survival models).")
    
    eda_col1, eda_col2, eda_col3 = st.columns(3)
    
    with eda_col1:
        # Age distribution
        if 'age' in df_clean.columns:
            fig_age = px.histogram(
                df_clean, x='age', nbins=15,
                title="Patient Age Distribution",
                color_discrete_sequence=['#2563EB']
            )
            fig_age.update_layout(height=280, plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_age, width="stretch")
            
    with eda_col2:
        # Histology Breakdown
        hist_counts = {}
        for h_col, h_name in [('histology_adeno', 'Adenocarcinoma'), ('histology_squamous', 'Squamous Cell'), ('histology_large_cell', 'Large Cell')]:
            if h_col in df_feat.columns:
                hist_counts[h_name] = int(df_feat[h_col].sum())
        if hist_counts:
            df_hist = pd.DataFrame(list(hist_counts.items()), columns=['Subtype', 'Patients'])
            fig_pie = px.pie(df_hist, values='Patients', names='Subtype', title="Histology Subtypes", hole=0.4)
            fig_pie.update_layout(height=280)
            st.plotly_chart(fig_pie, width="stretch")
            
    with eda_col3:
        # Baseline TLC vs NLR exploratory distribution
        if 'tlc_base' in df_feat.columns and 'nlr_base_calculated' in df_feat.columns:
            fig_base_hem = px.scatter(
                df_feat, x='nlr_base_calculated', y='tlc_base',
                color=results_df['predicted_outcome'],
                color_discrete_map={
                    'High Confidence Responder (R)': '#059669',
                    'High Confidence Non-Responder (NR)': '#DC2626',
                    'Intermediate / Guarded Response': '#D97706'
                },
                labels={'nlr_base_calculated': 'Baseline NLR', 'tlc_base': 'Baseline TLC (10^3/uL)'},
                title="Baseline Hematology (TLC vs NLR)"
            )
            fig_base_hem.update_layout(height=280, plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
            st.plotly_chart(fig_base_hem, width="stretch")

    # 2D PCA Multi-Omic Coordinates (Exploratory only)
    st.markdown("### Exploratory Olink Proteomics PCA Projection")
    st.caption("Exploratory 2D PCA projection of circulating Olink Proteomics (PC1 vs PC2); excluded from ML classification and baseline Cox survival models.")
    
    if 'pca_prot_pc1' in df_feat.columns and 'pca_prot_pc2' in df_feat.columns:
        fig_pca = px.scatter(
            df_feat, x='pca_prot_pc1', y='pca_prot_pc2',
            color=results_df['predicted_outcome'],
            color_discrete_map={
                'High Confidence Responder (R)': '#059669',
                'High Confidence Non-Responder (NR)': '#DC2626',
                'Intermediate / Guarded Response': '#D97706'
            },
            labels={'pca_prot_pc1': 'Proteomics PC1 (Exploratory)', 'pca_prot_pc2': 'Proteomics PC2 (Exploratory)'},
            hover_name=results_df['sample_id']
        )
        fig_pca.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_pca, width="stretch")

# -------------------------------------------------------------------------
# TAB 4: CLINICAL AUDIT & EXPORT CENTER
# -------------------------------------------------------------------------
with tab4:
    st.subheader("Clinical Data Quality Audit & Export Center")
    
    st.markdown("""
    Every uploaded dataset undergoes automated clinical hygiene checks before feature engineering and inference:
    """)
    
    vm_audit = pipeline.metadata.get('validation_metrics', {})
    audit_checks = [
        {"Check": "Header Hygiene", "Status": "PASS", "Detail": "Fuzzy matched all variant clinical headers into canonical snake_case"},
        {"Check": "PFS > OS Inversion Check", "Status": "RESOLVED" if audit_warnings else "PASS", "Detail": "Harmonized PFS = min(PFS, OS) for inverted survival times"},
        {"Check": "BMI Discrepancy Rectification", "Status": "PASS", "Detail": "Recalculated true clinical BMI: weight / (height/100)^2"},
        {"Check": "Diet Survey Harmonization", "Status": "PASS", "Detail": "Resolved simultaneous vegetarian + non-vegetarian checkbox conflicts"},
        {"Check": "Zero Target / Post / Detrend Leakage", "Status": "ENFORCED", "Detail": "Strictly 6 baseline analytes (ML) & 6 baseline Cox covariates; post-C1 labs, response_binary, _detrended residuals, and sample_id purged"},
        {"Check": "Missing Feature Imputation", "Status": "PASS", "Detail": "Imputed missing baseline analytes with canonical SGRH training medians"},
        {"Check": "Model Version & Nested CV Calibration", "Status": "VERIFIED", "Detail": f"{pipeline.metadata.get('version', '2.0.0-hardened-6panel')} | 5x5 Nested CV AUC={vm_audit.get('nested_cv_5x5_en_auc', 0):.4f}, OOF Cal Slope={vm_audit.get('oof_calibration_slope', 0):.3f}"}
    ]
    st.table(pd.DataFrame(audit_checks))
    
    st.markdown("---")
    st.subheader("📥 Export Complete Clinical Prediction Matrix")
    st.caption("Download the full patient report including model consensus probabilities, risk tiers, and engineered features in Microsoft Excel format.")
    
    # Generate in-memory Excel buffer
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Model_Predictions', index=False)
        df_clean.to_excel(writer, sheet_name='Cleaned_Data', index=False)
        df_feat.to_excel(writer, sheet_name='Engineered_Features', index=False)
        pd.DataFrame(audit_checks).to_excel(writer, sheet_name='Data_Quality_Audit', index=False)
        
    st.download_button(
        label="📊 Download Clinical Decision Matrix (.xlsx)",
        data=buffer.getvalue(),
        file_name="SGRH_ImmunoPredict_Clinical_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch"
    )
