import numpy as np
import pandas as pd


def test_messy_clinical_strings_parsing(pipeline):
    """Test messy strings like '<1%', 'High (>10)', '10,500', '1`', 'F '."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "MESSY_01",
                "sex": "F ",
                "non-veg.": "1`",
                "Veg.": 1,
                "DISEASE STAGE ": " stage iv ",
                "pdl1_ihc_tps_percent": "<1%",
                "tmb": "High (>10)",
                "total_leucocytes_count": "10,500",
                "metab_4_hydroxy_butanone_raw": "197,278",
                "metab_sphingosine_1_phosphate_raw": "45000",
                "metab_gentisic_acid_raw": "2500000",
                "prot_tnf": "3.50",
            }
        ]
    )
    out = pipeline.predict_response_and_explain(df)
    res = out["results_summary"].iloc[0]
    feat = out["featured_data"].iloc[0]
    assert int(feat["ohe_stage_iv"]) == 1
    assert float(res["pdl1_tps_pct"]) == 1.0
    # Critically verifies TMB 'High (>10)' parses 10.0 instead of silently falling back to median!
    assert abs(float(res["tmb_mut_mb"]) - 10.0) < 1e-6, f"Expected 10.0 from 'High (>10)', got {res['tmb_mut_mb']}"


def test_nan_log2_column_with_valid_raw_metabolite(pipeline, sample_patient_df):
    """If both _log2 and _raw exist and _log2 has NaN, compute log2(raw) instead of imputing median."""
    df = sample_patient_df.copy()
    df["metab_4_hydroxy_butanone_log2"] = np.nan
    df["metab_4_hydroxy_butanone_raw"] = 2.0 ** 19.0
    out = pipeline.predict_response_and_explain(df)
    val = float(out["results_summary"]["log2_4hb"].iloc[0])
    assert abs(val - 19.0) < 0.01, f"Expected ~19.0 computed from _raw when _log2 is NaN, got {val}"


def test_raw_metabolite_zero_and_negative_safety(pipeline, sample_patient_df):
    df = sample_patient_df.drop(columns=["metab_4_hydroxy_butanone_log2"]).copy()
    df["metab_4_hydroxy_butanone_raw"] = 0.0
    df2 = df.copy()
    df2["metab_4_hydroxy_butanone_raw"] = -50.0
    for d in (df, df2):
        out = pipeline.predict_response_and_explain(d)
        assert np.all(np.isfinite(out["modeling_matrix"].values))
        assert float(out["results_summary"]["log2_4hb"].iloc[0]) == 0.0


def test_extreme_nlr_zero_division_and_cox_stability(pipeline, sample_patient_df):
    """Zero, negative, or near-zero lymphocytes must not cause Cox exp(beta*NLR) overflow/NaN."""
    df = sample_patient_df.drop(columns=["nlr_base_calculated"]).copy()
    for lymp in (0.0, 0.0001, -5.0):
        d = df.copy()
        d["neutrophils_base"] = 85.0
        d["lymphocytes_pct_base"] = lymp
        out = pipeline.predict_response_and_explain(d)
        pfs = float(out["results_summary"]["expected_median_pfs_days"].iloc[0])
        os_d = float(out["results_summary"]["expected_median_os_days"].iloc[0])
        assert np.isfinite(pfs) and pfs > 0
        assert np.isfinite(os_d) and os_d > 0
        assert np.all(np.isfinite(out["pfs_surv_curves"].values))


def test_extreme_outliers_clipped_cleanly(pipeline):
    df = pd.DataFrame(
        [
            {
                "sample_id": "OUTLIER_PT",
                "age": 999,
                "height_cm": 5,
                "weight_kg": 1000,
                "pdl1_ihc_tps_percent": 9999,
                "tmb": -20,
                "metab_4_hydroxy_butanone_log2": 250.0,
                "prot_tnf": 500.0,
            }
        ]
    )
    out = pipeline.predict_response_and_explain(df)
    res = out["results_summary"].iloc[0]
    assert 0.0 <= float(res["pdl1_tps_pct"]) <= 100.0
    assert float(res["tmb_mut_mb"]) >= 0.0
    assert np.isfinite(float(res["consensus_response_prob"]))
    assert np.isfinite(float(res["expected_median_pfs_days"]))


def test_olink_pdl1_pdl2_header_disambiguation(pipeline, sample_patient_df):
    """Olink 'PD-L1' and 'PD-L2' must NOT collide with tumor 'PDL-1 EXPRESSION '."""
    df = sample_patient_df.drop(columns=["pdl1_ihc_tps_percent"]).copy()
    df["PDL-1 EXPRESSION "] = 60
    df["PD-L1"] = 4.5
    df["PD-L2"] = 2.1
    out = pipeline.predict_response_and_explain(df)
    assert float(out["results_summary"]["pdl1_tps_pct"].iloc[0]) == 60.0
    assert "prot_pdl1_olink" in out["featured_data"].columns
    assert "prot_pdl2_olink" in out["featured_data"].columns


def test_empty_dataframe_graceful_handling(pipeline, raw_cohort_df):
    empty_df = raw_cohort_df.iloc[:0].copy()
    out = pipeline.predict_response_and_explain(empty_df)
    assert len(out["results_summary"]) == 0
    assert out["shap_explanations"] == []
