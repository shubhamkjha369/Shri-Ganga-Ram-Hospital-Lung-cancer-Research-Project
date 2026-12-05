import numpy as np
import pandas as pd
import shap


def test_exact_linear_shap_additivity(pipeline, raw_cohort_df):
    out = pipeline.predict_response_and_explain(raw_cohort_df.copy())
    X_sc, _ = pipeline.build_model_matrix(out["featured_data"])
    explainer = shap.LinearExplainer(pipeline.model_en, pipeline.shap_background)
    expected_val = float(np.atleast_1d(explainer.expected_value)[0])
    logits = pipeline.model_en.decision_function(X_sc)
    reconstructed = expected_val + out["shap_values"].sum(axis=1)
    np.testing.assert_allclose(reconstructed, logits, atol=1e-4)


def test_directional_monotonicity_of_all_6_analytes(pipeline, sample_patient_df):
    signs = {
        "pdl1_ihc_tps_percent": +1,
        "tmb": +1,
        "metab_4_hydroxy_butanone_log2": -1,
        "metab_sphingosine_1_phosphate_log2": -1,
        "metab_gentisic_acid_log2": -1,
        "prot_tnf": -1,
    }
    base_prob = float(pipeline.predict_response_and_explain(sample_patient_df)["results_summary"]["elasticnet_response_prob"].iloc[0])
    for feat, sign in signs.items():
        up = sample_patient_df.copy()
        dn = sample_patient_df.copy()
        step = 10.0 if feat in ("pdl1_ihc_tps_percent", "tmb") else 1.5
        up[feat] = float(up[feat].iloc[0]) + step
        dn[feat] = max(0.0, float(dn[feat].iloc[0]) - step)
        p_up = float(pipeline.predict_response_and_explain(up)["results_summary"]["elasticnet_response_prob"].iloc[0])
        p_dn = float(pipeline.predict_response_and_explain(dn)["results_summary"]["elasticnet_response_prob"].iloc[0])
        if sign > 0:
            assert p_up >= p_dn, f"{feat} should increase EN response prob: {p_up} < {p_dn}"
        else:
            assert p_up <= p_dn, f"{feat} should decrease EN response prob: {p_up} > {p_dn}"
    assert 0.0 <= base_prob <= 1.0


def test_cox_survival_curve_axioms_and_risk_direction(pipeline, sample_patient_df):
    low_4hb = sample_patient_df.copy()
    high_4hb = sample_patient_df.copy()
    low_4hb["metab_4_hydroxy_butanone_log2"] = 14.5
    high_4hb["metab_4_hydroxy_butanone_log2"] = 18.0

    stage3 = sample_patient_df.copy()
    stage4 = sample_patient_df.copy()
    stage3["disease_stage"] = "Stage III"
    stage4["disease_stage"] = "Stage IV"

    out_low = pipeline.predict_response_and_explain(low_4hb)
    out_high = pipeline.predict_response_and_explain(high_4hb)
    out_s3 = pipeline.predict_response_and_explain(stage3)
    out_s4 = pipeline.predict_response_and_explain(stage4)

    for key in ("pfs_surv_curves", "os_surv_curves"):
        for o in (out_low, out_high):
            s = o[key].iloc[:, 0].values
            assert np.all(np.isfinite(s))
            assert np.all((s >= 0.0) & (s <= 1.0))
            assert np.all(np.diff(s) <= 1e-12), f"{key} must be monotonically non-increasing"

    assert float(out_high["results_summary"]["expected_median_pfs_days"].iloc[0]) <= float(
        out_low["results_summary"]["expected_median_pfs_days"].iloc[0]
    )
    assert float(out_high["results_summary"]["os_12month_prob"].iloc[0]) <= float(
        out_low["results_summary"]["os_12month_prob"].iloc[0]
    )
    assert float(out_s4["results_summary"]["os_12month_prob"].iloc[0]) <= float(
        out_s3["results_summary"]["os_12month_prob"].iloc[0]
    )


def test_raw_cohort_audit_warnings_and_separation(pipeline, raw_cohort_df):
    out = pipeline.predict_response_and_explain(raw_cohort_df.copy())
    res = out["results_summary"]
    assert len(res) == 64
    assert any("PFS > OS" in w and "4" in w for w in out["audit_warnings"])

    y_true = (raw_cohort_df.iloc[:, 1].astype(str).str.strip() == "R").astype(int).values
    y_pred = (res["consensus_response_prob"].values >= 0.5).astype(int)
    acc = (y_true == y_pred).mean()
    assert acc >= 0.95
