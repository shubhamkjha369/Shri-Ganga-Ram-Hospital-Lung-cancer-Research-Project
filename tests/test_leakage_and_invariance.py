import numpy as np
import pandas as pd


def test_poisoned_leakage_columns_have_zero_effect(pipeline, sample_patient_df):
    clean_out = pipeline.predict_response_and_explain(sample_patient_df.copy())

    poisoned = sample_patient_df.copy()
    poisoned["sample_id"] = 999999
    poisoned["response_binary"] = 0
    poisoned["response_label"] = "NR"
    poisoned["nlr_ratio_change"] = 9999.0
    poisoned["neutrophils_post"] = 99.0
    poisoned["lymphocytes_pct_post"] = 0.01
    poisoned["metab_4_hydroxy_butanone_detrended"] = -999999.0
    poisoned["metab_sphingosine_1_phosphate_detrended"] = 999999.0
    poisoned["pfs_days_raw"] = 1
    poisoned["os_days_raw"] = 1
    poisoned["death_event"] = 1

    poisoned_out = pipeline.predict_response_and_explain(poisoned)

    pd.testing.assert_frame_equal(clean_out["modeling_matrix"], poisoned_out["modeling_matrix"])
    for col in (
        "elasticnet_response_prob",
        "randomforest_response_prob",
        "consensus_response_prob",
        "expected_median_pfs_days",
        "expected_median_os_days",
        "pfs_6month_prob",
        "os_12month_prob",
    ):
        np.testing.assert_allclose(
            clean_out["results_summary"][col].values,
            poisoned_out["results_summary"][col].values,
            atol=1e-9,
        )
    np.testing.assert_allclose(clean_out["shap_values"], poisoned_out["shap_values"], atol=1e-9)


def test_single_patient_vs_batch_invariance(pipeline, raw_cohort_df):
    batch_out = pipeline.predict_response_and_explain(raw_cohort_df.copy())
    # Test isolated N=1 inference across representative NR, intermediate, and R patients
    for idx in (0, 25, 31, 63):
        single_out = pipeline.predict_response_and_explain(raw_cohort_df.iloc[[idx]].copy())
        for col in (
            "elasticnet_response_prob",
            "randomforest_response_prob",
            "consensus_response_prob",
            "expected_median_pfs_days",
            "expected_median_os_days",
        ):
            val_batch = float(batch_out["results_summary"][col].iloc[idx])
            val_single = float(single_out["results_summary"][col].iloc[0])
            assert abs(val_batch - val_single) < 1e-6, f"Batch leakage at row {idx}, col {col}: {val_batch} != {val_single}"
        np.testing.assert_allclose(batch_out["shap_values"][idx], single_out["shap_values"][0], atol=1e-6)


def test_row_permutation_invariance(pipeline, raw_cohort_df):
    orig = pipeline.predict_response_and_explain(raw_cohort_df.copy())
    shuffled_df = raw_cohort_df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    shuf = pipeline.predict_response_and_explain(shuffled_df)

    m_orig = orig["results_summary"].set_index("sample_id").sort_index()
    m_shuf = shuf["results_summary"].set_index("sample_id").sort_index()

    for col in ("elasticnet_response_prob", "randomforest_response_prob", "expected_median_pfs_days", "expected_median_os_days"):
        np.testing.assert_allclose(m_orig[col].values, m_shuf[col].values, atol=1e-6)


def test_non_standard_and_duplicate_indices(pipeline, sample_patient_df):
    two_rows = pd.concat([sample_patient_df, sample_patient_df], ignore_index=True)
    two_rows.loc[1, "pdl1_ihc_tps_percent"] = 60
    two_rows.index = ["PT_ALPHA", "PT_ALPHA"]  # deliberate duplicate string index
    out = pipeline.predict_response_and_explain(two_rows)
    assert len(out["results_summary"]) == 2
    assert len(out["shap_explanations"]) == 2
    assert out["results_summary"]["pdl1_tps_pct"].tolist() == [30.0, 60.0]
