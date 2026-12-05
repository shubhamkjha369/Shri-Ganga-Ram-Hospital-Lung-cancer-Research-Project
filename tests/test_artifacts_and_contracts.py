import json
import os
import pandas as pd


def test_model_metadata_strict_6panel_contract(project_root, pipeline):
    meta = pipeline.metadata
    assert meta["version"] == "2.0.0-hardened-6panel"
    expected_features = [
        "pdl1_ihc_tps_percent",
        "metab_4_hydroxy_butanone_log2",
        "metab_sphingosine_1_phosphate_log2",
        "metab_gentisic_acid_log2",
        "prot_tnf",
        "tmb",
    ]
    assert meta["feature_names"] == expected_features
    assert len(pipeline.feature_names) == 6
    assert pipeline.model_en.coef_.shape == (1, 6)
    assert pipeline.model_rf.n_features_in_ == 6
    assert pipeline.scaler.n_features_in_ == 6
    assert pipeline.shap_background.shape[1] == 6


def test_cox_models_are_strictly_baseline_only(pipeline):
    expected_cox = [
        "metab_4_hydroxy_butanone_log2",
        "pdl1_ihc_tps_percent",
        "tmb",
        "ohe_stage_iv",
        "age",
        "nlr_base_calculated",
    ]
    assert pipeline.cox_vars == expected_cox
    for cph in (pipeline.cph_pfs, pipeline.cph_os):
        fitted_vars = list(cph.params_.index)
        assert fitted_vars == expected_cox
        for forbidden in ("response_binary", "nlr_ratio_change", "nlr_delta"):
            assert forbidden not in fitted_vars
        assert not any(v.endswith("_detrended") or v.endswith("_post") for v in fitted_vars)


def test_stale_detrended_metab_pca_not_on_disk(project_root):
    assert not os.path.exists(os.path.join(project_root, "models", "pca_metab.joblib"))


def test_validation_metrics_match_benchmark_csvs(project_root, pipeline):
    vm = pipeline.metadata["validation_metrics"]
    nested = pd.read_csv(os.path.join(project_root, "models", "sparse_assay_nested_cv.csv"))
    dca = pd.read_csv(os.path.join(project_root, "models", "sparse_assay_calibration_dca.csv"))
    multi = pd.read_csv(os.path.join(project_root, "models", "sparse_assay_multisplit_50.csv"))

    en_nested_auc = float(nested.loc[nested["classifier"].str.contains("ElasticNet"), "nested_auc_mean"].iloc[0])
    en_cal = float(dca.loc[dca["model"] == "Dynamic_Nested_EN", "cal_slope"].iloc[0])
    dyn_acc = float(multi.loc[multi["model"] == "Dynamic_3Stage_EN", "acc_mean"].iloc[0])

    assert abs(vm["nested_cv_5x5_en_auc"] - round(en_nested_auc, 4)) < 1e-4
    assert abs(vm["oof_calibration_slope"] - round(en_cal, 3)) < 1e-3
    assert abs(vm["multisplit_50_dyn_acc"] - round(dyn_acc, 4)) < 1e-4
    assert abs(vm["cox_pfs_concordance"] - round(float(pipeline.cph_pfs.concordance_index_), 4)) < 1e-4
    assert abs(vm["cox_os_concordance"] - round(float(pipeline.cph_os.concordance_index_), 4)) < 1e-4
