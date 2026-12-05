import os
import sys
import pandas as pd
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pipeline import ClinicalPipeline


@pytest.fixture(scope="session")
def project_root() -> str:
    return ROOT_DIR


@pytest.fixture(scope="session")
def pipeline() -> ClinicalPipeline:
    return ClinicalPipeline()


@pytest.fixture(scope="session")
def raw_cohort_df(project_root: str) -> pd.DataFrame:
    return pd.read_excel(os.path.join(project_root, "data", "raw", "ICI.xlsx"))


@pytest.fixture
def sample_patient_df() -> pd.DataFrame:
    """Valid strictly baseline single-patient (N=1) fixture."""
    return pd.DataFrame(
        [
            {
                "sample_id": "SYNTH_PT_001",
                "pdl1_ihc_tps_percent": 30,
                "tmb": 12.5,
                "metab_4_hydroxy_butanone_log2": 15.1,
                "metab_sphingosine_1_phosphate_log2": 14.2,
                "metab_gentisic_acid_log2": 19.5,
                "prot_tnf": 3.0,
                "age": 64,
                "disease_stage": "Stage III",
                "nlr_base_calculated": 1.85,
            }
        ]
    )
