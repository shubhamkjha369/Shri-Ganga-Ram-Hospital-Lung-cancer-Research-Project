from streamlit.testing.v1 import AppTest


def test_streamlit_app_cohort_and_manual_n1_modes():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    assert len(at.metric) >= 6

    # Switch to Single Patient Baseline Entry (N=1) and trigger re-run
    at.radio[0].set_value("Single Patient Baseline Entry (N=1)").run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    assert len(at.metric) >= 6
