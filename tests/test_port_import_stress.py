import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    result = subprocess.run(
        [sys.executable, "-m", "reports.port_import_stress"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def test_matched_cost_and_service(report):
    assert "25.47% from 429,279.75" in report
    assert "from 30.30 to 38.02 model units" in report
    assert "| Nominal | 2 | 31.51 | 19.31 | 0.00 | 6.51 |" in report
    assert "| Polyhedral robust | 3 | 48.35 | 22.75 | 0.00 | 0.00 |" in report
    assert "demand grows by 3.99%" in report


@pytest.mark.parametrize("entrypoint", ["app.py", "streamlit_app.py"])
def test_reader_sees_report_on_return(entrypoint, report):
    app = AppTest.from_file(str(ROOT / entrypoint), default_timeout=30)
    for _ in range(2):
        app.run()
        assert not app.exception
        assert report in [item.value for item in app.markdown]
