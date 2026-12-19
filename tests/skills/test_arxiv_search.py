import runpy
from pathlib import Path

import pytest


@pytest.fixture
def build_query():
    script = Path(__file__).resolve().parents[2] / "skills/public/systematic-literature-review/scripts/arxiv_search.py"
    return runpy.run_path(str(script))["_build_search_query"]


@pytest.mark.parametrize("start,end", [("2026-02-29", None), (None, "20261301"), ("20261202", "2026-12-01"), ("2026-1-01", None)])
def test_invalid_submission_dates(build_query, start, end):
    with pytest.raises(ValueError):
        build_query("agent", None, start, end)


def test_inclusive_submission_dates(build_query):
    assert build_query("agent", None, "2024-02-29", "20240229") == "all:agent AND submittedDate:[202402290000 TO 202402292359]"
    assert build_query("agent", None, None, "20240229").endswith("[199101010000 TO 202402292359]")
