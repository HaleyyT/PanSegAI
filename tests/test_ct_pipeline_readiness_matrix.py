"""Regression tests for the SCRUM-87 CT readiness-matrix contract."""

from pathlib import Path

from scripts.validate_ct_pipeline_readiness_matrix import (
    COHORT_NAMES,
    MATRIX_PATH,
    _matrix_rows,
    validate_matrix,
)


# ---------------------------------------------------------------------------
# SCRUM-87: keep governance claims structurally safe and evidence-linked
# ---------------------------------------------------------------------------
def test_ct_readiness_matrix_passes_its_validation_contract():
    """The committed matrix has all required cohorts and no structural errors."""
    assert validate_matrix() == []


def test_matrix_contains_each_intended_ct_cohort_exactly_once():
    """The report must stay a three-cohort view rather than becoming a ticket dump."""
    rows = _matrix_rows(Path(MATRIX_PATH).read_text(encoding="utf-8"))
    names = [row[0].replace("**", "").strip() for row in rows]
    assert names == list(COHORT_NAMES)
