"""SCRUM-97 tests for formal-evidence provenance and deviation controls."""
from __future__ import annotations

import csv
from pathlib import Path

from pansegai.experiments.run_registry import (
    FORMAL_REQUIRED_FIELDS,
    REGISTRY_FIELDS,
    validate_deviation_log,
    validate_run_registry,
)


# ---------------------------------------------------------------------------
# SCRUM-97: helpers model a complete formal development-only OOF evidence row
# ---------------------------------------------------------------------------
def formal_oof_row() -> dict[str, str]:
    row = {field: f"value_for_{field}" for field in REGISTRY_FIELDS}
    row.update({
        "run_id": "MSD_NNUNET_OOF_V1", "status": "FORMAL_DEVELOPMENT_OOF",
        "purpose": "development OOF baseline", "case_manifest_path": "reports/splits/manifest.csv",
        "prediction_path": "reports/predictions/oof", "evaluation_artifact_path": "reports/evaluation/oof.json",
        "deviation_id": "", "notes": "",
    })
    return row


def test_empty_versioned_templates_are_valid():
    root = Path(__file__).resolve().parents[1]
    with (root / "reports/experiments/run_registry_v1.csv").open(newline="") as handle:
        assert validate_run_registry(list(csv.DictReader(handle))) == []
    with (root / "reports/experiments/protocol_deviation_log_v1.csv").open(newline="") as handle:
        assert validate_deviation_log(list(csv.DictReader(handle))) == []


def test_formal_oof_row_requires_complete_reproducibility_evidence():
    row = formal_oof_row()
    assert validate_run_registry([row]) == []
    row.pop(next(iter(FORMAL_REQUIRED_FIELDS)))
    assert any("lacks required provenance" in issue for issue in validate_run_registry([row]))


def test_exploratory_runs_cannot_be_misrepresented_and_raw_paths_are_rejected():
    row = {"run_id": "TS_SAMPLE_4", "status": "EXPLORATORY", "purpose": "four-case feasibility"}
    assert validate_run_registry([row]) == []
    row["prediction_path"] = "data/raw/MSD_Task07/pancreas_001.nii.gz"
    assert any("protected raw data" in issue for issue in validate_run_registry([row]))


def test_deviation_requires_locked_exposure_response_and_unique_id():
    row = {
        "deviation_id": "DEV-001", "date": "2026-09-06", "actor": "Haley",
        "affected_cases_or_runs": "MSD_NNUNET_OOF_V1", "reason": "runtime retry",
        "approval": "prospective approval", "locked_data_exposed": "YES",
        "interpretive_impact": "No result may be used; stop tuning and document exposure.",
        "status": "CLOSED", "notes": "",
    }
    assert validate_deviation_log([row]) == []
    bad = dict(row); bad["interpretive_impact"] = "recorded only"
    assert any("explicitly stop tuning" in issue for issue in validate_deviation_log([bad]))
