"""SCRUM-88 tests for outcome-independent subgroup support diagnostics."""
from __future__ import annotations

from pansegai.data.subgroup_support import compare_holdout_candidates, validate_subgroup_definitions


# ---------------------------------------------------------------------------
# SCRUM-88: small deterministic audit fixture, never model predictions
# ---------------------------------------------------------------------------
def records() -> list[dict[str, str]]:
    result = []
    for index in range(30):
        result.append({
            "case_id": f"case_{index:02d}", "dataset": "MSD_Task07", "domain": "MSKCC", "modality": "CT",
            "duplicate_image_group_id": "MSD_DUP_001" if index in {0, 1} else "",
            "source_hash": f"hash_{index}", "mask_hash": f"mask_{index}",
            "tumour_voxels": "1", "anisotropy": "4.0" if index < 15 else "2.0",
            "foreground_volume_cm3": "40.0" if index % 3 == 0 else "80.0",
            "tumour_volume_cm3": "25.0" if index % 4 == 0 else "5.0",
        })
    return result


def definitions() -> dict:
    return {
        "version": "test", "minimum_independent_units_per_partition": 1,
        "definitions": [{"id": "high_anisotropy", "field": "anisotropy", "operator": ">", "threshold": 3, "rationale": "audit rule"}],
    }


def test_definitions_reject_missing_outcome_independent_rule_parts():
    invalid = definitions(); invalid["definitions"][0]["rationale"] = ""
    assert any("a-priori rationale" in issue for issue in validate_subgroup_definitions(invalid))


def test_holdout_comparison_is_deterministic_and_counts_duplicate_units_once():
    review = compare_holdout_candidates(records(), definitions(), seed=7)
    again = compare_holdout_candidates(records(), definitions(), seed=7)
    assert review == again
    result = review["candidates"]["locked_test_20_percent"]["subgroups"]["high_anisotropy"]
    assert result["total_independent_split_units"] == 29
    assert result["matching_independent_split_units"] == 14
    assert set(result["partition_independent_unit_counts"]) == {"internal_test", "validation_fold_0", "validation_fold_1", "validation_fold_2"}


def test_under_supported_groups_are_descriptive_not_silently_removed():
    config = definitions(); config["minimum_independent_units_per_partition"] = 20
    review = compare_holdout_candidates(records(), config, seed=7)
    result = review["candidates"]["locked_test_25_percent"]["subgroups"]["high_anisotropy"]
    assert result["support_status"] == "DESCRIPTIVE_ONLY_UNDER_SUPPORTED"
