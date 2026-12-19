"""QC is not difficulty filtering, annotation repair, or invented human approval."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import pytest

from scripts.review_pansegdata_t2_ai_qc import (
    HARD_CHECKS, ROOT, centre_proposal, decide, indexed, require_exact_cases,
    validate_duplicate_groups, verify_provenance,
)


def valid_row(case='EXAMPLE_001'):
    return {'case_id': case, **dict.fromkeys(HARD_CHECKS, 'TRUE')}


@pytest.mark.parametrize('flag', [
    'FOREGROUND_TOUCHES_IMAGE_BOUNDARY', 'SUBSTANTIAL_SECONDARY_COMPONENT',
    'EXTREME_ANISOTROPY_TOP_5PCT', 'ACQUISITION_METADATA_UNKNOWN',
    'INTERNAL_EMPTY_REFERENCE_AXIAL_SLICES', 'LOW_CONTRAST_OR_BLUR_SCREENING',
    'TARGET_INCLUSION_VISUAL_UNCERTAINTY',
])
def test_difficult_but_valid_pairs_are_retained(flag):
    assert decide(valid_row(), {flag}, set())[0] == 'ELIGIBLE_WITH_FLAG'


def test_unflagged_valid_pair_is_retained():
    assert decide(valid_row(), set(), set())[0] == 'ELIGIBLE'


@pytest.mark.parametrize('check', HARD_CHECKS)
def test_invalid_pairs_are_distinct_from_difficult_pairs(check):
    row = {**valid_row(), check: 'FALSE'}
    disposition, reason = decide(row, set(), set())
    assert disposition == 'INELIGIBLE_PRIMARY'
    assert reason == f'INVALID_SOURCE_PAIR:{check}'


def test_conflicting_duplicates_do_not_choose_an_annotation_winner():
    for case in ['DUP_001', 'DUP_002']:
        disposition, reason = decide(valid_row(case), set(), {'DUP_001', 'DUP_002'})
        assert disposition == 'INELIGIBLE_PRIMARY'
        assert 'NO_AUTHORITATIVE_WINNER' in reason


def test_case_coverage_cannot_silently_drop_cases():
    with pytest.raises(ValueError, match='coverage differs'):
        require_exact_cases({'one'}, {'one', 'two'}, 'Review')
    with pytest.raises(ValueError, match='Duplicate'):
        indexed([{'case_id': 'one'}, {'case_id': 'one'}])


def test_duplicate_exclusion_requires_content_identity_and_mask_conflict():
    audit = {
        c: {'image_content_sha256': 'image', 'mask_content_sha256': c,
            'duplicate_image_group_id': 'G'} for c in ('one', 'two')
    }
    policy = {'groups': {'G': ['one', 'two']}}
    assert validate_duplicate_groups(policy, audit) == {'one', 'two'}
    audit['two']['image_content_sha256'] = 'different'
    with pytest.raises(ValueError, match='Unproven'):
        validate_duplicate_groups(policy, audit)


def test_evidence_tampering_is_rejected(tmp_path):
    sheet = tmp_path / 'sheet.png'
    sheet.write_bytes(b'verified pixels')
    record = {'case_count': 1, 'raw_data_modified': False,
              'cases': [{'case_id': 'one', 'source_image_sha256': 'image', 'source_mask_sha256': 'mask'}],
              'sheet_sha256': {'sheet.png': hashlib.sha256(sheet.read_bytes()).hexdigest()}}
    path = tmp_path / 'atlas_provenance.json'
    path.write_text(json.dumps(record))
    audit = {'one': {'image_sha256': 'image', 'mask_sha256': 'mask'}}
    assert set(verify_provenance(path, audit)) == {'one'}
    sheet.write_bytes(b'changed pixels')
    with pytest.raises(ValueError, match='Changed'):
        verify_provenance(path, audit)


def test_changed_source_fingerprint_is_rejected(tmp_path):
    path = tmp_path / 'atlas_provenance.json'
    path.write_text(json.dumps({'case_count': 1, 'raw_data_modified': False, 'sheet_sha256': {},
                               'cases': [{'case_id': 'one', 'source_image_sha256': 'wrong', 'source_mask_sha256': 'mask'}]}))
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        verify_provenance(path, {'one': {'image_sha256': 'image', 'mask_sha256': 'mask'}})


def test_missing_metadata_retains_supported_centre_not_invented_scanner():
    policy = {'centre_crosswalk': {'NYU': 'New York University'},
              'missing_metadata_policy': {'cases': ['NYU_0064']}}
    row = {'case_id': 'NYU_0064', 'centre': 'UNKNOWN', 'scanner_description': 'UNKNOWN'}
    assert centre_proposal(row, policy) == 'New York University'
    assert row['scanner_description'] == 'UNKNOWN'
    with pytest.raises(ValueError, match='Unresolved'):
        centre_proposal({**row, 'case_id': 'NYU_OTHER'}, policy)


def test_real_review_is_complete_without_impersonating_humans():
    if not (Path(__file__).resolve().parents[1] / 'configs/qc/pansegdata_t2_ai_screening_observations_v1.json').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    evidence = ROOT / 'reports/data_audit/pansegdata_t2/ai_qc_review_v1'
    notes = json.loads((ROOT / 'configs/qc/pansegdata_t2_ai_screening_observations_v1.json').read_text())
    assert len(notes['cases']) == 89
    assert notes['human_signoff_granted'] is False
    for folder in ('atlas_verified', 'focused_verified', 'gap_cases_verified', 'source_gap_inventory'):
        record = json.loads((evidence / folder / 'atlas_provenance.json').read_text())
        assert record['raw_data_modified'] is False


def test_exporter_preserves_human_records_and_publishes_exact_scope(tmp_path):
    if not (Path(__file__).resolve().parents[1] / 'reports/data_audit/pansegdata_t2/ai_qc_review_v1/atlas_verified/atlas_provenance.json').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    evidence = ROOT / 'reports/data_audit/pansegdata_t2/ai_qc_review_v1'
    views = []
    for folder in ('atlas_verified', 'focused_verified', 'gap_cases_verified', 'source_gap_inventory'):
        record = json.loads((evidence / folder / 'atlas_provenance.json').read_text())
        views.extend(evidence / folder / name for name in record['sheet_sha256'])
    if not any(path.is_file() for path in views):
        pytest.skip('Licensed source-derived QC images are kept outside the source-only Git checkout')
    # A partial or tampered private evidence set must still fail the exporter.
    protected = [ROOT / 'reports/data_audit/pansegdata_t2' / name for name in
                 ('human_qc_review_v1.csv', 'human_qc_reconciliation_v1.csv')]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    output = tmp_path / 'review'
    command = [sys.executable, str(ROOT / 'scripts/review_pansegdata_t2_ai_qc.py'), '--output', str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert before == [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    summary = json.loads((output / 'qc_summary_v1.json').read_text())
    assert summary['visual_review_count'] == 89
    assert summary['visual_cases_pending'] == 0
    assert summary['source_hashes_reverified_count'] == 382
    assert summary['cohort_dispositions'] == {'ELIGIBLE': 264, 'ELIGIBLE_WITH_FLAG': 112, 'INELIGIBLE_PRIMARY': 6}
    assert summary['human_signoff_granted'] is False
    assert summary['decision_review_owner'] == 'Haley'
    assert summary['decision_review_status'] == 'AWAITING_HALEY_REVIEW'
    assert summary['formal_split_created'] is False
    assert b'\r' not in (output / 'ai_visual_qc_review_v1.csv').read_bytes()
    assert b'\r' not in (output / 'cohort_qc_dispositions_v1.csv').read_bytes()
    rerun = subprocess.run(command, capture_output=True, text=True)
    assert rerun.returncode != 0
    assert 'do not overwrite' in rerun.stderr
