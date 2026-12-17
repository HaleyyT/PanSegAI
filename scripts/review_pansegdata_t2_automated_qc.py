#!/usr/bin/env python3
"""Publish traceable automated QC decisions; never approve or overwrite human ledgers.

This exporter combines recorded visual observations with source-hash-verified
evidence and the existing full-volume numerical audit. It does not perform
visual review itself: the observations are the review record, not an algorithm
that can independently certify anatomical ground truth.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'reports/data_audit/pansegdata_t2'
EVIDENCE = AUDIT / 'automated_qc_review_v1'
OBSERVATIONS = ROOT / 'configs/qc/pansegdata_t2_automated_screening_observations_v1.json'
HARD_CHECKS = ('image_readable', 'mask_readable', 'pairing_ok', 'shape_ok',
               'spacing_ok', 'finite_image', 'finite_mask', 'nonconstant_image',
               'labels_ok', 'foreground_nonempty', 'geometry_within_tolerance')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows):
    """Never silently collapse duplicate case IDs or empty identifiers."""
    result = {}
    for row in rows:
        case = row['case_id']
        if not case or case in result:
            raise ValueError(f'Duplicate or empty case ID: {case}')
        result[case] = row
    return result


def read_csv(path):
    with path.open(newline='') as handle:
        return indexed(csv.DictReader(handle))


def require_exact_cases(actual, expected, description):
    if set(actual) != set(expected):
        raise ValueError(f'{description} case coverage differs: missing={sorted(set(expected) - set(actual))}, extra={sorted(set(actual) - set(expected))}')


def verify_provenance(path, audit):
    """A review must point to unchanged source pairs AND unchanged rendered views."""
    record = json.loads(path.read_text())
    cases = indexed(record['cases'])
    if record['case_count'] != len(cases) or record['raw_data_modified'] is not False:
        raise ValueError(f'Invalid provenance scope: {path}')
    for case, row in cases.items():
        for kind in ('image', 'mask'):
            if row[f'source_{kind}_sha256'] != audit[case][f'{kind}_sha256']:
                raise ValueError(f'Source fingerprint mismatch: {case} {kind}')
    for filename, expected in record['sheet_sha256'].items():
        target = (path.parent / filename).resolve()
        if target.parent != path.parent.resolve() or sha256(target) != expected:
            raise ValueError(f'Changed or unsafe evidence sheet: {filename}')
    for row in cases.values():
        if 'sheet' in row:
            sheet = (ROOT / row['sheet']).resolve()
            if sheet.parent != path.parent.resolve() or sheet.name not in record['sheet_sha256']:
                raise ValueError('Unverified evidence sheet reference')
    return cases


def validate_duplicate_groups(policy, audit):
    """Exclude conflicting duplicate groups, never choose a mask by appearance."""
    excluded = set()
    for group, cases in policy['groups'].items():
        if len(cases) < 2 or excluded.intersection(cases):
            raise ValueError('Invalid or overlapping duplicate groups')
        rows = [audit[c] for c in cases]
        if (len({r['image_content_sha256'] for r in rows}) != 1
                or len({r['mask_content_sha256'] for r in rows}) < 2
                or any(r['duplicate_image_group_id'] != group for r in rows)):
            raise ValueError(f'Unproven conflicting duplicate group: {group}')
        excluded.update(cases)
    require_exact_cases(excluded, [c for c, r in audit.items() if r['duplicate_image_group_id']], 'Duplicate policy')
    return excluded


def decide(row, flags, duplicate_exclusions):
    """Retain difficult data. Structural invalidity and duplicates are distinct."""
    failed = [name for name in HARD_CHECKS if row[name] != 'TRUE']
    if failed:
        return 'INELIGIBLE_PRIMARY', 'INVALID_SOURCE_PAIR:' + '|'.join(failed)
    if row['case_id'] in duplicate_exclusions:
        return 'INELIGIBLE_PRIMARY', 'EXACT_IMAGE_DUPLICATE_CONFLICTING_MASKS_NO_AUTHORITATIVE_WINNER'
    if flags:
        return 'ELIGIBLE_WITH_FLAG', 'VALID_PAIR_RETAIN_DIFFICULTY_AND_SOURCE_UNCERTAINTY'
    return 'ELIGIBLE', 'NO_OBJECTIVE_STRUCTURAL_FAILURE_OR_ADDITIONAL_SCREENING_CONCERN'


def centre_proposal(row, identity_policy):
    """Use the recorded crosswalk; unknown scanner fields stay unknown."""
    centre = row['centre']
    if centre == 'UNKNOWN' and row['case_id'] in identity_policy['missing_metadata_policy']['cases']:
        centre = row['case_id'].split('_')[0]
    if centre not in identity_policy['centre_crosswalk']:
        raise ValueError(f'Unresolved centre for {row["case_id"]}; never invent it.')
    return identity_policy['centre_crosswalk'][centre]


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_visual_index(output, rows):
    """Human-readable case decisions with direct links to inspected evidence."""
    lines = ['# Case-by-case automated screening index', '',
             'Automatic screening is complete for all original 83 selected cases and six additional gap cases. Decisions await Haley\'s review; no human/clinical sign-off is implied.', '',
             '| Case | automated recommendation | Observation | Inspected evidence |',
             '|---|---|---|---|']
    for row in rows:
        links = [f'[view {i}]({os.path.relpath(ROOT / p, output)})'
                 for i, p in enumerate(json.loads(row['evidence_views']), 1)]
        lines.append(f'| {row["case_id"]} | {row["automated_disposition"]} | {row["visual_observation"]} | {", ".join(links)} |')
    (output / 'case_review_index_v1.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory only; prior reviews are immutable.')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new output directory; do not overwrite earlier review decisions.')

    # Protected human records are read only, even when automated screening is complete.
    protected = [AUDIT / name for name in ('human_qc_review_v1.csv', 'human_qc_reconciliation_v1.csv')]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    audit = read_csv(AUDIT / 'case_audit_v1.csv')
    independent = read_csv(AUDIT / 'independent_review/independent_case_review_v1.csv')
    selected = read_csv(AUDIT / 'human_qc_selection_v1.csv')
    observations = json.loads(OBSERVATIONS.read_text())
    require_exact_cases(independent, audit, 'Full numerical audit')
    if observations['review_status'] != 'COMPLETE_AUTOMATED_SCREENING' or observations['human_signoff_granted'] is not False:
        raise ValueError('This exporter only accepts transparent automated screening, not human approval.')

    manifest_paths = [EVIDENCE / name / 'atlas_provenance.json' for name in
                      ('atlas_verified', 'focused_verified', 'gap_cases_verified', 'source_gap_inventory')]
    base_views, focused, gap_views, gap_inventory = [verify_provenance(p, audit) for p in manifest_paths]
    require_exact_cases(base_views, selected, 'Original 83-case atlas')
    require_exact_cases(gap_inventory, audit, 'Fresh source hash / gap inventory')
    gap_cases = {c for c, r in gap_inventory.items() if r['internal_empty_axial_indices_ras']}
    require_exact_cases(gap_views, gap_cases, 'Additional gap investigation')
    substantial = {c for c, r in audit.items() if float(r['largest_component_fraction']) < 0.95}
    require_exact_cases(focused, substantial, 'Substantial-component investigation')
    expected = set(selected) | gap_cases
    require_exact_cases(observations['cases'], expected, 'Recorded visual observations')
    for note in observations['cases'].values():
        if len(note.strip()) < 30:
            raise ValueError('Each reviewed case requires a substantive observation.')
    for cases in observations['extra_flags'].values():
        if set(cases) - expected:
            raise ValueError('A visual flag has no corresponding reviewed observation.')

    policy_path = ROOT / 'configs/data/pansegdata_t2_duplicate_dependency_policy_candidate_v1.json'
    policy = json.loads(policy_path.read_text())
    if policy['decision'] != 'EXCLUDE_ALL_MEMBERS_OF_EXACT_IMAGE_DIFFERENT_MASK_GROUPS_FROM_PRIMARY_FORMAL_COHORT':
        raise ValueError('Unexpected duplicate policy; do not silently change cohort rules.')
    exclusions = validate_duplicate_groups(policy, audit)
    identity_path = ROOT / 'configs/data/pansegdata_t2_identity_centre_policy_candidate_v1.json'
    identity_policy = json.loads(identity_path.read_text())
    rows = []
    for case, numerical in independent.items():
        for kind in ('image', 'mask'):
            if numerical[f'source_{kind}_sha256'] != audit[case][f'{kind}_sha256']:
                raise ValueError(f'Audit source mismatch: {case}')
        flags = set(json.loads(numerical['qc_flags']))
        gaps = gap_inventory[case]['internal_empty_axial_indices_ras']
        if gaps:
            flags.add('INTERNAL_EMPTY_REFERENCE_AXIAL_SLICES')
        for flag, cases in observations['extra_flags'].items():
            if case in cases:
                flags.add(flag)
        disposition, reason = decide(numerical, flags, exclusions)
        view_paths = [views[case]['sheet'] for views in (base_views, focused, gap_views) if case in views]
        rows.append({
            'case_id': case, 'source_centre': numerical['centre'],
            'canonical_centre_proposal': centre_proposal(numerical, identity_policy),
            'qc_task_status': 'COMPLETE_AUTOMATED_SCREENING' if case in expected else 'COMPLETE_TECHNICAL_ONLY',
            'reviewer': observations['reviewer'], 'review_date': observations['review_date'],
            'decision_review_owner': observations['decision_review_owner'],
            'decision_review_status': observations['decision_review_status'],
            'automated_disposition': disposition, 'reason_code': reason,
            'flags': json.dumps(sorted(flags)),
            'visual_observation': observations['cases'].get(case, 'Not selected for visual review; full-volume numerical audit only.'),
            'evidence_views': json.dumps(view_paths),
            'internal_empty_axial_indices_ras': json.dumps(gaps),
            'component_count': numerical['component_count'],
            'largest_component_fraction': numerical['largest_component_fraction'],
            'boundary_foreground_fraction': numerical['boundary_foreground_fraction'],
            'max_corner_displacement_mm': numerical['max_physical_corner_displacement_mm'],
            'source_image_sha256': numerical['source_image_sha256'],
            'source_mask_sha256': numerical['source_mask_sha256'],
            'dependency_group_id': numerical['dependency_group_id'],
            'split_unit_id_candidate': numerical['split_unit_id_candidate'],
            'formal_role': 'NOT_ASSIGNED_BY_QC', 'human_approval': 'NOT_GRANTED_BY_AI',
        })
    visual = [r for r in rows if r['case_id'] in expected]
    summary = {
        'status': 'AUTOMATED_QC_SCREENING_COMPLETE', 'review_version': observations['review_version'],
        'review_type': observations['review_type'],
        'decision_review_owner': observations['decision_review_owner'],
        'decision_review_status': observations['decision_review_status'],
        'review_date': observations['review_date'], 'source_case_count': len(rows),
        'original_selected_count': len(selected), 'additional_visual_cases': sorted(expected - set(selected)),
        'visual_review_count': len(visual), 'visual_cases_pending': 0,
        'source_hashes_reverified_count': len(gap_inventory),
        'cohort_dispositions': dict(Counter(r['automated_disposition'] for r in rows)),
        'visual_dispositions': dict(Counter(r['automated_disposition'] for r in visual)),
        'invalid_source_pairs': [r['case_id'] for r in rows if r['reason_code'].startswith('INVALID_SOURCE_PAIR')],
        'duplicate_primary_exclusions': sorted(exclusions),
        'flags_all_cases': dict(sorted(Counter(f for r in rows for f in json.loads(r['flags'])).items())),
        'retained_by_source_centre': dict(sorted(Counter(r['source_centre'] for r in rows if r['automated_disposition'] != 'INELIGIBLE_PRIMARY').items())),
        'retained_by_canonical_centre_proposal': dict(sorted(Counter(r['canonical_centre_proposal'] for r in rows if r['automated_disposition'] != 'INELIGIBLE_PRIMARY').items())),
        'no_raw_data_or_masks_modified': True, 'no_model_results_used': True,
        'human_signoff_granted': False, 'formal_split_created': False,
        'limitations': observations['limitations'],
        'next_stage': 'Team adopts documented QC, target, geometry and identity policies; then freeze cohort and split. Do not impersonate independent human reviewers.',
    }
    after = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    if before != after:
        raise ValueError('Protected human review records changed')
    args.output.mkdir(parents=True)
    write_csv(args.output / 'cohort_qc_dispositions_v1.csv', rows)
    write_csv(args.output / 'automated_visual_qc_review_v1.csv', visual)
    write_visual_index(args.output, visual)
    (args.output / 'qc_summary_v1.json').write_text(json.dumps(summary, indent=2) + '\n')
    inputs = manifest_paths + [OBSERVATIONS, policy_path, identity_path,
                              AUDIT / 'duplicate_mask_difference_v1.json',
                              AUDIT / 'independent_review/independent_duplicate_evidence_v1.json',
                              ROOT / 'configs/geometry/pansegdata_t2_geometry_policy_v1.json',
                              Path(__file__).resolve(), ROOT / 'scripts/render_mri_qc_review_atlas.py',
                              AUDIT / 'case_audit_v1.csv',
                              AUDIT / 'independent_review/independent_case_review_v1.csv']
    inputs.extend(AUDIT / 'figures' / f'PANSEG_T2_IMAGE_DUP_{n:03d}_mask_disagreement.png' for n in (1, 2, 3))
    checksums = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    checksums.update(before)
    (args.output / 'review_input_checksums_v1.json').write_text(json.dumps(checksums, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
