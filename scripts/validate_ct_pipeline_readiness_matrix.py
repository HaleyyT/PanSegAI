"""Validate the small set of non-scientific invariants for SCRUM-87's matrix.

The matrix intentionally remains a human-readable Markdown report because its
claims require methodological judgment.  This validator prevents simple
governance regressions: missing cohorts, unsupported status vocabulary, broken
repository evidence paths, and an external cohort being described as training
or development data.
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# SCRUM-87: CT readiness-matrix structural validation
# ---------------------------------------------------------------------------
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = REPOSITORY_ROOT / "reports/data_audit/ct_pipeline_readiness_matrix.md"
REQUIRED_COLUMNS = (
    "Dataset",
    "Intended role",
    "Access/inventory",
    "Automated audit",
    "Human QC",
    "Target semantics",
    "Duplicate/dependency",
    "Raw integrity/provenance",
    "Eligibility",
    "Split status",
    "Derived/preprocessing readiness",
    "Test-lock status",
    "Evidence",
    "Jira",
    "Owner",
    "Current decision",
    "Next blocking action",
)
COHORT_NAMES = ("MSD Task07 CT", "AMOS CT", "Dataset C / backup independent CT")
EVIDENCE_PATHS = (
    "reports/data_audit/msd_task07/audit_report.md",
    "reports/data_audit/msd_task07/source_manifest.csv",
    "reports/data_audit/msd_task07/qc_manual_review.csv",
    "reports/experimental_protocol/msd_task07_ct_split_candidate_v1/README.md",
    "configs/labels/pansegai_targets.json",
    "reports/data_audit/amos/README.md",
    "docs/analysis/amos_breakdown.md",
    "reports/data_audit/label_harmonisation.md",
    "reports/experimental_protocol.md",
    "docs/decisions/PanSegAI_Week6_Revised_End-to-end_v4.md",
)
ALLOWED_EVIDENCE_STATUSES = {
    "PASS",
    "PASS_WITH_LIMITATIONS",
    "PENDING",
    "BLOCKED",
    "NOT_APPLICABLE",
    "UNKNOWN",
}
ALLOWED_DECISIONS = {"READY", "READY_WITH_LIMITATIONS", "BLOCKED", "NOT_STARTED"}


def _matrix_rows(markdown: str) -> list[list[str]]:
    """Return the three data rows from the first Markdown table only."""
    lines = markdown.splitlines()
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("| Dataset |")
    )
    rows: list[list[str]] = []
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def validate_matrix(matrix_path: Path = MATRIX_PATH) -> list[str]:
    """Return human-readable structural failures; an empty list means pass."""
    errors: list[str] = []
    if not matrix_path.is_file():
        return [f"Matrix is missing: {matrix_path}"]

    markdown = matrix_path.read_text(encoding="utf-8")
    header = next((line for line in markdown.splitlines() if line.startswith("| Dataset |")), "")
    for column in REQUIRED_COLUMNS:
        if f"| {column} " not in header and not header.endswith(f"| {column} |"):
            errors.append(f"Required matrix column is missing: {column}")

    rows = _matrix_rows(markdown)
    if len(rows) != 3:
        errors.append(f"Expected exactly three cohort rows, found {len(rows)}")
        return errors

    names = [re.sub(r"\*", "", row[0]).strip() for row in rows]
    if names != list(COHORT_NAMES):
        errors.append(f"Cohort rows must be exactly {list(COHORT_NAMES)}, found {names}")

    for row in rows:
        status_tokens = set(re.findall(r"\*\*([A-Z_]+)\*\*", " ".join(row)))
        unsupported = status_tokens - ALLOWED_EVIDENCE_STATUSES - ALLOWED_DECISIONS
        if unsupported:
            errors.append(f"Unsupported bold status in {row[0]}: {sorted(unsupported)}")
        if not row[12].strip():
            errors.append(f"Evidence is blank for {row[0]}")
        if not row[16].strip():
            errors.append(f"Next blocking action is blank for {row[0]}")

    for external_name in COHORT_NAMES[1:]:
        row = next(row for row in rows if external_name in row[0])
        role_text = row[1].lower()
        # The matrix must explicitly prohibit development use, so searching for
        # words alone would reject correct text such as "never development".
        # Only a positive role assignment is unsafe here.
        unsafe_assignment = re.search(
            r"(?:role|cohort)\s*(?:is|=|:)\s*[^.]*\b(?:development|training)\b",
            role_text,
        )
        if unsafe_assignment:
            errors.append(f"External cohort has an unsafe development/training role: {external_name}")

    # A candidate may be READY_WITH_LIMITATIONS once its approved decisions and
    # automated checks exist.  Only an unqualified READY would conceal the
    # independent-review gate that prevents fingerprinting/training.
    if "**READY**" in markdown:
        errors.append("No cohort may be unqualified READY while freeze gates remain")
    if "MSD_DUP_001" not in markdown or "EXCLUDE_GROUP_PRIMARY" not in markdown:
        errors.append("Matrix must state the approved duplicate-group policy")
    if "PENDING_INDEPENDENT_SIGNOFF" not in markdown or "NOT FROZEN" not in markdown:
        errors.append("Matrix must state that the MSD split candidate is not frozen")
    if "raw NIfTI files were “cleaned” in place" not in markdown:
        errors.append("Matrix must distinguish raw files from derived/model-input processing")

    for relative_path in EVIDENCE_PATHS:
        if not (REPOSITORY_ROOT / relative_path).is_file():
            errors.append(f"Evidence path is missing: {relative_path}")
    return errors


def main() -> int:
    """Print validation failures and return a shell-friendly exit status."""
    errors = validate_matrix()
    if errors:
        print("CT readiness matrix validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("CT readiness matrix validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
