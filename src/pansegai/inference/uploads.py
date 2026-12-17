"""General research uploads, separate from frozen held-out evaluation."""
import csv
import re
from pathlib import Path
import nibabel as nib
from pansegai.inference.fold2 import sha256_file
from pansegai.inference.io import load_ct_image


def validate_case_id(case_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", case_id):
        raise ValueError("Case ID must be 1–64 letters, digits, underscores or hyphens.")


def classify_upload(image_path: Path, *, case_id: str, original_filename: str,
                    protocol_manifest: Path, contract: dict) -> dict:
    """Check CT geometry and known exclusions; never infer identity from a name.

    The manifest can reject known locked cases but cannot identify every renamed
    or repackaged scan. Unknown uploads remain explicitly unverified.
    """
    validate_case_id(case_id)
    if sha256_file(protocol_manifest) != contract.get('frozen_manifest_sha256'):
        raise ValueError('Protocol manifest hash does not match the frozen model contract.')
    digest = sha256_file(image_path)
    original_id = Path(original_filename).name.removesuffix('.gz').removesuffix('.nii')
    with protocol_manifest.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    candidates = [r for r in rows if r.get('case_id') in {case_id, original_id}
                  or r.get('image_sha256', '').lower() == digest]
    if any(r.get('role') != 'development' for r in candidates):
        raise ValueError('Known locked or non-development protocol cases cannot be used for demo preparation.')
    matches = [r for r in rows if r.get('image_sha256', '').lower() == digest]
    status = 'UNKNOWN'
    dataset = 'User-provided CT'
    if len(matches) == 1:
        dataset = matches[0].get('dataset') or 'MSD Task07'
        status = 'HELD_OUT_BY_FOLD_2' if matches[0].get('cv_fold') == '2' else 'SEEN_BY_FOLD_2'
    image = load_ct_image(image_path)
    return {'mode': 'general', 'training_exposure': status, 'dataset': dataset,
            'source_identity': 'FROZEN_BYTE_MATCH' if len(matches) == 1 else 'UNVERIFIED_UPLOAD',
            'input_sha256': digest, 'source_orientation': ''.join(nib.aff2axcodes(image.affine)),
            'scope': 'General research inference; not a frozen evaluation result.'}
