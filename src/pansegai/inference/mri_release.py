"""User-authorised MRI T2 research deployment policy and inference adapter."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import subprocess
import sys

import nibabel as nib
import numpy as np

from pansegai.inference.backends import BackendResult, _sha256_file
from pansegai.inference.mri import MRIReviewBackend
from pansegai.inference.mri_ensemble_check import load_members
from pansegai.inference.io import load_mri_image


def classify_mri_upload(input_path, *, case_id, protocol_manifest, contract, strategy, policy_path=None):
    import csv
    load_mri_image(input_path)
    if _sha256_file(protocol_manifest) != contract['frozen_manifest_sha256']:
        raise ValueError('MRI protocol manifest hash differs from trained binding.')
    with protocol_manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    digest = _sha256_file(input_path)
    # A separately packaged, hash-bound demonstration replay may use a previously
    # evaluated locked case. This does not unlock general protected-data uploads.
    if policy_path is not None:
        policy = load_release_policy(policy_path, Path(contract['review_bundle_root']) if 'review_bundle_root' in contract else policy_path.parent / 'fold_0')
        for demo in policy.get('client_demo_cases', []):
            if digest == demo['input_sha256']:
                return {'mode':'client_demo_replay', 'modality':'MRI_T2', 'dataset':demo['dataset'],
                    'case_id':demo['case_id'], 'training_exposure':'HELD_OUT_BY_ALL_CONFIGURED_FOLDS',
                    'input_sha256':digest, 'source_identity':'HASH_BOUND_DEMO_CASE',
                    'scope':'Client demonstration replay; not model selection or a new independent evaluation.'}
    named = [r for r in rows if r.get('derived_case_id') == case_id]
    if any(r.get('dataset_role') != 'DEVELOPMENT' or r.get('technical_disposition') not in {'ELIGIBLE', 'ELIGIBLE_WITH_FLAG'} for r in named):
        raise ValueError('Known locked, excluded or non-development cases are not research-upload inputs.')
    matched=[key for key,value in contract.get('review_cases',{}).items() if value.get('image_sha256')==digest]
    exact = len(matched)==1
    exposure = ('TWO_MEMBERS_TRAINED_ON_CASE' if strategy == 'ensemble' else 'HELD_OUT_BY_FOLD_0') if exact else 'UNVERIFIED_TRAINING_EXPOSURE'
    return {'mode':'general', 'modality':'MRI_T2', 'dataset':'User-provided MRI T2',
        'training_exposure':exposure, 'source_identity':'VERIFIED_DERIVED_BYTE_MATCH' if exact else 'UNVERIFIED_UPLOAD',
        'input_sha256':digest, 'development_review_only':False,
        'scope':'MRI T2 research deployment; uploaded sequence is user-declared',
        'annotation_review':'Source binary pancreas target retained; flagged extent questions remain unresolved.'}


def load_release_policy(path, bundle_root):
    policy = json.loads(path.read_text())
    if not isinstance(policy, dict) or not isinstance(policy.get('client_demo_cases', []), list):
        raise ValueError('MRI release policy must be an object with a list of optional demo cases.')
    if (policy.get('scope') != 'MRI_T2_RESEARCH_DEPLOYMENT'
            or policy.get('authority') != 'USER_DELEGATED_20261013'
            or policy.get('general_uploads') is not True
            or policy.get('default_strategy') != 'single'
            or policy.get('single_fold') != 0
            or policy.get('ensemble_rule') != 'equal_weight_native_grid_probability_mean'
            or policy.get('target_mapping') != {'0': 0, '1': 1}):
        raise ValueError('Invalid MRI research-deployment policy.')
    members = load_members(bundle_root.parent)
    if bundle_root.name != 'fold_0':
        raise ValueError('MRI release single-fold binding must be fold_0.')
    hashes = {str(c['fold']): c['checkpoint_final_sha256'] for c, _, _ in members}
    if policy.get('checkpoint_sha256') != hashes:
        raise ValueError('MRI release checkpoint identities differ from verified members.')
    if policy.get('snapshot_sha256') != members[0][0]['snapshot_sha256']:
        raise ValueError('MRI release policy snapshot differs from verified models.')
    for demo in policy.get('client_demo_cases', []):
        if not isinstance(demo,dict) or demo.get('scope') != 'CLIENT_DEMONSTRATION_REPLAY' or not isinstance(demo.get('training_evidence'),list) or len(demo['training_evidence']) != 3:
            raise ValueError('Client demo requires three original training-lineage records.')
        if not isinstance(demo.get('case_id'),str) or not demo['case_id']:
            raise ValueError('Client demo requires its recorded case ID.')
        if any(not isinstance(demo.get(key),str) or not re.fullmatch('[a-f0-9]{64}',demo[key]) for key in ['input_sha256','reference_sha256']) or not isinstance(demo.get('dataset'),str):
            raise ValueError('Client demo requires exact source hashes and a dataset label.')
        seen = set()
        for entry in demo['training_evidence']:
            if not isinstance(entry,dict) or not isinstance(entry.get('path'),str) or not isinstance(entry.get('sha256'),str) or not re.fullmatch('[a-f0-9]{64}',entry['sha256']):
                raise ValueError('Demo training evidence requires a path and SHA-256.')
            evidence = (path.parent / entry['path']).resolve()
            if not evidence.is_relative_to(path.parent.resolve()):
                raise ValueError('Demo training evidence must stay inside the handover.')
            if _sha256_file(evidence) != entry['sha256']:
                raise ValueError('Client demo training evidence hash mismatch.')
            trained = json.loads(evidence.read_text())
            if not isinstance(trained,dict) or not isinstance(trained.get('split'),dict) or any(not isinstance(trained['split'].get(key),list) for key in ['train','val']):
                raise ValueError('Original training record requires explicit train/validation membership.')
            if type(trained.get('fold')) is not int or trained['fold'] not in {0,1,2}:
                raise ValueError('Invalid training fold in demo evidence.')
            fold = trained['fold']; seen.add(fold)
            if trained.get('checkpoint_sha256') != hashes.get(str(fold)):
                raise ValueError('Demo lineage does not identify these exact checkpoints.')
            if demo['case_id'] in trained['split']['train'] or demo['case_id'] in trained['split']['val']:
                raise ValueError('Client demo case was used in recorded training or validation.')
        if seen != {0,1,2}:
            raise ValueError('Demo lineage must cover all three folds exactly once.')
    return policy


@dataclass(frozen=True)
class MRIReleaseBackend(MRIReviewBackend):
    policy_path: Path | None = None
    strategy: str = 'single'

    def _load_contract(self):
        if self.policy_path is None:
            raise ValueError('MRI research deployment requires its recorded release policy.')
        load_release_policy(self.policy_path, self.bundle_root)
        if self.strategy not in {'single', 'ensemble'}:
            raise ValueError('MRI inference strategy must be single or ensemble.')
        # Do not alter the frozen review contract or technical snapshot.
        return MRIReviewBackend(self.bundle_root)._load_contract()

    def predict(self, image, *, device):
        self._load_contract()
        if self.strategy == 'single':
            result = super().predict(image, device=device)
        else:
            with TemporaryDirectory(prefix='pansegai-mri-ensemble-') as directory:
                root = Path(directory)
                nib.save(image, root/'image.nii.gz')
                args = [sys.executable, '-m', 'pansegai.inference.mri_ensemble_worker',
                    str(root), str(self.bundle_root), str(self.policy_path), device]
                if self.disable_tta:
                    args.append('--disable-tta')
                if self.cancellation is None:
                    subprocess.run(args, check=True, capture_output=True, text=True, env=os.environ.copy())
                else:
                    self.cancellation.run(args, env=os.environ.copy())
                    self.cancellation.check()
                saved = nib.load(root/'mask.nii.gz')
                mask = saved.__class__(np.asanyarray(saved.dataobj).copy(), saved.affine.copy(), saved.header.copy())
                result = BackendResult(mask, json.loads((root/'backend.json').read_text()))
        return BackendResult(result.mask, {**result.provenance,
            'deployment_scope': 'MRI_T2_RESEARCH_DEPLOYMENT',
            'release_policy_sha256': _sha256_file(self.policy_path),
            'release_selection_pending': False,
            'inference_strategy': self.strategy,
            'ensemble_accuracy_status': 'NOT_EVALUATED_ON_INDEPENDENT_CASES',
            'warning': 'MRI T2 research inference; training exposure of a general upload is unverified.',
            'model': 'mri_standard100_fold0' if self.strategy == 'single' else 'mri_standard100_folds012_probability_ensemble'}, result.allowed_labels)
