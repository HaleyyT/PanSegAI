"""MRI T2 development review, separate from final deployment selection."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
from importlib.metadata import version

from pansegai.inference.backends import NNUNetV2Backend, _sha256_file
from pansegai.inference.fold2 import Fold2DemoContract
from pansegai.inference.io import load_mri_image


@dataclass(frozen=True)
class MRIReviewBackend(NNUNetV2Backend):
    """One recorded held-out fold, not an ensemble or promoted release model."""
    def _load_contract(self):
        root = self.bundle_root.expanduser().resolve()
        contract = json.loads((root / 'mri_review_contract.json').read_text())
        if not isinstance(contract, dict):
            raise ValueError('MRI binding must be a JSON object.')
        # Portable handovers keep asset paths relative to the binding directory.
        # Only path resolution changes; all original asset hashes remain checked.
        for key in ('checkpoint_path', 'results_root', 'trained_dataset_path', 'snapshot_path',
                    'preprocessing_contract_path', 'artifact_integrity_path', 'protocol_manifest_path'):
            if key in contract:
                if not isinstance(contract[key], str) or not contract[key]:
                    raise ValueError(f'MRI binding {key} must be a nonempty path.')
                value = Path(contract[key]).expanduser()
                contract[key] = str((value if value.is_absolute() else root / value).resolve())
        contract['review_bundle_root'] = str(root)
        required = {'scope', 'modality', 'release_approved', 'target_mapping', 'target_mapping_version', 'fold', 'trainer', 'configuration', 'dataset_id', 'plans_identifier', 'checkpoint_path', 'checkpoint_final_sha256', 'results_root', 'plans_sha256', 'dataset_sha256', 'model_dataset_sha256', 'trained_dataset_path', 'snapshot_path', 'snapshot_sha256', 'preprocessing_contract_path', 'preprocessing_contract_sha256', 'artifact_integrity_path', 'artifact_integrity_sha256', 'frozen_manifest_sha256', 'review_cases'}
        if not isinstance(contract, dict) or required.difference(contract):
            raise ValueError('MRI review contract is missing required binding fields.')
        if self.checkpoint != 'checkpoint_final.pth':
            raise ValueError('MRI review accepts checkpoint_final.pth only.')
        if (contract.get('scope') != 'MRI_T2_DEVELOPMENT_REVIEW_ONLY'
                or contract.get('modality') != 'MRI_T2'
                or contract.get('target_mapping') != {'0': 0, '1': 1}
                or contract.get('fold') not in (0, 1, 2)
                or contract.get('trainer') != 'nnUNetTrainer_100epochs'
                or contract.get('configuration') != '3d_fullres'
                or contract.get('dataset_id') != 902
                or contract.get('plans_identifier') != 'nnUNetPlans'
                or contract.get('release_approved') is not False):
            raise ValueError('Invalid MRI T2 development-review contract; release selection must remain pending.')
        checkpoint = Path(contract['checkpoint_path']).expanduser().resolve()
        if checkpoint.name != 'checkpoint_final.pth' or checkpoint.parent.name != f"fold_{contract['fold']}":
            raise ValueError('MRI checkpoint location does not match the recorded fold/final rule.')
        model = checkpoint.parent.parent
        results = Path(contract['results_root']).expanduser().resolve()
        expected = results / 'Dataset902_PanSegAIMRIT2' / 'nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres' / f"fold_{contract['fold']}" / 'checkpoint_final.pth'
        if checkpoint != expected.resolve():
            raise ValueError('MRI checkpoint is outside the recorded nnU-Net model layout.')
        for path, digest in ((checkpoint, contract['checkpoint_final_sha256']),
                             (model/'plans.json', contract['plans_sha256']),
                             (model/'dataset.json', contract['model_dataset_sha256']),
                             (Path(contract['trained_dataset_path']), contract['dataset_sha256']),
                             (Path(contract['snapshot_path']), contract['snapshot_sha256']),
                             (Path(contract['preprocessing_contract_path']), contract['preprocessing_contract_sha256']),
                             (Path(contract['artifact_integrity_path']), contract['artifact_integrity_sha256'])):
            if _sha256_file(path) != digest:
                raise ValueError(f'MRI asset hash mismatch: {path.name}')
        snapshot = json.loads(Path(contract['snapshot_path']).read_text())
        folds = [f for f in snapshot['folds'] if f['fold'] == contract['fold']]
        if (snapshot['modality'] != 'MRI_T2' or snapshot['target']['mapping'] != contract['target_mapping']
                or len(folds) != 1 or folds[0]['checkpoint_sha256'] != contract['checkpoint_final_sha256']
                or snapshot['plans_sha256'] != contract['plans_sha256']
                or snapshot['dataset_sha256'] != contract['dataset_sha256']
                or snapshot['protocol_manifest_sha256'] != contract['frozen_manifest_sha256']
                or snapshot['preprocessing_contract_sha256'] != contract['preprocessing_contract_sha256']):
            raise ValueError('MRI binding differs from its verified model snapshot.')
        plans = json.loads((model/'plans.json').read_text())
        dataset = json.loads((model/'dataset.json').read_text())
        if plans['configurations']['3d_fullres']['normalization_schemes'] != ['ZScoreNormalization']:
            raise ValueError('MRI requires the trained ZScoreNormalization plan, not CT normalization.')
        if dataset != json.loads(Path(contract['trained_dataset_path']).read_text()):
            raise ValueError('Model dataset definition differs from the frozen training definition.')
        if dataset.get('channel_names') != {'0': 'T2'}:
            raise ValueError('MRI binding must declare one T2 channel.')
        if sorted(dataset['labels'].values()) != [0, 1]:
            raise ValueError('MRI dataset must declare binary source-pancreas labels.')
        if self.demo_case_id is not None and self.demo_case_id not in contract['review_cases']:
            raise ValueError('MRI case is not in the verified development-review allowlist.')
        return contract, results, checkpoint

    def predict(self, image, *, device):
        if device not in {'cpu', 'cuda'}:
            raise ValueError('MRI review supports CPU or CUDA; Apple MPS is not validated for this binding.')
        if version('nnunetv2') != '2.8.1':
            raise RuntimeError('MRI review requires nnunetv2==2.8.1.')
        result = super().predict(image, device=device)
        from pansegai.inference.backends import BackendResult
        return BackendResult(result.mask, {**result.provenance,
            'nnunet_version': version('nnunetv2'), 'torch_version': version('torch'),
            'normalization': 'trained ZScoreNormalization',
            'sliding_window_step': 0.5, 'gaussian_blending': True,
            'postprocessing': 'none; native-grid binary argmax',
            'deployment_scope': 'MRI_T2_DEVELOPMENT_REVIEW_ONLY',
            'review_contract_sha256': _sha256_file(self.bundle_root/'mri_review_contract.json'),
            'release_selection_pending': True}, result.allowed_labels)


def validate_mri_review_request(*, input_path, model_root, protocol_manifest, case_id):
    contract, _, _ = MRIReviewBackend(model_root, demo_case_id=case_id)._load_contract()
    if _sha256_file(protocol_manifest) != contract['frozen_manifest_sha256']:
        raise ValueError('MRI protocol manifest hash mismatch.')
    with protocol_manifest.open(newline='', encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream) if r['derived_case_id'] == case_id]
    if len(rows) != 1:
        raise ValueError('MRI review case must occur once in the frozen manifest.')
    row = rows[0]
    if (row['dataset_role'] != 'DEVELOPMENT' or row['technical_disposition'] not in {'ELIGIBLE', 'ELIGIBLE_WITH_FLAG'}
            or row['manifest_status'] != 'FROZEN' or row['cv_fold'] != str(contract['fold'])
            or row['target_version'] != contract['target_mapping_version']):
        raise ValueError('MRI review requires an eligible development case held out by the configured fold.')
    recorded = contract['review_cases'][case_id]
    integrity = json.loads(Path(contract['artifact_integrity_path']).read_text())
    for kind in ('image', 'mask'):
        if integrity.get(recorded[f'{kind}_relative_path']) != recorded[f'{kind}_sha256']:
            raise ValueError('MRI review case hash differs from the acquired preprocessing integrity record.')
    if _sha256_file(input_path) != recorded['image_sha256']:
        raise ValueError('MRI input differs from the verified derived development image; general MRI uploads remain pending.')
    load_mri_image(input_path)
    return Fold2DemoContract(model_root, contract, {**row, 'mask_sha256': recorded['mask_sha256']})
