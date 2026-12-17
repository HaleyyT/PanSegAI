"""Hash-pinned offline CPU bindings for the two upstream comparator tasks."""
from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import nibabel as nib
import numpy as np
from .backends import BackendResult, _sha256_file

ACCEPTED = 'cbbf108416cca32301bb0df7d0d2b3866051a4452c6b610342ec9aa11499af72'

def is_pretrained_bundle(root):
    return root is not None and (Path(root)/'pretrained_model.json').is_file()

def load_binding(root, modality, *, check_runtime=True):
    root=Path(root).expanduser().resolve();path=root/'pretrained_model.json'
    if _sha256_file(path)!=ACCEPTED:raise ValueError('Pretrained model binding changed; inference refused.')
    binding=json.loads(path.read_text())
    if modality not in {'CT','MRI_T2'} or binding['task_ids']!={'CT':[291,292,293,294,295],'MRI_T2':[850,851]}:
        raise ValueError('Unsupported pretrained task binding.')
    for name,digest in binding['files'].items():
        asset=(root/'weights'/name).resolve()
        if not asset.is_relative_to(root/'weights') or not asset.is_file() or _sha256_file(asset)!=digest:
            raise ValueError('Pretrained weight missing or changed: '+name)
    if check_runtime:
        for name,expected in {**binding['new_CPU_package_profile'],'TotalSegmentator':'2.18.0'}.items():
            try:
                actual=version(name)
            except PackageNotFoundError as exc:
                raise ValueError('Install the pinned comparator dependencies before offline use: '+name) from exc
            if actual!=expected:raise ValueError('Pretrained CPU package profile differs: '+name)
    return binding,root

@dataclass(frozen=True)
class PackagedTotalSegmentatorBackend:
    bundle_root: Path
    modality: str
    cancellation: object | None = None

    def predict(self,image,*,device):
        if device!='cpu':raise ValueError('This packaged comparator profile is CPU only.')
        if image.header.get_xyzt_units()[0]!='mm':raise ValueError('Declared millimetre spatial units are required.')
        binding,root=load_binding(self.bundle_root,self.modality)
        with TemporaryDirectory(prefix='pansegai-pretrained-') as directory:
            work=Path(directory);nib.save(image,work/'image.nii.gz')
            command = [sys.executable,'-m','pansegai.inference.pretrained_worker',str(root),str(work),self.modality]
            env = {**os.environ,'nnUNet_compile':'false','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
            from .cancellation import RunCancellation
            control = self.cancellation or RunCancellation()
            try:
                result = control.run(command, env=env)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError('Offline comparator failed: '+(exc.stderr or exc.stdout or str(exc))[-3000:]) from exc
            if result.returncode:raise RuntimeError('Offline comparator failed: '+(result.stderr or result.stdout)[-3000:])
            control.check()
            saved=nib.load(work/'pancreas.nii.gz');mask=nib.Nifti1Image(np.asanyarray(saved.dataobj).copy(),saved.affine.copy(),saved.header.copy());provenance=json.loads((work/'backend.json').read_text())
        return BackendResult(mask,provenance,frozenset({0,1}))

def run_pretrained_cli(arguments):
    from .runner import run_inference
    from .demo import prediction_metrics, render_demo_views, map_reference_labels,live_binary_metrics
    if arguments.model not in {None,'totalsegmentator'} or arguments.backend not in {None,'totalsegmentator'}:
        raise ValueError('The comparator route selects TotalSegmentator.')
    if arguments.fast or arguments.disable_tta or arguments.mri_review or arguments.mri_release_policy or arguments.inference_strategy!='single':
        raise ValueError('An option conflicts with the recorded pretrained task.')
    if '--enable-tta' in getattr(arguments,'_provided_options',set()):
        raise ValueError('TotalSegmentator retains its upstream inference recipe; no project TTA override.')
    if arguments.device!='cpu':raise ValueError('The packaged comparator route requires CPU.')
    binding,root=load_binding(arguments.model_bundle,arguments.modality);declaration=getattr(arguments,'_modality_declaration',{}) or {}
    from pansegai.inference.client_models import comparator_identity, print_identity
    print_identity(comparator_identity(binding, arguments.modality), arguments.modality)
    print('CPU execution: 2 Torch threads; sequential preprocessing/export; threaded resampling; memory-mapped verified checkpoints. Model recipe unchanged.', flush=True)
    from pansegai.cli.progress import emit
    emit(1, 'complete'); emit(2, 'start')
    artifacts=run_inference(arguments.input,arguments.output,backend=PackagedTotalSegmentatorBackend(root,arguments.modality),device='cpu',overwrite=arguments.overwrite,modality=arguments.modality,expected_input_sha256=declaration.get('input_sha256'))
    emit(2, 'complete'); emit(3, 'start')
    metadata=artifacts.metadata;metadata.update(modality_declaration=declaration,requested_device='cpu',resolved_device='cpu',prediction_measurements=prediction_metrics(artifacts.mask_path),comparison_status='NOT_EVALUATED_NO_REFERENCE',model_selection={'id':'totalsegmentator','modality':arguments.modality,'task':binding['tasks'][arguments.modality],'binding_sha256':ACCEPTED,'strategy':'UPSTREAM_TASK_COMPONENTS_FOLD0_NO_PROJECT_FOLD_ENSEMBLE'})
    if getattr(arguments, '_routed_run', False):
        metadata['routing'] = arguments._routing_identity
    artifacts.metadata_path.write_text(json.dumps(metadata,indent=2)+'\n');overlay=arguments.overlay_dir
    if overlay is not None:
        kwargs=dict(image_path=arguments.input,prediction_path=artifacts.mask_path,output_dir=overlay,title='PanSegAI | TotalSegmentator comparator',target_name='Source pancreas',label_names={1:'pancreas'},run_metadata_path=artifacts.metadata_path,offline_navigation=True)
        if arguments.reference is None:render_demo_views(reference_path=None,**kwargs)
        else:
            with TemporaryDirectory(prefix='pansegai-pretrained-ref-') as directory:
                mapping={'0':0,'1':1,**({'2':1} if arguments.modality=='CT' else {})};reference=map_reference_labels(reference_path=arguments.reference,image_path=arguments.input,target_mapping=mapping,output_path=Path(directory)/'reference.nii.gz');render_demo_views(reference_path=reference,**kwargs);metrics=live_binary_metrics(artifacts.mask_path,reference);(overlay/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');metadata.update(comparison_status='EVALUATED',comparison_metrics=metrics);artifacts.metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
        from pansegai.cli.report_links import print_review_links
        print_review_links(overlay)
    print('Resolved modality:',arguments.modality,'(declared acquisition metadata, not an image classifier)');print('Device: cpu; upstream component checkpoint hashes:',json.dumps(metadata['backend']['checkpoint_hashes']));print('Predicted pancreas volume:',metadata['prediction_measurements']['prediction_volume_ml'],'mL');print('Runtime through mask/metadata:',metadata['runtime_seconds']['total_until_metadata'],'seconds');return 0
