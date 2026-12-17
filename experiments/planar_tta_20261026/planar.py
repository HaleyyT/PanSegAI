"""Development-only, fixed-checkpoint mirroring ablation. Never trains a model."""
from pathlib import Path
import argparse, csv, hashlib, importlib.metadata, inspect, json, os, shutil, sys, time

HERE = Path(__file__).resolve().parent

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.name not in {'handoff.json','source_inventory.json'}}

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

def planned_axes(spacing, original):
    """Spacing is already in nnU-Net's transposed model coordinates."""
    require(len(spacing) == 3 and all(float(s) > 0 for s in spacing), 'Invalid planned spacing')
    require(tuple(original) == (0, 1, 2), 'Expected the registered full-mirroring checkpoint')
    ordered = sorted(range(3), key=lambda i: spacing[i], reverse=True)
    require(ordered[0] == 0 and spacing[0] > 1.5*spacing[ordered[1]],
            'The prospectively specified unique coarse model axis is not axis 0; stop, no axis search')
    return (0, 1, 2), (1, 2)

def model_path(input_root, protocol):
    name = protocol['checkpoint_path_suffix']
    candidates = [p for p in Path(input_root).rglob('checkpoint_final.pth') if str(p).endswith(name)]
    matched = [p for p in candidates if sha(p) == protocol['checkpoint_sha256']]
    require(len(matched) == 1, 'Attach exactly one registered checkpoint output; verify private-input access')
    return matched[0]

def set_paths(dataset, output):
    os.environ.update(nnUNet_preprocessed=str(dataset.parent), nnUNet_results=str(output/'model_runtime'),
                      nnUNet_raw=str(output/'raw_placeholder'), nnUNet_compile='false',
                      nnUNet_n_proc_DA='2', OMP_NUM_THREADS='2')

def materialize_dataset(dataset, task, protocol_hash, out):
    """Byte-identical local arrays avoid the previously observed remote-array IO problem."""
    seal = inventory(dataset)
    local = Path('/tmp')/('pansegai_planar_'+task+'_'+protocol_hash[:12])/dataset.name
    require(not local.exists(), 'Preserve existing local dataset; use a fresh session')
    needed = sum((dataset/name).stat().st_size for name in seal)
    require(shutil.disk_usage('/tmp').free > needed*1.3, 'Insufficient local scratch disk')
    shutil.copytree(dataset, local)
    require(inventory(local) == seal, 'Local dataset copy differs from the verified source')
    import blosc2
    arrays = sorted(local.rglob('*.b2nd'))
    for index, path in enumerate(arrays, 1):
        array = blosc2.open(urlpath=str(path), mode='r', dparams={'nthreads':1})
        array[tuple(slice(0,1) for _ in array.shape)]
        if index % 50 == 0 or index == len(arrays):
            print('LOCAL_ARRAY_READ_PASS',index,'/',len(arrays),flush=True)
    write(out/'local_input_audit.json', {'byte_identical':True,'files':seal,'bytes':needed,
          'array_count':len(arrays),'source':str(dataset),'local':str(local),'protected_cases_used':0})
    return local

def prepare(task, input_root, out):
    protocol = json.loads((HERE/'protocols'/(task+'.json')).read_text())
    expected = json.loads((HERE/'source_inventory.json').read_text())
    require(inventory(HERE) == expected, 'Experiment source inventory changed')
    require(not out.exists(), 'Preserve previous output; use a new session')
    out.mkdir(parents=True)
    vendor = HERE/('vendor_'+task.lower()); sys.path.insert(0, str(vendor))
    if task == 'CT':
        import preflight
        pre = preflight.run(input_root, out)
        require(pre['training_payload_inventory_sha256'] == protocol['training_payload_inventory_sha256'],
                'CT preprocessing payload differs from the audited standard200')
        dataset = Path(pre['dataset_root']); ids = pre['validation_ids']
        plans = json.loads((dataset/'nnUNetPlans.json').read_text())
    else:
        import mri_contract
        root, dataset = mri_contract.source(input_root)
        ids = mri_contract.anchors()['val']
        pre = {'source_root':str(root),'dataset_root':str(dataset),'validation_ids':ids,'locked_cases_used':0}
        write(out/'preflight.json', pre)
        plans = json.loads((dataset/'nnUNetPlans.json').read_text())
    require(len(ids) == protocol['validation_cases'] and len(set(ids)) == len(ids), 'Exact DEV membership required')
    checkpoint = model_path(input_root, protocol)
    protocol_hash = sha(HERE/'protocols'/(task+'.json'))
    dataset = materialize_dataset(dataset, task, protocol_hash, out)
    set_paths(dataset, out)
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    require(importlib.metadata.version('nnunetv2') == '2.8.1', 'nnUNet version changed')
    observed = hashlib.sha256(inspect.getsource(nnUNetTrainer.perform_actual_validation).encode()).hexdigest()
    require(observed == protocol['validation_method_sha256'], 'Upstream validation implementation changed')
    require(torch.cuda.is_available(), 'Enable GPU T4 before running this notebook')
    require(torch.cuda.get_device_name(0) == 'Tesla T4', 'Use the registered Tesla T4 GPU')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(cp['current_epoch'] == protocol['completed_epochs'] and cp['init_args']['fold'] == 0,
            'Wrong checkpoint budget or fold')
    require(cp['trainer_name'] == protocol['trainer_name'], 'Wrong trainer identity')
    require(all(torch.isfinite(v).all() for v in cp['network_weights'].values()), 'Nonfinite model weights')
    axes = planned_axes(plans['configurations']['3d_fullres']['spacing'], cp['inference_allowed_mirroring_axes'])
    environment = {'python':list(sys.version_info[:2]), 'gpu':torch.cuda.get_device_name(0),
                   'packages':{name:importlib.metadata.version(name) for name in protocol['packages']}}
    require(environment['python'] == [3, 12], 'Use the pinned isolated Python3.12 runtime')
    require(environment['packages'] == protocol['packages'], 'Pinned inference runtime differs')
    cfg = {'task':task, 'experiment':protocol['experiment'], 'protocol_sha256':sha(HERE/'protocols'/(task+'.json')),
           'checkpoint':str(checkpoint), 'checkpoint_sha256':sha(checkpoint), 'dataset':str(dataset),
           'preflight':pre, 'validation_ids':sorted(ids), 'environment':environment,
           'axes':{'control':list(axes[0]), 'candidate':list(axes[1])}, 'source_inventory':expected,
           'protected_cases_used':0, 'training_started':False}
    write(out/'config.json', cfg)
    print('PREFLIGHT_PASS', task, len(ids), 'DEV cases; same checkpoint; full versus planar TTA; zero training/protected cases', flush=True)
    return cfg, protocol

def infer_arm(cfg, protocol, out, arm):
    import torch
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
    if cfg['task'] == 'CT':
        from budget_trainers import nnUNetTrainer_PanSegAIBudget200 as Trainer
    else:
        from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs as Trainer
    dataset = Path(cfg['dataset'])
    constructor_plans = json.loads((dataset/'nnUNetPlans.json').read_text())
    constructor_plans['continue_training'] = False  # Runtime constructor flag; no plan file or model fitting changes.
    trainer = Trainer(constructor_plans, '3d_fullres', 0,
                      json.loads((dataset/'dataset.json').read_text()), device=torch.device('cuda', 0))
    checkpoint = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    if cfg['task'] == 'CT':
        trainer.experiment_identity = checkpoint['budget_resume']['experiment_identity']
    trainer.initialize(); trainer.load_checkpoint(cfg['checkpoint'])
    trainer.dataset_class = infer_dataset_class(trainer.preprocessed_dataset_folder)
    trainer.inference_allowed_mirroring_axes = tuple(cfg['axes'][arm])
    trainer.output_folder = str(out/arm); Path(trainer.output_folder).mkdir(exist_ok=False)
    require(set(trainer.do_split()[1]) == set(cfg['validation_ids']), 'Trainer split differs from frozen DEV IDs')
    started = time.monotonic()
    trainer.perform_actual_validation(save_probabilities=False)
    require(all(torch.equal(value.detach().cpu(), checkpoint['network_weights'][key])
                for key, value in trainer.network.state_dict().items()),
            'Inference changed model weights or buffers')
    predictions = out/arm/'validation'
    require({p.name[:-7] for p in predictions.glob('*.nii.gz')} == set(cfg['validation_ids']), 'Incomplete predictions; retain failure')
    require(sha(Path(cfg['checkpoint'])) == cfg['checkpoint_sha256'], 'Input checkpoint changed')
    write(out/(arm+'_inference.json'), {'checkpoint_sha256':cfg['checkpoint_sha256'], 'axes':cfg['axes'][arm],
          'tile_step_size':0.5, 'gaussian':True, 'postprocessing':'NONE', 'elapsed_seconds':time.monotonic()-started,
          'prediction_hashes':{p.name[:-7]:sha(p) for p in sorted(predictions.glob('*.nii.gz'))}})
    del trainer; torch.cuda.empty_cache()

def evaluate(cfg, protocol, out):
    if cfg['task'] == 'CT':
        import evaluate_pilot
        # Reuse the frozen shared CT scorer and original five-field gate.
        config = {'input_root':cfg['input_root'], 'source_repository_commit':protocol['source_commit']}
        write(out/'experiment_config.json', config)
        for arm in ('control','candidate'):
            write(out/(arm+'_completed.json'), {'run_dir':str((out/arm).resolve()),
                  'initial_state_sha256':protocol['initial_state_sha256'], 'trainer':protocol['trainer_name']})
            # The evaluator binds checkpoint identity; preserve the same immutable input bytes in each arm.
            shutil.copyfile(cfg['checkpoint'], out/arm/'checkpoint_final.pth')
        result = evaluate_pilot.run(out)
    else:
        import mri_contract
        from metrics import score, summarise
        refs = Path(cfg['dataset'])/'gt_segmentations'; rows = []
        for case in cfg['validation_ids']:
            row = {'case_id':case, 'source':case.split('_')[0]}
            try:
                for arm in ('control','candidate'):
                    row[arm] = score(out/arm/'validation'/(case+'.nii.gz'), refs/(case+'.nii.gz'))
                row['status'] = 'OK'
            except Exception as exc:
                row.update(status='FAILED', error=str(exc))
            rows.append(row)
        result = {'experiment':protocol['experiment'], 'rows':rows, 'gate':mri_contract.gate(rows),
                  'protected_cases_used':0, 'training_started':False,
                  'summaries':{a:summarise([r[a] for r in rows if r['status']=='OK']) for a in ('control','candidate')}}
        write(out/'paired_evaluation.json', result)
    write(out/'decision.json', result)
    return result

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--task',choices=['CT','MRI'],required=True)
    parser.add_argument('--input-root',type=Path,default=Path('/kaggle/input'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(); cfg, protocol = prepare(args.task,args.input_root,args.out)
    cfg['input_root'] = str(args.input_root); write(args.out/'config.json',cfg)
    for arm in ('control','candidate'):
        infer_arm(cfg,protocol,args.out,arm)
    result = evaluate(cfg,protocol,args.out)
    write(args.out/'handoff.json',{'experiment':protocol['experiment'], 'task':args.task,
          'stage':'PAIRED_INFERENCE_COMPLETE', 'source_inventory':cfg['source_inventory'],
          'checkpoint_sha256':cfg['checkpoint_sha256'], 'protected_cases_used':0, 'files':inventory(args.out)})
    print('PAIRED_INFERENCE_COMPLETE',json.dumps(result.get('gate',result).get('status')),flush=True)

if __name__ == '__main__':
    main()
