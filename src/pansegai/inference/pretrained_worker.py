"""One isolated CPU comparator process with all network and download paths blocked."""
from pathlib import Path
import json
import os
import socket
import sys
from .pretrained import load_binding
from .cpu_prediction import sequential_cpu_prediction, mapped_cpu_checkpoints

def main(argv=None):
    bundle,work,modality=sys.argv[1:] if argv is None else argv;binding,root=load_binding(bundle,modality);work=Path(work)
    def deny_network(event,args):
        if event in {'socket.connect','socket.sendto'}:
            unix_family=getattr(socket,'AF_UNIX',None)
            if unix_family is not None and args[0].family==unix_family:return
        if event in {'socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto'}:raise PermissionError('Packaged comparator network access is disabled.')
    sys.addaudithook(deny_network);config=work/'configuration';config.mkdir();(config/'config.json').write_text(json.dumps({'totalseg_id':'pansegai_offline_course','send_usage_stats':False,'prediction_counter':0}));os.environ.update(TOTALSEG_HOME_DIR=str(config),TOTALSEG_WEIGHTS_PATH=str(root/'weights'),nnUNet_compile='false')
    import torch
    torch.set_num_threads(2)
    import totalsegmentator.libs as libs
    import totalsegmentator.python_api as api
    import totalsegmentator.nnunet as nn
    from joblib import parallel_config
    allowed=set(binding['task_ids'][modality]+([298] if modality=='CT' else []))
    def require_cached(task_id):
        if task_id not in allowed or not list((root/'weights').glob(f'Dataset{task_id:03d}_*')):raise ValueError('A required upstream task is not pre-provisioned; downloads are disabled.')
    libs.download_pretrained_weights=require_cached
    if hasattr(api,'download_pretrained_weights'):api.download_pretrained_weights=require_cached
    if hasattr(nn,'download_pretrained_weights'):nn.download_pretrained_weights=require_cached
    settings={**binding['fixed_settings'],'task':binding['tasks'][modality]}
    with sequential_cpu_prediction(nn) as cpu_execution, parallel_config(backend='threading'), mapped_cpu_checkpoints(torch, root/'weights'):
        cpu_execution['joblib_resampling_backend']='threading'
        cpu_execution['checkpoint_cpu_storage']='memory_mapped_hash_verified_files'
        print('CPU execution: sequential preprocessing and export; original model recipe retained.', flush=True)
        api.totalsegmentator(input=work/'image.nii.gz',output=work,**settings)
    task_ids=binding['task_ids'][modality];checkpoints={name:digest for name,digest in binding['files'].items() if name.endswith('checkpoint_final.pth') and any(name.startswith(f'Dataset{task:03d}_') for task in task_ids)}
    (work/'backend.json').write_text(json.dumps({'name':'totalsegmentator','package_version':'2.18.0','task':binding['tasks'][modality],'modality':modality,'settings':settings,'checkpoint_hashes':checkpoints,'training_exposure':'UNKNOWN_PRETRAINING_EXPOSURE','network':'DENIED','usage_telemetry':False,'inference_extent':'full scan','runtime_CPU_profile':binding['new_CPU_package_profile'],'cpu_execution':cpu_execution,'earlier_GPU_comparator_result_not_relabelled_as_this_CPU_run':True},indent=2)+'\n');return 0
if __name__=='__main__':raise SystemExit(main())
