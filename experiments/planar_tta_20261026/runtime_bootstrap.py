EXECUTE=True
if EXECUTE:
    import os, sys, subprocess, json
    from pathlib import Path
    os.environ['MPLCONFIGDIR'] = '/kaggle/working/.matplotlib'
    os.environ['MPLBACKEND'] = 'Agg'
    # Dependencies live outside Kaggle Output; each saved stage rebuilds this isolated runtime.
    RUNTIME_ROOT = Path('/tmp/pansegai-lc15-runtime')
    RUNTIME_PY = RUNTIME_ROOT / 'venv/bin/python'
    TOOLS = RUNTIME_ROOT / 'tools'
    UV_BIN = TOOLS / 'bin/uv'
    print('Notebook Python:', sys.version.split()[0])
    print('Creating isolated Python 3.12 runtime; the notebook Python is unchanged.')
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None); env.pop('PYTHONHOME', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    env.update({'UV_PYTHON_INSTALL_DIR':str(RUNTIME_ROOT/'managed-python'),
                'UV_PYTHON_BIN_DIR':str(RUNTIME_ROOT/'python-bin'),
                'UV_CACHE_DIR':str(RUNTIME_ROOT/'uv-cache'), 'UV_PYTHON_PREFERENCE':'only-managed'})
    if not UV_BIN.exists():
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-deps', '--target', str(TOOLS), 'uv==0.9.26'], check=True, env=env)
    subprocess.run([str(UV_BIN), 'python', 'install', '3.12.12'], check=True, env=env)
    if not RUNTIME_PY.exists():
        subprocess.run([str(UV_BIN), 'venv', '--python', '3.12.12', '--seed',
                        str(RUNTIME_ROOT/'venv')], check=True, env=env)
    python_probe = "import sys,json; print(json.dumps({'python':list(sys.version_info[:2]), 'full':sys.version}))"
    observed = json.loads(subprocess.run([str(RUNTIME_PY), '-c', python_probe], check=True, capture_output=True, text=True, env=env).stdout)
    print('Isolated Python:', observed)
    if observed['python'] != [3, 12]: raise RuntimeError('Isolated interpreter is not Python 3.12; stop here')
    CONSTRAINTS = RUNTIME_ROOT / 'dependency_constraints.txt'
    CONSTRAINTS.write_text('acvl_utils==0.2.6\nanyio==4.15.1\nargparse==1.4.0\nbatchgenerators==0.25.3\nbatchgeneratorsv2==0.3.5\nblosc2==4.1.2\ncertifi==2026.7.22\ncharset-normalizer==3.5.2\nclick==8.5.0\ncloudpickle==3.1.2\nconnected-components-3d==4.1.0\ncontourpy==1.4.0\ncuda-bindings==12.9.4\ncuda-pathfinder==1.6.0\ncycler==0.12.1\ndynamic_network_architectures==0.4.4\neinops==0.8.2\nfilelock==3.32.3\nfonttools==4.67.0\nfsspec==2026.7.0\nfuture==1.0.0\ngraphviz==0.21\nh11==0.16.0\nhf-xet==1.7.0\nhttpcore2==2.13.1\nhttpx2==2.13.1\nhuggingface_hub==2.2.0\nidna==3.20\nimagecodecs==2026.3.6\nimageio==2.38.1\njinja2==3.1.6\njoblib==1.6.0\nkiwisolver==1.5.1\nlazy-loader==0.6\nlinecache2==1.0.0\nmarkupsafe==3.0.3\nmatplotlib==3.11.2\nmpmath==1.3.0\nmsgpack==1.2.3\nnarwhals==2.27.1\nndindex==1.10.1\nnetworkx==3.6.1\nnibabel==5.4.2\nnnunetv2==2.8.1\nnumexpr==2.14.2\nnumpy==2.0.2\nnvidia-cublas-cu12==12.8.4.1\nnvidia-cuda-cupti-cu12==12.8.90\nnvidia-cuda-nvrtc-cu12==12.8.93\nnvidia-cuda-runtime-cu12==12.8.90\nnvidia-cudnn-cu12==9.10.2.21\nnvidia-cufft-cu12==11.3.3.83\nnvidia-cufile-cu12==1.13.1.3\nnvidia-curand-cu12==10.3.9.90\nnvidia-cusolver-cu12==11.7.3.90\nnvidia-cusparse-cu12==12.5.8.93\nnvidia-cusparselt-cu12==0.7.1\nnvidia-nccl-cu12==2.27.5\nnvidia-nvjitlink-cu12==12.8.93\nnvidia-nvshmem-cu12==3.4.5\nnvidia-nvtx-cu12==12.8.90\npackaging==26.3\npandas==3.0.6\npillow==12.3.0\npip==26.2.1\npyparsing==3.3.3\npython-dateutil==2.9.0.post0\npyyaml==6.0.3\nrequests==2.34.2\nsafetensors==0.8.0\nscikit-image==0.26.0\nscikit-learn==1.9.1\nscipy==1.16.3\nseaborn==0.13.2\nsetuptools==78.1.0\nsimpleitk==2.5.6\nsix==1.17.0\nsympy==1.14.0\nthreadpoolctl==3.7.0\ntifffile==2026.4.11\ntimm==1.0.22\ntorch==2.10.0+cu128\ntorchvision==0.25.0+cu128\ntqdm==4.70.1\ntraceback2==1.4.0\ntriton==3.6.0\ntruststore==0.10.5\ntyping_extensions==4.16.0\nunittest2==1.1.0\nurllib3==2.8.0\nyacs==0.1.8\n')
    subprocess.run([str(RUNTIME_PY), '-m', 'pip', 'install', '--disable-pip-version-check',
                    '--constraint', str(CONSTRAINTS), 'torch==2.10.0+cu128', 'torchvision==0.25.0+cu128', '--index-url', 'https://download.pytorch.org/whl/cu128'], check=True, env=env)
    subprocess.run([str(RUNTIME_PY), '-m', 'pip', 'install', '--disable-pip-version-check', '--constraint', str(CONSTRAINTS), 'torch==2.10.0+cu128', 'torchvision==0.25.0+cu128', *['nnunetv2==2.8.1', 'numpy==2.0.2', 'scipy==1.16.3', 'nibabel==5.4.2', 'blosc2==4.1.2', 'batchgenerators==0.25.3', 'batchgeneratorsv2==0.3.5', 'dynamic-network-architectures==0.4.4', 'imagecodecs==2026.3.6', 'acvl-utils==0.2.6']], check=True, env=env)
    subprocess.run([str(RUNTIME_PY), '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps', '-r', str(CONSTRAINTS)], check=True, env=env)
    probe = "import sys,json,torch,torchvision; print(json.dumps({'python':list(sys.version_info[:2]), 'python_full':sys.version, 'torch':torch.__version__, 'cuda':torch.version.cuda, 'torchvision':torchvision.__version__, 'gpu_enabled':torch.cuda.is_available()}))"
    observed = json.loads(subprocess.run([str(RUNTIME_PY), '-c', probe], check=True, capture_output=True, text=True, env=env).stdout)
    print('Inference runtime:', observed)
    if observed['python'] != [3, 12] or observed['torch'] != '2.10.0+cu128' or observed['cuda'] != '12.8' or observed['torchvision'] != '0.25.0+cu128':
        raise RuntimeError('Recorded training runtime could not be restored: ' + str(observed))
    if not observed['gpu_enabled']: raise RuntimeError('GPU is not accessible from isolated runtime; enable T4 before continuing')
    subprocess.run([str(RUNTIME_PY), '-c', "import numpy, scipy, imagecodecs, torch; from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer; print('Runtime imports PASS; NumPy', numpy.__version__)"] , check=True, env=env)
    subprocess.run([str(RUNTIME_PY), '-m', 'pip', 'check'], check=True, env=env)
    Path('/kaggle/working/lc15_runtime_provision.json').write_text(json.dumps({'strategy':'isolated runtime, native notebook unchanged', 'uv':'0.9.26','runtime_python':str(RUNTIME_PY),'training_runtime':observed,'notebook_python':sys.version},indent=2))
    print('Section 1 complete. Sections 3 and 4 will launch with', RUNTIME_PY)

else:
    print('Template only: set EXECUTE=True in section 1 and enable T4 to run this stage.')

