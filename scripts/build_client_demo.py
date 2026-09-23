#!/usr/bin/env python3
"""Build a portable local demo kit, retaining the complete frozen model inventory."""
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from pansegai.cli.demo import check_model
from pansegai.inference.fold2 import validate_fold2_demo_request, validate_fold2_demo_reference

p = argparse.ArgumentParser(description=__doc__)
for name in ('model-bundle', 'protocol-manifest', 'image', 'reference', 'wheel', 'output'):
    p.add_argument('--' + name, type=Path, required=True)
a = p.parse_args()
repo = Path(__file__).resolve().parents[1]
check_model(a.model_bundle, a.protocol_manifest)
verified = validate_fold2_demo_request(input_path=a.image, model_root=a.model_bundle,
    protocol_manifest=a.protocol_manifest, case_id='pancreas_004')
validate_fold2_demo_reference(a.reference, verified.manifest_row)
root = a.output.resolve()
archive = Path(str(root) + '.zip')
if root.exists() or archive.exists():
    p.error('Choose a new output name; existing kits are preserved.')
root.mkdir(parents=True)
shutil.copytree(a.model_bundle, root/'model')
shutil.copy2(a.protocol_manifest, root/'manifest.csv')
(root/'packages').mkdir()
shutil.copy2(a.wheel, root/'packages'/a.wheel.name)
(root/'demo/image').mkdir(parents=True)
(root/'demo/reference').mkdir(parents=True)
shutil.copy2(a.image, root/'demo/image/pancreas_004.nii.gz')
shutil.copy2(a.reference, root/'demo/reference/pancreas_004.nii.gz')
for name in ('setup_demo.py', 'run_demo.py', 'START_HERE.md'):
    shutil.copy2(repo/'scripts/client_demo'/name, root/name)
shutil.copy2(repo/'docs/deployment/client_cli.md', root/'CLI_GUIDE.md')
shutil.copy2(repo/'docs/deployment/clean_install_walkthrough.md', root/'CLEAN_INSTALL.md')
(root/'pansegai.json').write_text(json.dumps({'schema_version':1,'model_bundle':'model','protocol_manifest':'manifest.csv'},indent=2)+'\n')
revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
(root/'RELEASE.json').write_text(json.dumps({'package':'pansegai','version':'0.3.1','source_commit':revision,
    'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()),
    'target_mapping':{'0':0,'1':1,'2':1},'fold':2,'dependencies_downloaded_during_setup':True},indent=2)+'\n')
files = sorted(x for x in root.rglob('*') if x.is_file())
checksums = ''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+x.relative_to(root).as_posix()+'\n' for x in files)
(root/'SHA256SUMS.txt').write_text(checksums)
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for path in sorted(x for x in root.rglob('*') if x.is_file()):
        z.write(path,Path(root.name)/path.relative_to(root))
print(archive)
