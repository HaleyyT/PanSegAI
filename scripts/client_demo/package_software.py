"""Build a small GitHub software ZIP; checkpoints and dependency caches stay on Drive."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tomllib
import zipfile


def required_support_files(root: Path) -> set[str]:
    """Keep the published regression suite's small, authentic source evidence."""
    manifest = json.loads((root / 'tests/release_support_manifest.json').read_text(encoding='utf-8'))
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Missing release test-support manifest.')
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix not in {'.md', '.csv', '.json', '.ipynb'}:
            raise ValueError('Unsafe test-support artifact: ' + name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Missing or changed test-support artifact: ' + name)
    return set(files)


def include_source_path(name: str, support: set[str]) -> bool:
    proof = {'reports/validation/client_qa_20261029.json',
             'reports/validation/client_model_handover_20261028.json',
             'reports/validation/viewer_layout_20261028.json',
             'reports/validation/software_asset_distribution_20261028.json'}
    if name in support or name in proof:
        return True
    if name.startswith(('analysis/', 'notebooks/', 'reports/')):
        return False
    return not name.startswith('docs/') or name.startswith(('docs/deployment/', 'docs/recording/'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error('Choose a new output path; earlier releases are preserved.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True):
        parser.error('Commit the reviewed source before packaging.')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    version = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
    pin = root / 'releases/assets/client-assets-20261028.1.json'
    asset = json.loads(pin.read_text())
    prefix = f'pansegai-software-{version}/'
    source = []
    support = required_support_files(root)
    for name in subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0'):
        if not name:
            continue
        if not include_source_path(name, support):
            continue
        if name.endswith(('.pth', '.ckpt', '.pt', '.onnx')):
            parser.error('Model bytes must not enter a software release: ' + name)
        if name.endswith(('.nii', '.nii.gz', '.dcm', '.dicom')) and name not in {'prototype/assets/ct_scan.nii.gz', 'prototype/assets/pancreas_mask.nii.gz'}:
            parser.error('New medical volumes must remain in private assets: ' + name)
        path = root / name
        if path.is_file():
            source.append((name, path))
    metadata = {'schema_version': 1, 'software_version': version, 'source_commit': commit,
                'asset_version': asset['asset_version'],
                'asset_manifest_sha256': hashlib.sha256(pin.read_bytes()).hexdigest(),
                'asset_download': asset['distribution']['url'],
                'distribution': 'Software on private GitHub; pinned checkpoints/configs/private demo materials/cache reused from Restricted Drive.',
                'existing_small_repository_demo_fixtures': ['prototype/assets/ct_scan.nii.gz', 'prototype/assets/pancreas_mask.nii.gz'],
                'private_final_models_or_new_clinical_demo_volumes_included': False,
                'source_files': len(source), 'archival_research_reports_figures_lecture_material_excluded': True, 'full_client_acceptance': False,
                'instructions': 'docs/deployment/software_and_private_assets.md'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in source:
            archive.write(path, prefix + name)
        archive.writestr(prefix + 'SOFTWARE_RELEASE.json', json.dumps(metadata, indent=2) + '\n')
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(set(archive.namelist())) == len(source) + 1
    with output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    output.with_suffix(output.suffix + '.sha256').write_text(f'{digest}  {output.name}\n')
    receipt = {**metadata, 'archive': output.name, 'archive_bytes': output.stat().st_size, 'archive_sha256': digest, 'CRC_and_unique_members': 'PASS'}
    output.with_suffix('.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
