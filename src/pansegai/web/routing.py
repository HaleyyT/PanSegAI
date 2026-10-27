"""One local UI with explicitly bound, isolated CT and MRI inference routes."""
from pathlib import Path
from threading import Lock
import json
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .app import create_fold2_app

PREFIXES={'CT':'/ct','MRI_T2':'/mri'}

def create_routed_app(config_path:Path,*,output_root:Path):
    config_path=config_path.expanduser().resolve();config=json.loads(config_path.read_text())
    if config.get('schema_version')!=1 or not isinstance(config.get('routes'),dict) or not config['routes'] or not set(config['routes'])<=set(PREFIXES):raise ValueError('Routing config requires schema_version1 and explicit CT/MRI_T2 routes.')
    default=config.get('default_modality',next(iter(config['routes'])))
    if default not in config['routes']:raise ValueError('Default modality must have a configured route.')
    root=Path(__file__).resolve().parent/'static'
    if not root.is_dir():root=Path(__file__).resolve().parents[3]/'prototype'
    app=FastAPI(title='PanSegAI CT and MRI research inference');children={};shared=Lock()
    allowed={'model_bundle','protocol_manifest','mri_release_policy','device','disable_tta','preprocessing_workers','export_workers','inference_strategy'}
    for modality,profile in config['routes'].items():
        if not isinstance(profile,dict) or set(profile)-allowed or not {'model_bundle','protocol_manifest'}<=set(profile):raise ValueError('Route requires a model bundle and protocol manifest; unknown settings are refused.')
        if modality=='CT' and profile.get('mri_release_policy'):raise ValueError('CT route cannot use an MRI policy.')
        if profile.get('device','cpu') not in ({'cpu','cuda','auto'} if modality=='MRI_T2' else {'cpu','cuda','auto','mps'}):raise ValueError('Unsupported route device.')
        def path(name):
            value=Path(profile[name]).expanduser();return value.resolve() if value.is_absolute() else (config_path.parent/value).resolve()
        for key in ['preprocessing_workers','export_workers']:
            if key in profile and (isinstance(profile[key],bool) or not isinstance(profile[key],int) or profile[key]<1):raise ValueError('Worker counts must be positive integers.')
        if 'disable_tta' in profile and not isinstance(profile['disable_tta'],bool):raise ValueError('disable_tta must be true or false.')
        child=create_fold2_app(model_root=path('model_bundle'),protocol_manifest=path('protocol_manifest'),output_root=output_root/modality,
            device=profile.get('device','cpu'),disable_tta=profile.get('disable_tta',False if (path('model_bundle')/'frozen_model.json').is_file() else modality=='MRI_T2' and bool(profile.get('mri_release_policy'))),
            mri_review=modality=='MRI_T2',mri_release_policy=path('mri_release_policy') if profile.get('mri_release_policy') else None,
            preprocessing_workers=profile.get('preprocessing_workers',1),export_workers=profile.get('export_workers',1),shared_inference_lock=shared,
            default_inference_strategy=profile.get('inference_strategy','single'))
        children[modality]=child;app.mount(PREFIXES[modality],child)
    app.mount('/assets',StaticFiles(directory=root/'assets'),name='assets')
    @app.get('/',include_in_schema=False)
    @app.get('/live.html',include_in_schema=False)
    def index():return FileResponse(root/'live.html')
    @app.get('/live.js',include_in_schema=False)
    def javascript():return FileResponse(root/'live.js')
    @app.get('/live.css',include_in_schema=False)
    def stylesheet():return FileResponse(root/'live.css')
    @app.get('/surface.js',include_in_schema=False)
    def surface_javascript():return FileResponse(root/'surface.js',media_type='text/javascript')
    @app.get('/surface.css',include_in_schema=False)
    def surface_stylesheet():return FileResponse(root/'surface.css',media_type='text/css')
    @app.get('/healthz')
    def health():
        status={key:child.state.readiness() for key,child in children.items()}
        return {'ready':any(value['ready'] for value in status.values()),'default_modality':default,'modality_routes':{key:PREFIXES[key] for key in children},'routes':status,'shared_inference_limit':1}
    return app
