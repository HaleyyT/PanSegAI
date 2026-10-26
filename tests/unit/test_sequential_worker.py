"""Verify CPU execution selects upstream sequential IO and keeps recipe settings."""
import pytest

from pansegai.inference import sequential_worker


@pytest.mark.parametrize('disable_tta', [False, True])
def test_official_sequential_api_preserves_fold_checkpoint_and_tta(monkeypatch, disable_tta):
    import nnunetv2.inference.predict_from_raw_data as upstream
    calls = {}

    class Predictor:
        def __init__(self, **kwargs):
            calls['settings'] = kwargs

        def initialize_from_trained_model_folder(self, model, **kwargs):
            calls['model'] = model
            calls['initialization'] = kwargs

        def predict_from_files_sequential(self, source, destination, **kwargs):
            calls['prediction'] = (source, destination, kwargs)

    monkeypatch.setattr(upstream, 'nnUNetPredictor', Predictor)
    monkeypatch.setattr(sequential_worker, 'version', lambda _: '2.8.1')
    args = ['-i', 'input', '-o', 'output', '--model-folder', 'model', '-f', '2',
            '-chk', 'checkpoint_final.pth', '-device', 'cpu', '-npp', '1', '-nps', '1',
            '-d', '901', '-c', '3d_fullres', '-tr', 'nnUNetTrainer_100epochs', '-p', 'nnUNetPlans']
    assert sequential_worker.main(args + (['--disable_tta'] if disable_tta else [])) == 0
    assert calls['initialization'] == {'use_folds': (2,), 'checkpoint_name': 'checkpoint_final.pth'}
    settings = calls['settings']
    assert settings['tile_step_size'] == 0.5 and settings['use_gaussian'] is True
    assert settings['use_mirroring'] is (not disable_tta)
    assert str(settings['device']) == 'cpu'
    assert calls['prediction'] == ('input', 'output', {'save_probabilities': False, 'overwrite': True})
