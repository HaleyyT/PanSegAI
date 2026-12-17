from types import SimpleNamespace
import pytest

from pansegai.inference.cpu_prediction import sequential_cpu_prediction
from pansegai.inference.cpu_prediction import mapped_cpu_checkpoints


def fixture_module():
    class Predictor:
        device = SimpleNamespace(type='cpu')

        def predict_from_files_sequential(self, *args, **kwargs):
            return args, kwargs

    return SimpleNamespace(nnUNetPredictor=Predictor)


def test_sequential_adapter_preserves_file_arguments_and_restores_class():
    module = fixture_module()
    original = module.nnUNetPredictor
    with sequential_cpu_prediction(module) as profile:
        predictor = module.nnUNetPredictor()
        assert isinstance(predictor, original)
        args, options = predictor.predict_from_files(
            [['scan.nii.gz']], ['result'], save_probabilities=True,
            overwrite=False, num_processes_preprocessing=2,
            num_processes_segmentation_export=1,
            folder_with_segs_from_prev_stage='previous',
        )
        assert args == ([['scan.nii.gz']], ['result'])
        assert options == dict(save_probabilities=True, overwrite=False,
                               folder_with_segs_from_prev_stage='previous')
        assert profile['preprocessing_multiprocessing'] is False
        assert profile['export_multiprocessing'] is False
        assert profile['model_recipe_changed'] is False
    assert module.nnUNetPredictor is original


@pytest.mark.parametrize('options', [dict(num_parts=2), dict(part_id=1),
    dict(use_cropped_logits_resampling=True), dict(unknown=False)])
def test_unsupported_options_fail_closed_and_restore(options):
    module = fixture_module()
    original = module.nnUNetPredictor
    with pytest.raises(ValueError, match='Unsupported sequential'):
        with sequential_cpu_prediction(module):
            module.nnUNetPredictor().predict_from_files('in', 'out', **options)
    assert module.nnUNetPredictor is original


def test_sequential_adapter_refuses_gpu():
    module = fixture_module()
    with sequential_cpu_prediction(module):
        predictor = module.nnUNetPredictor()
        predictor.device = SimpleNamespace(type='cuda')
        with pytest.raises(ValueError, match='requires CPU'):
            predictor.predict_from_files('in', 'out')


def test_mapping_is_scoped_to_verified_cpu_checkpoint_paths(tmp_path):
    root=tmp_path/'weights'
    checkpoint=root/'task'/'checkpoint_final.pth'
    calls=[]
    original=lambda *args,**kwargs:calls.append((args,kwargs))
    torch=SimpleNamespace(load=original)
    with mapped_cpu_checkpoints(torch,root):
        torch.load(checkpoint,map_location='cpu',weights_only=False)
        torch.load(tmp_path/'checkpoint_final.pth',map_location='cpu')
        torch.load(checkpoint,map_location='cuda')
        torch.load(root/'other.pth',map_location='cpu')
        assert calls[0][1]==dict(map_location='cpu',weights_only=False,mmap=True)
        assert all('mmap' not in options for args,options in calls[1:])
        with pytest.raises(ValueError,match='requires memory mapping'):
            torch.load(checkpoint,map_location='cpu',mmap=False)
    assert torch.load is original


def test_mapping_restores_loader_after_failure(tmp_path):
    def fail(*args,**kwargs):raise OSError('fixture')
    torch=SimpleNamespace(load=fail)
    with pytest.raises(OSError):
        with mapped_cpu_checkpoints(torch,tmp_path):
            torch.load(tmp_path/'checkpoint_final.pth',map_location='cpu')
    assert torch.load is fail
