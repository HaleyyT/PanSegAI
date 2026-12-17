"""Use nnU-Net's sequential file API inside the isolated CPU comparator worker."""
from contextlib import contextmanager
from pathlib import Path
import os


CPU_EXECUTION = {
    'profile': 'pinned-library-sequential-files-v1',
    'preprocessing_multiprocessing': False,
    'export_multiprocessing': False,
    'model_recipe_changed': False,
    'torch_cpu_threads': 2,
}


@contextmanager
def sequential_cpu_prediction(nnunet_module):
    """Scope the adapter to this worker; never patch installed library files.

    Only the full-scan, single-part CPU call made by the pinned comparator is
    supported. Unexpected options fail rather than silently changing inference.
    """
    original = nnunet_module.nnUNetPredictor

    class SequentialCPUPredictor(original):
        def predict_from_files(
            self, list_of_lists_or_source_folder,
            output_folder_or_list_of_truncated_output_files,
            save_probabilities=False, overwrite=True,
            num_processes_preprocessing=1, num_processes_segmentation_export=1,
            folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0,
            **options,
        ):
            device = getattr(self, 'device', None)
            if getattr(device, 'type', device) != 'cpu':
                raise ValueError('Sequential comparator execution requires CPU.')
            if num_parts != 1 or part_id != 0 or options:
                raise ValueError('Unsupported sequential comparator prediction options.')
            # TotalSegmentator resets this to cpu_count() before constructing
            # the predictor. Honour the packaged two-thread CPU execution budget.
            import torch
            torch.set_num_threads(2)
            return self.predict_from_files_sequential(
                list_of_lists_or_source_folder,
                output_folder_or_list_of_truncated_output_files,
                save_probabilities=save_probabilities, overwrite=overwrite,
                folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage,
            )

    nnunet_module.nnUNetPredictor = SequentialCPUPredictor
    try:
        yield CPU_EXECUTION.copy()
    finally:
        nnunet_module.nnUNetPredictor = original


@contextmanager
def mapped_cpu_checkpoints(torch_module, weights_root):
    """Map only the already hash-verified CPU checkpoints in this worker."""
    original = torch_module.load
    root = Path(weights_root).resolve()

    def load(source, *args, **kwargs):
        if isinstance(source, (str, os.PathLike)):
            path = Path(source).resolve()
            if (path.name == 'checkpoint_final.pth' and path.is_relative_to(root)
                    and kwargs.get('map_location') == 'cpu'):
                if kwargs.get('mmap', True) is not True:
                    raise ValueError('CPU checkpoint profile requires memory mapping.')
                kwargs['mmap'] = True
        return original(source, *args, **kwargs)

    torch_module.load = load
    try:
        yield
    finally:
        torch_module.load = original
