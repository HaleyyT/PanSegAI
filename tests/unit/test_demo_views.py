"""Tests for static multi-slice research-demo rendering."""

from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.demo import (
    live_binary_metrics,
    map_reference_labels,
    per_class_dice,
    render_demo_views,
)


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    affine = np.diag([0.8, 0.8, 2.5, 1.0])
    image = tmp_path / "ct.nii.gz"
    raw_reference = tmp_path / "raw_label.nii.gz"
    prediction = tmp_path / "prediction.nii.gz"
    intensity = np.linspace(-100, 200, 12 * 13 * 14, dtype=np.float32).reshape(12, 13, 14)
    labels = np.zeros(intensity.shape, dtype=np.uint8)
    labels[3:8, 4:9, 3:8] = 1
    labels[5:7, 5:8, 6:10] = 2
    predicted = labels.copy()
    predicted[5:7, 5:8, 6:10] = 1
    nib.save(nib.Nifti1Image(intensity, affine), image)
    nib.save(nib.Nifti1Image(labels, affine), raw_reference)
    nib.save(nib.Nifti1Image(predicted, affine), prediction)
    return image, raw_reference, prediction


def test_maps_raw_labels_and_renders_multiclass_views(tmp_path: Path) -> None:
    image, raw_reference, prediction = _write_inputs(tmp_path)
    mapped = map_reference_labels(
        reference_path=raw_reference,
        image_path=image,
        target_mapping={"0": 0, "1": 1, "2": 2},
        output_path=tmp_path / "mapped.nii.gz",
    )
    assert set(np.unique(np.asanyarray(nib.load(mapped).dataobj))) == {0, 1, 2}
    metrics = per_class_dice(prediction, mapped, {0, 1, 2})
    assert set(metrics["per_class_dice"]) == {"1", "2"}
    artifacts = render_demo_views(
        image_path=image,
        prediction_path=prediction,
        reference_path=mapped,
        output_dir=tmp_path / "views",
        title="Synthetic multiclass demo",
        target_name="original labels",
        label_names={1: "pancreas", 2: "tumour"},
    )
    assert artifacts.html_path.is_file()
    assert artifacts.manifest_path.is_file()
    assert artifacts.axial_path.is_file()
    assert artifacts.coronal_path.is_file()
    assert artifacts.sagittal_path.is_file()
    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
    assert manifest["render_style"] == {
        "prediction": "solid purple contour",
        "reference": "dashed turquoise contour",
    }


def test_union_mapping_removes_tumour_as_a_separate_class(tmp_path: Path) -> None:
    image, raw_reference, prediction = _write_inputs(tmp_path)
    mapped = map_reference_labels(
        reference_path=raw_reference,
        image_path=image,
        target_mapping={"0": 0, "1": 1, "2": 1},
        output_path=tmp_path / "union.nii.gz",
    )
    assert set(np.unique(np.asanyarray(nib.load(mapped).dataobj))) == {0, 1}


def test_live_metrics_are_physical_and_do_not_invent_nsd_tolerance(tmp_path: Path) -> None:
    """One-case demo metrics retain physical units and evaluation-v1 boundaries."""
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    prediction = np.zeros((6, 6, 6), dtype=np.uint8)
    reference = np.zeros_like(prediction)
    reference[1, 1, 1] = 1
    prediction[1, 1, 1] = 1
    prediction[4, 4, 4] = 1
    prediction_path = tmp_path / "prediction.nii.gz"
    reference_path = tmp_path / "reference.nii.gz"
    nib.save(nib.Nifti1Image(prediction, affine), prediction_path)
    nib.save(nib.Nifti1Image(reference, affine), reference_path)

    metrics = live_binary_metrics(prediction_path, reference_path)

    assert metrics["dice"] == pytest.approx(2.0 / 3.0)
    assert metrics["iou"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["reference_volume_ml"] == pytest.approx(0.024)
    assert metrics["prediction_volume_ml"] == pytest.approx(0.048)
    assert metrics["false_positive_volume_ml"] == pytest.approx(0.024)
    assert metrics["false_negative_volume_ml"] == pytest.approx(0.0)
    assert metrics["predicted_component_count"] == 2
    assert metrics["largest_false_positive_component_ml"] == pytest.approx(0.024)
    assert metrics["nsd"] is None
    assert metrics["nsd_status"] == "NOT_CONFIGURED_EVALUATION_V1_NO_PROSPECTIVE_TOLERANCE"


@pytest.mark.parametrize('empty', [False, True])
def test_prediction_measurements_need_no_reference(tmp_path, empty):
    from pansegai.inference.demo import prediction_metrics
    mask = np.zeros((6, 6, 6), dtype=np.uint8)
    if not empty:
        mask[1, 1, 1] = 1
        mask[4, 4, 4] = 1
    path = tmp_path / 'prediction.nii.gz'
    nib.save(nib.Nifti1Image(mask, np.diag([2., 3., 4., 1.])), path)
    result = prediction_metrics(path)
    assert result['prediction_volume_ml'] == pytest.approx(0 if empty else 0.048)
    assert result['predicted_foreground_voxels'] == (0 if empty else 2)
    assert result['predicted_component_count'] == (0 if empty else 2)
    assert not {'dice', 'precision', 'iou', 'hd95_mm', 'reference_volume_ml'}.intersection(result)


def test_component_volume_threshold_is_diagnostic_and_never_modifies_mask(tmp_path):
    from pansegai.inference.demo import prediction_metrics
    import hashlib
    data=np.zeros((20,20,20),dtype=np.uint8);data[1:4,1:4,1:4]=1;data[8:18,8:18,8:18]=1
    path=tmp_path/'mask.nii.gz';nib.save(nib.Nifti1Image(data,np.diag([2.,2.,2.,1.])),path)
    before=hashlib.sha256(path.read_bytes()).hexdigest();m=prediction_metrics(path)
    assert m['small_component_count']==1 and m['small_component_volume_ml']==pytest.approx(.216)
    assert m['largest_component_volume_ml']==8 and m['component_diagnostic_only']
    assert before==hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):prediction_metrics(path,minimum_component_volume_ml=0)


def test_static_prediction_contour_is_above_reference():
    import matplotlib.pyplot as plt
    from pansegai.inference.demo import _draw_slice
    mask=np.zeros((5,5,3),dtype=np.uint8);mask[1:4,1:4,:]=1
    figure,axis=plt.subplots()
    try:
        _draw_slice(axis,np.zeros(mask.shape),mask,mask,plane_axis=2,index=1,limits=(0,1),colours={1:'#9b72ff'})
        assert axis.collections[0].get_zorder()>axis.collections[1].get_zorder()
    finally:plt.close(figure)
