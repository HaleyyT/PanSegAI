"""Input validation and output-path checks for CT inference."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from pansegai.evaluation.geometry import validate_nifti_geometry


def load_nifti_image(path: Path) -> nib.Nifti1Image | nib.Nifti2Image:
    """Read a real-valued 3D NIfTI image with valid spatial geometry.

    These checks do not establish that an image is actually a CT scan.
    """
    path = path.expanduser().absolute()

    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Input must be a .nii or .nii.gz file.")

    if not path.is_file():
        raise ValueError(f"Input file does not exist or is not a file: {path}")

    try:
        # Rejected uploads must be removable on Windows even while an error
        # traceback retains the validation frame. A memmap holds the file open.
        image = nib.load(path, mmap=False)

    except Exception as exc:
        raise ValueError(f"Could not read input image: {path}: {exc}") from exc

    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Input must be a NIfTI image.")

    if ((image.ndim != 3) or (any(size < 1 for size in image.shape))):
        raise ValueError(f"Input must be a non-empty 3D image; got {image.shape}.")

    if image.get_data_dtype().kind not in "iuf":
        raise ValueError("Input voxels must contain real numeric values.")

    affine = image.affine

    if ((affine is None) or (not np.isfinite(affine).all())):
        raise ValueError("Input affine must contain finite values.")

    if (np.linalg.matrix_rank(affine[:3, :3]) != 3):
        raise ValueError("Input affine must be invertible.")

    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)

    if ((not np.isfinite(spacing).all()) or (np.any(spacing <= 0))):
        raise ValueError("Input voxel spacing must be finite and positive.")
    affine_spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.allclose(spacing, affine_spacing, atol=1e-4, rtol=1e-5):
        raise ValueError('Input header spacing conflicts with its affine; repair acquisition geometry upstream rather than guessing.')
    directions = affine[:3, :3] / affine_spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4, rtol=0):
        raise ValueError('Sheared/non-orthogonal input grid is unsupported for inference; supply a verified regular acquisition grid.')

    # Read the payload as well as the header, without filling NiBabel's cache.
    try:
        data = np.asanyarray(image.dataobj)

    except Exception as exc:
        raise ValueError(f"Could not read input voxels: {path}: {exc}") from exc

    if not np.isfinite(data).all():
        raise ValueError("Input voxels contain NaN or infinite values.")

    return image


def load_ct_image(path: Path) -> nib.Nifti1Image | nib.Nifti2Image:
    """Validated 3D volume; modality is declared, not inferred from intensities."""
    return load_nifti_image(path)


def load_mri_image(path: Path) -> nib.Nifti1Image | nib.Nifti2Image:
    """MRI T2 numeric/geometry validation, without HU checks or intensity scaling."""
    image = load_nifti_image(path)
    data = np.asanyarray(image.dataobj)
    if float(np.max(data)) <= float(np.min(data)):
        raise ValueError("MRI image must have a nonconstant intensity range.")
    return image


def validate_output_paths(input_path: Path, output_path: Path, *, overwrite: bool = False,) -> tuple[Path, Path]:
    """Return mask and JSON paths without creating or changing files.

    The output directory must already exist. A mask named pancreas.nii.gz or pancreas.nii gets the companion metadata file pancreas.json.
    """
    source = input_path.expanduser().resolve()
    output = output_path.expanduser().absolute()

    if not source.is_file():
        raise ValueError(f"Input file does not exist or is not a file: {source}")

    if output.name.lower().endswith(".nii.gz"):
        metadata = output.with_name(output.name[:-7] + ".json")

    elif output.name.lower().endswith(".nii"):
        metadata = output.with_name(output.name[:-4] + ".json")

    else:
        raise ValueError("Output must be a .nii or .nii.gz file.")

    if not output.parent.is_dir():
        raise ValueError(f"Create the output directory first: {output.parent}")

    for target in (output, metadata):
        if target.is_symlink():
            raise ValueError(f"Output must not be a symbolic link: {target}")

        if (target.resolve() == source):
            raise ValueError("Output must not replace the input scan.")

        if target.exists():
            if not target.is_file():
                raise ValueError(f"Output path is not a regular file: {target}")

            if target.samefile(source):
                raise ValueError("Output must not replace the input scan.")

            if not overwrite:
                raise ValueError(f"Output exists; use --overwrite to replace it: {target}")

    return output, metadata


def normalise_binary_mask(prediction: nib.Nifti1Image | nib.Nifti2Image, reference: nib.Nifti1Image | nib.Nifti2Image,) -> nib.Nifti1Image | nib.Nifti2Image:
    """Validate and materialise a binary mask on the reference grid."""
    return normalise_label_mask(prediction, reference, allowed_labels={0, 1})


def normalise_label_mask(
    prediction: nib.Nifti1Image | nib.Nifti2Image,
    reference: nib.Nifti1Image | nib.Nifti2Image,
    *,
    allowed_labels: set[int] | frozenset[int],
) -> nib.Nifti1Image | nib.Nifti2Image:
    """Validate and materialise a discrete label map on the reference grid.

    ``allowed_labels`` is declared by the backend/model contract. Keeping this
    check here means a multiclass exploratory model cannot silently be written
    as a binary pancreas mask, and a binary model cannot accidentally emit an
    unknown class.
    """
    validate_nifti_geometry(prediction, reference)

    try:
        data = np.asanyarray(prediction.dataobj)

    except Exception as exc:
        raise ValueError(f"Could not read prediction voxels: {exc}") from exc

    if data.dtype.kind not in "biuf":
        raise ValueError("Prediction voxels must contain real numeric values.")

    if not np.isfinite(data).all():
        raise ValueError("Prediction mask must contain only finite values.")

    labels = np.unique(data)

    if (not allowed_labels) or (0 not in allowed_labels):
        raise ValueError("Allowed prediction labels must include background label 0.")

    if not np.isin(labels, sorted(allowed_labels)).all():
        if set(allowed_labels) == {0, 1}:
            raise ValueError(
                "Prediction must be binary with labels 0 and 1; "
                f"got {labels[:10].tolist()}."
            )
        raise ValueError(
            "Prediction contains labels outside the backend contract; "
            f"allowed={sorted(allowed_labels)}, got={labels[:10].tolist()}."
        )

    discrete = np.asarray(data, dtype=np.uint8).copy()
    mask = reference.__class__(discrete, reference.affine.copy(),)

    spatial_unit, time_unit = reference.header.get_xyzt_units()
    mask.header.set_xyzt_units(spatial_unit, time_unit)

    validate_nifti_geometry(mask, reference)
    return mask
