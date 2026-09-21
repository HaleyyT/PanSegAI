"""Render axial slices from a completed CT inference job."""
from io import BytesIO
import re

import nibabel as nib
import numpy as np
from PIL import Image
from fastapi import HTTPException, Response


def prepare_viewer(ct, output):
    nib.save(ct, output / "input.nii.gz")
    canonical = nib.as_closest_canonical(ct)
    count = int(canonical.shape[2])
    return {"slice_count": count, "initial_slice": count // 2}


def register_viewer_routes(app):
    @app.get("/api/volume/{job_id}/{index}")
    def axial_slice(job_id: str, index: int):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise HTTPException(404, "Unknown job.")
        root = app.state.output_root / job_id
        if not all((root / name).is_file() for name in (
            "input.nii.gz", "prediction.nii.gz", "metrics.json"
        )):
            raise HTTPException(404, "Completed volume is unavailable.")

        ct = nib.as_closest_canonical(nib.load(root / "input.nii.gz"))
        mask = nib.as_closest_canonical(nib.load(root / "prediction.nii.gz"))
        if not 0 <= index < ct.shape[2]:
            raise HTTPException(400, "Slice index is outside this volume.")

        # RAS axial view: anterior at top, patient right on image left.
        image_slice = np.flipud(np.asarray(ct.dataobj[:, :, index]).T)
        mask_slice = np.flipud(np.asarray(mask.dataobj[:, :, index]).T) > 0

        # Fixed abdominal CT display window: centre 50 HU, width 400 HU.
        gray = np.clip((image_slice + 150.0) / 400.0, 0, 1)
        rgb = np.repeat((gray * 255)[..., None], 3, axis=2)
        rgb[mask_slice] = (
            0.55 * rgb[mask_slice] + 0.45 * np.array([255, 65, 65])
        )
        picture = Image.fromarray(rgb.astype(np.uint8))

        sx, sy = ct.header.get_zooms()[:2]
        physical_width = ct.shape[0] * sx
        physical_height = ct.shape[1] * sy
        scale = 640 / max(physical_width, physical_height)
        picture = picture.resize(
            (max(1, round(physical_width * scale)),
             max(1, round(physical_height * scale))),
            Image.Resampling.BILINEAR,
        )
        buffer = BytesIO()
        picture.save(buffer, format="PNG")
        return Response(
            buffer.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )
