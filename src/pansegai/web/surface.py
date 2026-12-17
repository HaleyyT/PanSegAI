"""On-demand 3D views of completed masks; independent of model inference."""
import json
from pathlib import Path
import re
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from pansegai.visualization.surface import SurfaceLimitError, build_surface, standalone_html

# Shared by CT/MRI apps in this process; large surfaces are never built in parallel.
_surface_slot = BoundedSemaphore(1)


def mount_surface_routes(app: FastAPI, outputs: Path) -> None:
    def surface(job_id: str) -> dict:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', job_id):
            raise HTTPException(404, 'Saved result not found.')
        folder = outputs / job_id
        if folder.resolve().parent != outputs.resolve():
            raise HTTPException(404, 'Saved result not found.')
        mask, metadata = folder / 'prediction.nii.gz', folder / 'prediction.json'
        if not mask.is_file() or not metadata.is_file() or mask.is_symlink() or metadata.is_symlink():
            raise HTTPException(404, 'Saved mask or its provenance is unavailable.')
        if not _surface_slot.acquire(blocking=False):
            raise HTTPException(409, 'Another 3D surface is being prepared. Try again shortly.')
        try:
            record = json.loads(metadata.read_text(encoding='utf-8'))
            expected = record.get('output', {}).get('sha256')
            if not isinstance(expected, str) or not re.fullmatch(r'[a-f0-9]{64}', expected):
                raise ValueError('Saved mask has no recorded output SHA-256; 3D view refused.')
            return build_surface(mask, expected_sha256=expected)
        except SurfaceLimitError as exc:
            raise HTTPException(413, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(400, f'Could not prepare the 3D mask: {exc}') from exc
        finally:
            _surface_slot.release()

    @app.get('/api/results/{job_id}/surface')
    def surface_json(job_id: str) -> dict:
        return surface(job_id)

    @app.get('/api/results/{job_id}/surface.html', response_class=HTMLResponse)
    def surface_download(job_id: str) -> HTMLResponse:
        return HTMLResponse(standalone_html(surface(job_id)), headers={
            'Content-Disposition': f'attachment; filename="pansegai-3d-{job_id}.html"',
            'Cache-Control': 'no-store',
        })
