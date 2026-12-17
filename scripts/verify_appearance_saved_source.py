"""Read-only exact saved source/input verification; never submits anything."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from prepare_appearance_kaggle import configuration


def canonical_cells(notebook):
    return [(c["cell_type"], "".join(c["source"])) for c in notebook["cells"]]


def main(directory):
    directory = Path(directory)
    record_path = directory / "saved_operation_record.json"
    record = json.loads(record_path.read_text())
    meta = json.loads((directory / "kernel-metadata.json").read_text())
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = KaggleApi()
    api.authenticate()
    if api.config_values.get("username") != meta["id"].split("/")[0]:
        raise ValueError("Account mismatch")
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = meta["id"].split("/")
    with api.build_kaggle_client() as client:
        remote = client.kernels.kernels_api_client.get_kernel(request)
    saved = json.loads(remote.blob.source)
    version = record["response"]["versionNumber"]
    if (remote.metadata.current_version_number != version
            or canonical_cells(saved) != canonical_cells(json.loads((directory / meta["code_file"]).read_text()))
            or configuration(saved) != record["configuration"]
            or remote.metadata.is_private is not True or remote.metadata.enable_gpu is not True
            or remote.metadata.enable_internet is not True or remote.metadata.enable_tpu is True
            or set(remote.metadata.dataset_data_sources) != set(meta["dataset_sources"])
            or set(remote.metadata.kernel_data_sources) != set(meta["kernel_sources"])
            or remote.metadata.machine_shape != meta["machine_shape"]
            or remote.metadata.docker_image != meta["docker_image"]):
        raise ValueError("Saved source, version, environment or input attachments differ; inspect, never resubmit blindly")
    evidence = directory / "verified_remote_source"
    evidence.mkdir(exist_ok=True)
    (evidence / "saved_notebook.ipynb").write_text(remote.blob.source)
    (evidence / "metadata.json").write_text(remote.metadata.to_json(ignore_defaults=False))
    status = api.kernels_status(meta["id"])
    record.update(status="EXACT_SAVED_SOURCE_AND_ATTACHMENTS_VERIFIED", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  saved_version_number=version, remote_state=status.status.name,
                  remote_failure_message=status.failure_message,
                  downloaded_source_sha256=hashlib.sha256(remote.blob.source.encode()).hexdigest(),
                  cells_match=True, private_inputs_match=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(kernel=meta["id"], version=version, status=status.status.name,
                         failure=status.failure_message, cells_match=True, private_inputs_match=True), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
