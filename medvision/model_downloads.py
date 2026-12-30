"""Download the registry's pinned public research checkpoints on demand."""
from pathlib import Path

from .registry import ROOT, file_digest, weights_path


class CheckpointUnavailable(Exception):
    """A checkpoint could not be made available."""


def can_download(model):
    provenance = model.get("provenance") or {}
    return bool(model.get("format") in {"torchvision_fracture", "torchvision_mobilenet_v3", "rfdetr_onnx"}
                and model.get("training_status") == "pretrained"
                and all(provenance.get(k) for k in
                        ("hub_repo", "hub_filename", "revision", "weights_sha256")))


def download_checkpoint(model, root=ROOT):
    existing = weights_path(model, root)
    if existing:
        return existing
    if not can_download(model):
        raise CheckpointUnavailable("No checkpoint download is configured.")
    provenance = model["provenance"]
    try:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=provenance["hub_repo"],
                                    filename=provenance["hub_filename"],
                                    revision=provenance["revision"], token=False))
        if file_digest(path) != provenance["weights_sha256"]:
            raise CheckpointUnavailable("The downloaded checkpoint does not match the recorded checksum.")
        resolved = weights_path(model, root)
        if not resolved:
            raise CheckpointUnavailable("The downloaded checkpoint could not be located in the cache.")
        return resolved
    except CheckpointUnavailable:
        raise
    except Exception:
        raise CheckpointUnavailable("The checkpoint download failed. Please try again later.") from None
