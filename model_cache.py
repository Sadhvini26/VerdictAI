"""Resolve complete local Hugging Face snapshots before trying the network."""

from pathlib import Path

from huggingface_hub import snapshot_download


def model_source(model_name: str, *, embedding: bool = False) -> str:
    """Use cached weights when available, retaining the configured model ID.

    Loading from a snapshot path avoids Hugging Face metadata requests on every
    run. A partial cache falls back to the model ID so an online run can finish
    downloading it.
    """
    candidate = Path(model_name).expanduser()
    if candidate.is_dir():
        return str(candidate)
    try:
        snapshot = Path(snapshot_download(model_name, local_files_only=True))
    except (FileNotFoundError, OSError, ValueError):
        return model_name
    required = {"config.json"}
    if embedding:
        required.add("modules.json")
    weights = ("model.safetensors", "pytorch_model.bin")
    if all((snapshot / name).is_file() for name in required) and any(
        (snapshot / name).is_file() for name in weights
    ):
        return str(snapshot)
    return model_name
