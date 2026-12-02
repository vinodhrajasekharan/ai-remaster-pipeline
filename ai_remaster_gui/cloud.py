from __future__ import annotations

"""Cloud routing shared by the GUI.

The GUI deliberately keeps provider credentials in the machine-local settings file.  A project
bundle may contain the selected route, but never the keys used to execute it.
"""

from pathlib import Path
import os
import time
import urllib.error
import urllib.request

from .config import ROOT, SCRIPTS, SETTINGS_FILE


CLOUD_STAGE_KEYS = {
    "cleanup", "stabilize", "outpaint", "shots", "references", "colour",
    "recomp", "audio", "upscale",
}

SECRET_SETTING_KEYS = {
    "openai_api_key",
    "runpod_api_key",
    # Keep protecting credentials written by feature branches even when this
    # branch does not expose their provider UI.
    "minimax_api_key",
    "kie_api_key",
    "huggingface_token",
}

DEFAULT_HIGH_MEMORY_GPU_TYPES = (
    "NVIDIA H100 PCIe,NVIDIA H100 SXM,NVIDIA A100 80GB PCIe,"
    "NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA L40S,"
    "NVIDIA RTX 6000 Ada Generation,NVIDIA A40,NVIDIA RTX A6000"
)


def high_memory_gpu_types(configured: str) -> str:
    """Keep configured 48 GB+ cards for 1080p LTX, excluding common 24/32 GB choices."""
    values = [item.strip() for item in str(configured or "").split(",") if item.strip()]
    low_memory_markers = ("4090", "5090", "RTX PRO 4500")
    suitable = [item for item in values if not any(marker.lower() in item.lower() for marker in low_memory_markers)]
    return ",".join(suitable) or DEFAULT_HIGH_MEMORY_GPU_TYPES


def stage_uses_runpod(stage_key: str, values: dict[str, str]) -> bool:
    return values.get("compute", "local") == "runpod"


def wrap_runpod_command(
    command: list[str],
    *,
    stage_key: str,
    expected_outputs: list[str],
    cloud: dict[str, str],
) -> list[str]:
    wrapped = [
        command[0], "-u", str(SCRIPTS / "runpod_stage.py"),
        "--stage", stage_key,
        "--settings-file", str(SETTINGS_FILE),
        "--pod-id", cloud.get("runpod_pod_id", ""),
        "--gpu-types", cloud.get(
            "runpod_gpu_types",
            "NVIDIA RTX PRO 4500 Blackwell,NVIDIA GeForce RTX 5090,NVIDIA RTX 6000 Ada Generation,NVIDIA L40S,NVIDIA A40,NVIDIA RTX A6000,NVIDIA GeForce RTX 4090",
        ),
        "--image", cloud.get("runpod_image", "runpod/pytorch:1.0.3-cu1300-torch291-ubuntu2404"),
        "--storage-mode", cloud.get("runpod_storage_mode", "network"),
        "--volume-gb", cloud.get("runpod_volume_gb", "100"),
        "--data-center-id", cloud.get("runpod_data_center_id", "EU-RO-1"),
        "--idle-minutes", cloud.get("runpod_idle_minutes", "0"),
    ]
    if cloud.get("runpod_network_volume_id", ""):
        wrapped.extend(["--network-volume-id", cloud["runpod_network_volume_id"]])
    for output in expected_outputs:
        if output:
            wrapped.extend(["--expected-output", output])
    wrapped.extend(["--", *command])
    return wrapped


def wrap_master_command(command: list[str], outputs: list[str], profile: str) -> list[str]:
    wrapped = [command[0], "-u", str(SCRIPTS / "master_encode.py"), "--profile", profile]
    for output in outputs:
        if output:
            wrapped.extend(["--output", output])
    wrapped.extend(["--", *command])
    return wrapped


def stop_runpod_pod(api_key: str, pod_id: str) -> None:
    """Request a worker stop, including when it is idle between GUI stages."""
    import json

    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    try:
        request = urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod_id}", headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            pod = json.load(response)
        if pod.get("status") in {"EXITED", "TERMINATED"}:
            return
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return  # The worker was already deleted in the RunPod console.
        raise
    request = urllib.request.Request(
        f"https://api.runpod.io/v2/pods/{pod_id}/action",
        data=b'{"action":"stop"}',
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AI-Remaster-Pipeline/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        response.read()
    for attempt in range(5):
        request = urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod_id}", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                pod = json.load(response)
            if pod.get("status") in {"EXITED", "TERMINATED"}:
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return
            raise
        if attempt < 4:
            time.sleep(1)
    raise RuntimeError("Stop was accepted but the worker has not confirmed it stopped yet")


def runpod_api_key(cloud: dict[str, str]) -> str:
    """Allow 1Password-injected credentials without saving them in GUI settings."""
    return str(cloud.get("runpod_api_key", "") or os.environ.get("RUNPOD_API_KEY", "")).strip()


def is_workspace_path(path: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(ROOT.resolve(strict=False))
        return True
    except (OSError, ValueError):
        return False
