"""Conservative video projections from completed runs of the same settings."""
from __future__ import annotations

import hashlib
import json
import time

from .config import ROOT

BENCHMARKS = ROOT / ".cache" / "runpod" / "benchmarks.json"


def selected_frames(info: dict, section: dict) -> int:
    try:
        total = int(str(info.get("frames", "0")).replace(",", ""))
        fps = float(str(info.get("frame_rate", "0")).split()[0])
        if section.get("enabled"):
            selected = max(0, round((float(section["end"]) - float(section["start"])) * fps))
            return min(total, selected) if total > 0 else selected
        return total
    except (ValueError, TypeError, KeyError, IndexError):
        return 0


def benchmark_key(stage: str, settings: dict, info: dict, worker: dict) -> str:
    values = settings.get(stage, {})
    keys = {
        "cleanup": ("ai_descratch", "ai_descratch_height", "ai_chunk_frames", "devignette", "dearchive", "dearchive_height"),
        "colour": ("method", "processing_height"),
        "upscale": ("method", "target_width", "target_height"),
    }.get(stage, ())
    options = {key: values.get(key) for key in keys}
    if stage == "upscale":
        options.update({key: value for key, value in values.items() if key.startswith("flashvsr_") and key != "flashvsr_seed"})
    if stage == "cleanup":
        options["watermark_mask"] = bool(values.get("watermark_mask"))
    context = {"stage": stage, "options": options, "resolution": info.get("resolution"),
               "profile": settings.get("cloud", {}).get("intermediate_format"),
               "gpu": worker.get("gpu_name") or settings.get("cloud", {}).get("runpod_gpu_types")}
    return hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()


def load_benchmarks() -> dict:
    try:
        return json.loads(BENCHMARKS.read_text())
    except (OSError, ValueError):
        return {}


def record_success(stage: str, settings: dict, info: dict, section: dict, worker: dict, elapsed: float) -> None:
    frames = selected_frames(info, section)
    if stage not in {"cleanup", "colour", "upscale"} or settings.get(stage, {}).get("compute") != "runpod" or frames <= 0 or elapsed <= 0:
        return
    data = load_benchmarks()
    data[benchmark_key(stage, settings, info, worker)] = {
        "stage": stage, "frames": frames, "seconds": elapsed, "recorded_at": time.time(),
        "gpu": worker.get("gpu_name"), "resolution": info.get("resolution"),
    }
    BENCHMARKS.parent.mkdir(parents=True, exist_ok=True)
    partial = BENCHMARKS.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(BENCHMARKS)


def video_projection(settings: dict, info: dict, section: dict, worker: dict) -> dict:
    frames = selected_frames(info, section)
    global_values = settings.get("global", {})
    stages = [stage for stage, default in (("cleanup", "false"), ("colour", "true"), ("upscale", "false"))
              if str(global_values.get("colorize" if stage == "colour" else stage, default)).lower() == "true"
              and settings.get(stage, {}).get("compute") == "runpod"]
    records = load_benchmarks()
    missing, seconds = [], 0.0
    for stage in stages:
        sample = records.get(benchmark_key(stage, settings, info, worker))
        if not sample or not sample.get("frames"):
            missing.append(stage)
        else:
            seconds += sample["seconds"] * frames / sample["frames"]
    result = {"frames": frames, "complete": bool(stages) and frames > 0 and not missing, "missing": missing,
              "detail": "Planning range from matching GPU, resolution and model settings, scaled by frame count. Startup and transfer times vary. Excludes reference creation, local finishing and storage; not a completion guarantee."}
    if result["complete"]:
        rate = (worker.get("cost") or {}).get("hourly_compute_usd")
        result.update(seconds_low=seconds * .8, seconds_high=seconds * 1.4)
        if rate is not None:
            result.update(compute_usd_low=seconds * .8 * rate / 3600, compute_usd_high=seconds * 1.4 * rate / 3600)
    return result
