"""Nonblocking, read-only telemetry for the saved RunPod worker."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse

from .cloud import runpod_api_key
from .config import ROOT, SCRIPTS
from .system_status import memory_payload, utilization_payload

_LOCK = threading.Lock()
_CACHE: dict = {}
_PENDING: set[str] = set()
_BILLING: dict = {}
POLL_SECONDS = 15

# Use the image's Python, so status works even while the worker venv is installing.
_PROBE = r'''
import json, socket, subprocess, time, sys
from pathlib import Path
data={'hostname':socket.gethostname()}
try:
    group=Path('/sys/fs/cgroup')
    def usage():
        return int(dict(line.split() for line in (group/'cpu.stat').read_text().splitlines())['usage_usec'])
    quota, period=(group/'cpu.max').read_text().split()
    cpus=float(quota)/float(period) if quota!='max' else float(sys.argv[1])
    a=usage(); start=time.monotonic(); time.sleep(.2); b=usage(); elapsed=time.monotonic()-start
    if cpus>0: data['cpu']=round(100*(b-a)/(elapsed*1000000*cpus))
    total=(group/'memory.max').read_text().strip()
    if total!='max':
        data.update(ram_total=int(total),ram_used=int((group/'memory.current').read_text()))
except Exception:
    pass
try:
    r=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=3)
    name,util,used,total=[v.strip() for v in r.stdout.splitlines()[0].split(',')]
    data.update(gpu_name=name,gpu=int(util),vram_used=int(used)*1048576,vram_total=int(total)*1048576)
except Exception:
    pass
print(json.dumps(data))
'''


def probe_worker(key: str, pod_id: str) -> dict:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from runpod_stage import api_request, pod_ready, ssh_base

    pod = api_request(key, "GET", f"/pods/{pod_id}")
    status = str(pod.get("status", "UNKNOWN"))
    result = {
        "id": pod_id, "status": status, "connected": False,
        "url": f"https://console.runpod.io/pods?id={pod_id}",
        "gpu_name": str(pod.get("gpu", {}).get("id", "")),
        "data_center": str(pod.get("dataCenterId", "")),
        "sampled_at": time.time(),
    }
    rate = float(pod.get("cost") or 0)
    uptime = float((pod.get("runtime") or {}).get("uptime") or 0)
    result["cost"] = {
        "hourly_compute_usd": rate,
        "active_hourly_compute_usd": rate if status == "RUNNING" else 0,
        "session_seconds": uptime if status == "RUNNING" else None,
        "session_compute_estimate_usd": rate * uptime / 3600 if status == "RUNNING" else None,
        "detail": "Compute estimate from this session's uptime and current rate; storage is additional. Provider billing may be delayed.",
    }
    billing = _BILLING.get(pod_id, {})
    if time.monotonic() - billing.get("at", 0) >= 60:
        try:
            query = {"podId": pod_id, "bucketSize": "day"}
            if pod.get("createdAt"):
                query["startTime"] = pod["createdAt"]
            response = api_request(key, "GET", "/billing/pods?" + urllib.parse.urlencode(query))
            totals = response.get("metadata", {}).get("totals", {})
            billing = {"at": time.monotonic(), "reported_total_usd": totals.get("totalAmount"),
                       "reported_compute_usd": totals.get("gpuAmount"), "reported_disk_usd": totals.get("diskAmount"),
                       "has_records": bool(response.get("records"))}
        except Exception:
            billing = {"at": time.monotonic(), "unavailable": True}
        _BILLING[pod_id] = billing
    result["cost"].update({k: v for k, v in billing.items() if k != "at"})
    ready = pod_ready(pod)
    ssh_key = ROOT / ".cache" / "runpod" / "id_ed25519"
    if ready and ssh_key.is_file():
        try:
            response = subprocess.run(
                [*ssh_base(ssh_key, *ready), "python3 -c " + shlex.quote(_PROBE)
                 + " " + shlex.quote(str(pod.get("gpu", {}).get("vcpuCount", 0)))],
                capture_output=True, text=True, check=True, timeout=7,
            )
            data = json.loads(response.stdout)
            result.update(connected=True, hostname=data.get("hostname", ""), gpu_name=data.get("gpu_name", result["gpu_name"]))
            stats = {}
            for name in ("cpu", "gpu"):
                if data.get(name) is not None:
                    stats[name] = utilization_payload(name.upper(), data[name], "RunPod worker utilization")
            for name in ("ram", "vram"):
                total, used = data.get(name + "_total"), data.get(name + "_used")
                if total and used is not None:
                    stats[name] = memory_payload(name.upper(), used, total, round(100 * used / total))
            stats["cuda"] = {"available": bool(data.get("gpu_name")), "detail": result["gpu_name"]}
            result["metrics"] = stats
        except Exception:
            result["detail"] = "Worker is running; telemetry connection unavailable."
    return result


def worker_status(cloud: dict) -> dict:
    pod_id = str(cloud.get("runpod_pod_id", "")).strip()
    key = runpod_api_key(cloud)
    if not re.fullmatch(r"[a-z0-9]{8,64}", pod_id) or not key:
        return {}
    with _LOCK:
        cached = _CACHE.get(pod_id, {})
        if pod_id not in _PENDING and time.monotonic() - cached.get("at", 0) >= POLL_SECONDS:
            _PENDING.add(pod_id)
            threading.Thread(target=_refresh, args=(key, pod_id), daemon=True).start()
        return dict(cached.get("data", {"id": pod_id, "status": "CONNECTING", "connected": False,
                                          "url": f"https://console.runpod.io/pods?id={pod_id}"}))


def _refresh(key: str, pod_id: str) -> None:
    try:
        data = probe_worker(key, pod_id)
    except Exception:
        data = {"id": pod_id, "status": "UNAVAILABLE", "connected": False,
                "url": f"https://console.runpod.io/pods?id={pod_id}",
                "detail": "Could not read RunPod status; check the console before assuming billing stopped."}
    with _LOCK:
        _CACHE[pod_id] = {"at": time.monotonic(), "data": data}
        _PENDING.discard(pod_id)


def invalidate_worker_status(pod_id: str) -> None:
    with _LOCK:
        _CACHE.pop(pod_id, None)
