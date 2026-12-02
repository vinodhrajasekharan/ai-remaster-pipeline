from __future__ import annotations

import json
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ai_remaster_gui import worker_status as status
from ai_remaster_gui import cloud
import runpod_stage


class WorkerStatusTests(unittest.TestCase):
    def test_live_cost_is_estimated_separately_from_delayed_billing(self):
        pod = {"status":"RUNNING", "cost": .60, "runtime":{"uptime":1800}, "gpu":{}}
        reported = {"records":[], "metadata":{"totals":{"totalAmount":0}}}
        with (mock.patch.object(status, '_BILLING', {}),
              mock.patch.object(runpod_stage, 'api_request', side_effect=[pod, reported])):
            data = status.probe_worker('test-key', 'worker123456')
        self.assertAlmostEqual(data['cost']['session_compute_estimate_usd'], .30)
        self.assertFalse(data['cost']['has_records'])

    def test_stop_does_not_claim_success_while_worker_remains_running(self):
        responses = [io.BytesIO(b'{"status":"RUNNING"}'), io.BytesIO(b'{}')]
        responses.extend(io.BytesIO(b'{"status":"RUNNING"}') for _ in range(5))
        with (mock.patch.object(cloud.urllib.request, "urlopen", side_effect=responses),
              mock.patch.object(cloud.time, "sleep"),
              self.assertRaisesRegex(RuntimeError, "has not confirmed")):
            cloud.stop_runpod_pod("test-key", "worker123456")

    def test_stop_already_stopped_worker_is_idempotent(self):
        with mock.patch.object(cloud.urllib.request, "urlopen", return_value=io.BytesIO(b'{"status":"EXITED"}')) as request:
            cloud.stop_runpod_pod("test-key", "worker123456")
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0].get_method(), "GET")

    def test_stop_running_worker_uses_v2_stop_action(self):
        with mock.patch.object(cloud.urllib.request, "urlopen", side_effect=[io.BytesIO(b'{"status":"RUNNING"}'), io.BytesIO(b'{}'), io.BytesIO(b'{"status":"EXITED"}')]) as request:
            cloud.stop_runpod_pod("test-key", "worker123456")
        action = request.call_args_list[1].args[0]
        self.assertEqual(action.full_url, "https://api.runpod.io/v2/pods/worker123456/action")
        self.assertEqual(action.get_method(), "POST")
        self.assertEqual(json.loads(action.data), {"action": "stop"})

    def test_stopped_worker_has_no_stale_metrics_or_ssh_probe(self):
        with (mock.patch.object(runpod_stage, "api_request", return_value={"status": "EXITED", "gpu": {"id": "A40"}}),
              mock.patch.object(status.subprocess, "run") as probe):
            data = status.probe_worker("test-key", "worker123456")
        self.assertEqual(data["status"], "EXITED")
        self.assertFalse(data["connected"])
        self.assertNotIn("metrics", data)
        probe.assert_not_called()

    def test_worker_probe_uses_remote_metrics(self):
        pod = {"status": "RUNNING", "gpu": {"id": "NVIDIA A40"},
               "ssh": {"direct": {"host": "127.0.0.1", "port": 22}}}
        metrics = {"hostname": "worker-machine", "cpu": 12, "gpu": 88,
                   "gpu_name": "NVIDIA A40", "ram_total": 1000, "ram_used": 500,
                   "vram_total": 2000, "vram_used": 1500}
        with (mock.patch.object(runpod_stage, "api_request", return_value=pod),
              mock.patch.object(Path, "is_file", return_value=True),
              mock.patch.object(status.subprocess, "run", return_value=mock.Mock(stdout=json.dumps(metrics)))):
            data = status.probe_worker("test-key", "worker123456")
        self.assertTrue(data["connected"])
        self.assertEqual(data["metrics"]["gpu"]["percent"], 88)
        self.assertEqual(data["metrics"]["vram"]["percent"], 75)
        self.assertNotIn("test-key", json.dumps(data))

    def test_status_refresh_is_nonblocking(self):
        with (mock.patch.object(status, "_CACHE", {}), mock.patch.object(status, "_PENDING", set()),
              mock.patch.object(status, "runpod_api_key", return_value="test-key"),
              mock.patch.object(status.threading, "Thread") as thread):
            data = status.worker_status({"runpod_pod_id": "worker123456"})
            status.worker_status({"runpod_pod_id": "worker123456"})
        self.assertEqual(data["status"], "CONNECTING")
        thread.assert_called_once()
        thread.return_value.start.assert_called_once()
