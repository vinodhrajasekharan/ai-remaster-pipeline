from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import runpod_stage  # noqa: E402


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return b'{"id":"pod-1"}'


class RunPodAPIRequestTests(unittest.TestCase):
    def test_job_archive_ignores_long_prose_argument(self) -> None:
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(runpod_stage, "SOURCE_ITEMS", ()):
            archive = Path(folder) / "job.zip"
            runpod_stage.make_job_archive([sys.executable, "--prompt", "A detailed video prompt. " * 60], archive)
            self.assertTrue(archive.is_file())

    def test_manifest_source_comment_is_included_in_job_assets(self) -> None:
        with tempfile.TemporaryDirectory(dir=runpod_stage.ROOT) as folder_text:
            folder = Path(folder_text)
            source = folder / "source.mkv"
            source.write_bytes(b"video")
            manifest = folder / "shots.csv"
            manifest.write_text(f"# source_video={source.relative_to(runpod_stage.ROOT)}\nenabled,start_frame,end_frame\ntrue,0,250\n")
            self.assertIn(source, runpod_stage.referenced_manifest_files(manifest))

    def test_requests_use_v2_and_bearer_auth(self) -> None:
        with mock.patch.object(runpod_stage.urllib.request, "urlopen", return_value=_Response()) as call:
            runpod_stage.api_request("test-token", "POST", "/pods/pod-1/action", {"action": "stop"})
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.runpod.io/v2/pods/pod-1/action")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(json.loads(request.data), {"action": "stop"})

    def test_stopped_worker_with_stale_ssh_is_not_ready(self) -> None:
        pod = {"status": "EXITED", "ssh": {"direct": {"host": "127.0.0.1", "port": 2200}}}
        self.assertIsNone(runpod_stage.pod_ready(pod))

    def test_failed_pod_fails_polling_immediately(self) -> None:
        args = mock.Mock(pod_id="failed", network_volume_id="", api_key="secret", settings_file="")
        with (
            mock.patch.object(runpod_stage, "api_request", return_value={"id": "failed", "status": "ERROR"}),
            mock.patch.object(runpod_stage, "remember_pod_id"),
            mock.patch.object(runpod_stage.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "terminal state ERROR"),
        ):
            runpod_stage.wait_for_pod(args, "public-key")
        sleep.assert_not_called()

    def test_ssh_failure_still_stops_billed_worker(self) -> None:
        args = mock.Mock(api_key="secret", command=["python", "job.py"], pod_id="pod-1", idle_minutes=0)
        with (
            mock.patch.object(runpod_stage, "load_local_cloud_secrets"),
            mock.patch.object(runpod_stage, "ensure_network_volume"),
            mock.patch.object(runpod_stage, "ensure_ssh_key", return_value=(Path("key"), "public")),
            mock.patch.object(runpod_stage, "wait_for_pod", return_value=({"id": "pod-1"}, "127.0.0.1", 2200)),
            mock.patch.object(runpod_stage, "wait_for_ssh", side_effect=TimeoutError("SSH unavailable")),
            mock.patch.object(runpod_stage, "api_request") as request,
            self.assertRaisesRegex(TimeoutError, "SSH unavailable"),
        ):
            runpod_stage.run(args)
        request.assert_called_once_with("secret", "POST", "/pods/pod-1/action", {"action": "stop"})

    def test_stopped_worker_uses_v2_start_action(self) -> None:
        args = mock.Mock(pod_id="saved", network_volume_id="", api_key="secret", settings_file="")
        running = {"id": "saved", "status": "RUNNING", "ssh": {"direct": {"host": "127.0.0.1", "port": 2200}}}
        with (
            mock.patch.object(runpod_stage, "api_request", side_effect=[{"id": "saved", "status": "EXITED"}, running, running]) as request,
            mock.patch.object(runpod_stage, "remember_pod_id"),
            mock.patch.object(runpod_stage.time, "sleep"),
        ):
            runpod_stage.wait_for_pod(args, "public")
        self.assertIn(mock.call("secret", "POST", "/pods/saved/action", {"action": "start"}), request.call_args_list)

    def test_custom_outpaint_mask_is_uploaded_and_rewritten(self) -> None:
        with tempfile.TemporaryDirectory(dir=runpod_stage.ROOT) as folder_text:
            mask = Path(folder_text) / "mask.png"
            mask.write_bytes(b"mask")
            command = [sys.executable, "-u", str(runpod_stage.ROOT / "scripts" / "outpaint_video.py"), "--custom-mask", str(mask)]
            converted = runpod_stage.remote_command(command)

        self.assertEqual(converted[converted.index("--custom-mask") + 1], runpod_stage.remote_path(str(mask)))

    def test_bootstrap_reuses_matching_cuda_13_image_runtime(self) -> None:
        bootstrap = (runpod_stage.ROOT / "scripts" / "bootstrap_runpod.sh").read_text(encoding="utf-8")

        self.assertIn("python3 -m venv --system-site-packages", bootstrap)
        self.assertIn("torchvision==0.24.1+cu130", bootstrap)
        self.assertIn("torchaudio==2.9.1+cu130", bootstrap)

    def test_create_pod_selects_available_gpu_and_uses_v2_network_mount(self) -> None:
        args = mock.Mock(
            image="cuda13", gpu_types="gpu-a,gpu-b", volume_gb=100,
            network_volume_id="volume-1", api_key="secret",
        )
        with mock.patch.object(runpod_stage, "api_request", side_effect=[{"gpus": [{"id": "gpu-b", "secure": True, "availability": "HIGH"}]}, {"id": "pod-1"}]) as request:
            runpod_stage.create_pod(args, "ssh-public")

        payload = request.call_args.args[3]
        self.assertEqual(payload["gpu"], {"id": "gpu-b", "count": 1, "minCudaVersion": "13.0"})
        self.assertEqual(payload["mounts"], {"network": [{"volumeId": "volume-1", "path": "/workspace"}]})
        self.assertEqual(payload["image"], "cuda13")
        self.assertEqual(payload["cloud"], "SECURE")
        self.assertNotIn("volumeInGb", payload)

    def test_automatic_network_volume_creation_is_remembered(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "settings.json"
            settings.write_text("{}", encoding="utf-8")
            args = mock.Mock(
                storage_mode="network", network_volume_id="", volume_gb=100,
                data_center_id="EU-RO-1", api_key="secret", settings_file=str(settings),
            )
            with mock.patch.object(runpod_stage, "api_request", return_value={"id": "volume-1"}) as request:
                runpod_stage.ensure_network_volume(args)

            self.assertEqual(args.network_volume_id, "volume-1")
            stored = json.loads(settings.read_text(encoding="utf-8"))
            self.assertEqual(stored["cloud"]["runpod_network_volume_id"], "volume-1")
            self.assertEqual(request.call_args.args[2], "/network-volumes")

    def test_saved_host_tied_pod_is_replaced_when_portable_storage_is_selected(self) -> None:
        args = mock.Mock(pod_id="old-pod", network_volume_id="volume-1", api_key="secret", settings_file="")
        old_pod = {"id": "old-pod", "status": "EXITED", "mounts": {}}
        new_pod = {"id": "new-pod", "status": "RUNNING", "ssh": {"direct": {"host": "127.0.0.1", "port": 2200, "username": "root"}}}
        with (
            mock.patch.object(runpod_stage, "api_request", return_value=old_pod),
            mock.patch.object(runpod_stage, "create_pod", return_value=new_pod) as create,
            mock.patch.object(runpod_stage, "remember_pod_id"),
        ):
            pod, host, port = runpod_stage.wait_for_pod(args, "ssh-public")

        self.assertEqual(pod["id"], "new-pod")
        self.assertEqual((host, port), ("127.0.0.1", 2200))
        self.assertEqual(args.pod_id, "new-pod")
        create.assert_called_once_with(args, "ssh-public")

    def test_saved_pod_reuses_v2_network_mount(self) -> None:
        args = mock.Mock(pod_id="saved-pod", network_volume_id="volume-1", api_key="secret", settings_file="")
        saved_pod = {
            "id": "saved-pod",
            "status": "RUNNING",
            "mounts": {"network": [{"volumeId": "volume-1", "path": "/workspace"}]},
            "ssh": {"direct": {"host": "127.0.0.1", "port": 2200, "username": "root"}},
        }
        with (
            mock.patch.object(runpod_stage, "api_request", return_value=saved_pod),
            mock.patch.object(runpod_stage, "create_pod") as create,
            mock.patch.object(runpod_stage, "remember_pod_id"),
        ):
            pod, host, port = runpod_stage.wait_for_pod(args, "ssh-public")

        self.assertEqual(pod["id"], "saved-pod")
        self.assertEqual((host, port), ("127.0.0.1", 2200))
        create.assert_not_called()

    def test_credentials_load_from_machine_local_settings(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "settings.json"
            settings.write_text(
                json.dumps({"cloud": {
                    "runpod_api_key": "rp-local",
                    "huggingface_token": "hf-local",
                    "runpod_pod_id": "pod-local",
                    "runpod_network_volume_id": "volume-local",
                }}),
                encoding="utf-8",
            )
            args = mock.Mock(
                api_key="", huggingface_token="", pod_id="", network_volume_id="",
                settings_file=str(settings),
            )

            runpod_stage.load_local_cloud_secrets(args)

        self.assertEqual(args.api_key, "rp-local")
        self.assertEqual(args.huggingface_token, "hf-local")
        self.assertEqual(args.pod_id, "pod-local")
        self.assertEqual(args.network_volume_id, "volume-local")

    def test_get_retries_transient_timeout(self) -> None:
        with (
            mock.patch.object(
                runpod_stage.urllib.request,
                "urlopen",
                side_effect=[TimeoutError("temporary"), _Response()],
            ) as urlopen,
            mock.patch.object(runpod_stage.time, "sleep") as sleep,
        ):
            result = runpod_stage.api_request("secret", "GET", "/pods/pod-1")

        self.assertEqual(result, {"id": "pod-1"})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_post_is_not_retried_to_avoid_duplicate_creation(self) -> None:
        with (
            mock.patch.object(
                runpod_stage.urllib.request,
                "urlopen",
                side_effect=TimeoutError("temporary"),
            ) as urlopen,
            self.assertRaisesRegex(RuntimeError, "temporarily unreachable"),
        ):
            runpod_stage.api_request("secret", "POST", "/pods", {"name": "test"})

        self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
