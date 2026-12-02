import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import execution_costs as costs


class ExecutionCostTests(unittest.TestCase):
    def test_projection_scales_by_frames_and_requires_matching_settings(self):
        settings = {"global": {"colorize": "true", "upscale": "false"},
                    "colour": {"compute": "runpod", "method": "cmnet2", "processing_height": "source"}}
        worker = {"gpu_name": "A40", "cost": {"hourly_compute_usd": .60}}
        info = {"resolution": "1280x720", "frame_rate": "50 fps", "frames": "250"}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(costs, "BENCHMARKS", Path(folder)/'timings.json'):
            costs.record_success('colour', settings, info, {}, worker, 100)
            whole = {**info, "frames": "2500"}
            result = costs.video_projection(settings, whole, {}, worker)
            self.assertTrue(result['complete'])
            self.assertEqual(result['seconds_low'], 800)
            self.assertAlmostEqual(result['compute_usd_high'], 1400*.60/3600)
            settings['colour']['processing_height'] = '540'
            self.assertFalse(costs.video_projection(settings, whole, {}, worker)['complete'])

    def test_projection_does_not_treat_missing_cleanup_benchmark_as_free(self):
        settings = {"global": {"cleanup": "true", "colorize": "false"}, "cleanup": {"compute": "runpod"}}
        with mock.patch.object(costs, "load_benchmarks", return_value={}):
            result = costs.video_projection(settings, {"frames": "250", "frame_rate": "50 fps"}, {}, {})
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing'], ['cleanup'])
        self.assertNotIn('compute_usd_low', result)

    def test_selected_section_is_capped_at_real_frame_count(self):
        info = {"frames": "8548", "frame_rate": "50 fps"}
        self.assertEqual(costs.selected_frames(info, {"enabled": True, "start": 0, "end": 171}), 8548)
        self.assertEqual(costs.selected_frames(info, {"enabled": True, "start": 60, "end": 65}), 250)
        self.assertEqual(costs.selected_frames({"frame_rate":"50 fps"}, {"enabled": True,"start":0,"end":170.961}),8548)

