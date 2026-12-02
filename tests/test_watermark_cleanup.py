import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import cleanup_video
import artifact_ids
import cv2
import numpy as np


class WatermarkCleanupTests(unittest.TestCase):
    def test_source_sized_mask_remains_binary_when_rescaled(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'mask.png'
            mask = np.zeros((8, 16), dtype=np.uint8)
            mask[2:6, 4:12] = 255
            cv2.imwrite(str(path), mask)
            result = cleanup_video.load_watermark_mask(str(path), {"width": 16, "height": 8}, 8, 4)
        self.assertEqual(result.shape, (4, 8))
        self.assertEqual(set(np.unique(result)), {0, 255})
        self.assertEqual(int(np.count_nonzero(result)), 8)

    def test_wrong_source_geometry_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'mask.png';cv2.imwrite(str(path), np.zeros((8,8), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, 'original source frame'):
                cleanup_video.load_watermark_mask(str(path), {"width": 16, "height": 8}, 8, 4)

    def test_mask_changes_cleanup_identity_even_without_scratch_detection(self):
        args = ('source.webm','lora','prompt','negative',1.0,42)
        ordinary = artifact_ids.cleanup_identity(*args, dearchive=False)
        masked = artifact_ids.cleanup_identity(*args, dearchive=False, watermark_mask_sha256='abc')
        self.assertNotEqual(ordinary, masked)
        self.assertFalse(masked['ai_descratch'])
        self.assertEqual(masked['ai_model'], 'propainter')
