import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from outpaint_video import make_crossfade_piece
from stream_copy import count_video_packets


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg required')
class StitchFrameCountTests(unittest.TestCase):
    def test_eight_frame_overlap_keeps_its_final_frame(self):
        ffmpeg = shutil.which('ffmpeg')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color in (('first','red'),('second','blue')):
                subprocess.run([ffmpeg,'-v','error','-y','-f','lavfi','-i',f'color=c={color}:s=32x32:r=50',
                                '-frames:v','8','-c:v','ffv1',str(root/f'{name}.mkv')],check=True)
            output = root/'overlap.mkv'
            make_crossfade_piece(ffmpeg, root/'first.mkv',0,root/'second.mkv',8,output,50,'lossless')
            self.assertEqual(count_video_packets(ffmpeg,output),8)
