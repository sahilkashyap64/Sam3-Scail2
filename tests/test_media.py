import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scail_pipeline.media import encode_mask_video, extract_frame, parse_rate, probe_video


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()

    def tearDown(self):
        self.tempdir.cleanup()

    def _make_palette_frames(self, count=3, width=64, height=32):
        for index in range(count):
            array = np.zeros((height, width, 3), dtype=np.uint8)
            array[4:20, 4 + index : 20 + index] = (255, 0, 0)
            Image.fromarray(array).save(self.frames / f"{index:06d}.png")

    def test_parse_rate_handles_fraction_decimal_and_zero(self):
        self.assertAlmostEqual(parse_rate("30000/1001"), 29.97002997)
        self.assertEqual(parse_rate("24"), 24.0)
        self.assertEqual(parse_rate("0/0"), 0.0)
        self.assertEqual(parse_rate(None), 0.0)

    def test_encode_mask_video_preserves_frame_geometry_and_rate(self):
        self._make_palette_frames()
        output = self.root / "mask.mp4"

        encode_mask_video(self.frames, 12.0, output)
        info = probe_video(output)

        self.assertEqual((info.width, info.height, info.frame_count), (64, 32, 3))
        self.assertAlmostEqual(info.fps, 12.0, places=3)

    def test_extract_frame_selects_requested_frame(self):
        self._make_palette_frames(count=3)
        video = self.root / "mask.mp4"
        frame = self.root / "selected.png"
        encode_mask_video(self.frames, 12.0, video)

        extract_frame(video, 1, frame)

        self.assertTrue(frame.is_file())
        with Image.open(frame) as image:
            self.assertEqual(image.size, (64, 32))


if __name__ == "__main__":
    unittest.main()
