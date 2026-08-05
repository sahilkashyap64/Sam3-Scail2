import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scail_pipeline.config import Settings
from scail_pipeline.media import create_preview, encode_mask_video, probe_video
from scail_pipeline.masks import compose_roles


class SyntheticPipelineTests(unittest.TestCase):
    def test_synthetic_masks_encode_and_preview(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            source_frames = root_path / "source"
            mask_frames = root_path / "masks"
            source_frames.mkdir()
            mask_frames.mkdir()
            for index in range(3):
                Image.new("RGB", (64, 32), (20, 30 + index, 50)).save(source_frames / f"{index:06d}.png")
                role = np.zeros((32, 64), dtype=bool)
                role[4:28, 8 + index : 30 + index] = True
                Image.fromarray(compose_roles({"subject": role}, {"subject": 0.9}, "single")).save(mask_frames / f"{index:06d}.png")
            source_video = root_path / "source.mp4"
            mask_video = root_path / "mask.mp4"
            preview = root_path / "preview.mp4"
            encode_mask_video(source_frames, 8.0, source_video)
            encode_mask_video(mask_frames, 8.0, mask_video)
            create_preview(source_video, mask_video, preview)
            source_info = probe_video(source_video)
            mask_info = probe_video(mask_video)
            preview_info = probe_video(preview)
        self.assertEqual(source_info.frame_count, 3)
        self.assertEqual(mask_info.frame_count, 3)
        self.assertEqual(preview_info.frame_count, 3)
        self.assertEqual(preview_info.width, 64 * 3)


if __name__ == "__main__":
    unittest.main()
