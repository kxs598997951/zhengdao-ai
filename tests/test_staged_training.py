import tempfile
import unittest
from pathlib import Path
from zhengdao.adaptive_training import generation_footprint, GIB

class StagedTrainingTest(unittest.TestCase):
    def test_peak_estimate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, size in (("unet", 500), ("vae", 100), ("text_encoder", 200)):
                folder = root/name
                folder.mkdir()
                (folder/"model.fp16.safetensors").write_bytes(bytes(size))
            result = generation_footprint(root)
            self.assertEqual(result.resident_gib, 500/GIB)
            self.assertEqual(result.loading_gib, 500/GIB)
            (root/"text_encoder"/"model.fp16.safetensors").write_bytes(bytes(600))
            self.assertEqual(generation_footprint(root).loading_gib, 800/GIB)
