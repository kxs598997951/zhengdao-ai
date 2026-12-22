import tempfile
import unittest
from pathlib import Path
from zhengdao.vision_gpu import candidates

class VisionGPUTest(unittest.TestCase):
    def test_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            cpu=root/"runtime"/"llama-server.exe"
            cuda=root/"runtime-cuda"/cpu.name
            cuda.parent.mkdir()
            cuda.touch()
            self.assertEqual(list(candidates(cpu, 2500*1024**2, 450*1024**2, 5500)),
                             [(cuda,99),(cuda,8),(cpu,0)])
            self.assertEqual(list(candidates(cpu, 2500*1024**2, 450*1024**2, 1000)),[(cpu,0)])
            cuda.unlink()
            self.assertEqual(list(candidates(cpu, 1, 1, 6000)),[(cpu,0)])
