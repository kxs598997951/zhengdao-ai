import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zhengdao.xl_disk import required_bytes, check_space


class DiskTest(unittest.TestCase):
    def test_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'unet').mkdir()
            with self.assertRaises(ValueError):
                required_bytes(root)
            (root/'unet'/'model.fp16.safetensors').write_bytes(b'abc')
            self.assertEqual(required_bytes(root), 1024**3+3)
            with patch('zhengdao.xl_disk.shutil.disk_usage', return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError, '磁盘卸载空间不足'):
                    check_space(root, root)
            with patch('zhengdao.xl_disk.shutil.disk_usage', return_value=SimpleNamespace(free=2*1024**3)):
                check_space(root, root)
