import unittest
from zhengdao.sam_dependencies import wheel_for

class WheelTests(unittest.TestCase):
    def test_match_current_cuda(self):
        self.assertEqual(wheel_for('2.8.0+cu128','cuda','Windows'),('torchvision==0.23.0+cu128','https://download.pytorch.org/whl/cu128'))
    def test_match_newer_cuda(self):
        self.assertEqual(wheel_for('2.10.0','cuda','Linux','12.8')[0],'torchvision==0.25.0+cu128')
    def test_cpu_and_mac(self):
        self.assertEqual(wheel_for('2.8.0+cpu','cpu','Linux')[0],'torchvision==0.23.0+cpu')
        self.assertEqual(wheel_for('2.9.1','mps','Darwin')[0],'torchvision==0.24.1')
    def test_no_guess(self):
        for version,kind,system in [('2.8.0+cpu','cuda','Windows'),('2.8.0','cuda','Windows'),('2.8.0rc1','cuda','Windows')]:
            with self.assertRaises(ValueError):wheel_for(version,kind,system)
