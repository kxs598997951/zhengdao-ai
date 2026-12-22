import unittest
from zhengdao.deployment import choose

class DeploymentTest(unittest.TestCase):
    def test_cpu_vision_not_gpu_name(self):
        r=dict(device="cuda",total_ram=15.78,free_ram=10.3,free_vram=5)
        self.assertEqual(choose(r)["vision"],"qwen4")
        self.assertTrue(choose(r)["sdxl"])
        self.assertEqual(choose(dict(r,free_vram=12))["vision"],"qwen4")
        self.assertEqual(choose(dict(r,total_ram=32,free_ram=20))["vision"],"qwen8")
    def test_low_resources(self):
        r=dict(device="cuda",total_ram=16,free_ram=6,free_vram=5)
        self.assertEqual(choose(r)["vision"],"qwen")
        self.assertFalse(choose(r)["sdxl"])
        with self.assertRaises(ValueError): choose(dict(r,free_ram=3))
    def test_cpu_and_metal(self):
        r=dict(device="cpu",total_ram=32,free_ram=20)
        self.assertFalse(choose(r)["sdxl"])
        self.assertTrue(choose(dict(r,device="mps"))["sdxl"])
