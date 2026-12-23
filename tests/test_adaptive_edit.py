"""Hardware and model doubles; real dispatch, compositing, and process boundaries."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import numpy as np

from zhengdao.adaptive_edit import AdaptiveEdit, sd15_policy
from zhengdao.core import Frame
from zhengdao.hardware import Resources
from zhengdao.local_engines import SD_SAFETENSORS
from zhengdao.service import Studio
from zhengdao.xl import XL
from zhengdao.xl_retry import StageError


def gpu(ram=7.22, vram=5.01):
    return Resources("cuda", "test", 15.78, ram, 6, vram)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, ZHENGDAO_EXPERIMENTAL_INT8="0")
        env.start()
        self.addCleanup(env.stop)
        self.rgb = np.full((96,160,3),80,np.uint8)
        self.mask = np.zeros((96,160),bool)
        self.mask[32:40,16:112] = True
        self.args = (self.rgb, self.mask, "rebuild texture", "artifacts", 103)
        self.gen = AdaptiveEdit(XL("sdxl"),Path("sd15"))

    def test_limits(self):
        self.assertEqual(self.gen.select(gpu())[0],"disk")
        self.assertEqual(self.gen.select(gpu(9))[0],"sequential")
        self.assertEqual(self.gen.select(gpu(5))[0],"sd15")
        self.assertEqual(self.gen.select(gpu(9,2.1))[0],"sd15")
        for r in [gpu(4),gpu(7,1.5),Resources("cpu","test",16,5)]:
            with self.assertRaises(ValueError):
                self.gen.select(r)
        self.assertEqual(sd15_policy(Resources("mps","test",16,8)), "mps")

    def test_disk_oom_and_fresh_retry(self):
        events = []
        def stage(module,req,arrays):
            events.append(req["mode"])
            self.assertEqual(req["seed"],103)
            self.assertEqual(req["negative"],"artifacts")
            self.assertEqual(req["prompt"],self.args[2])
            np.testing.assert_array_equal(arrays["mask"],self.mask)
            if req["mode"] in ("disk","disk_compact"):
                raise StageError("OOM", resource=True)
            return {"policies":[req["mode"]]}, self.rgb.copy()
        with patch("zhengdao.adaptive_edit.probe_isolated",side_effect=[gpu(),gpu(),gpu(9)]), \
             patch("zhengdao.isolated.run_stage",stage),patch("zhengdao.adaptive_edit.run_stage",stage):
            self.gen.generate(*self.args)
            self.assertEqual(self.gen.policies[0],"SD1.5")
            self.gen.generate(*self.args)
            self.assertEqual(self.gen.policies[0],"SDXL")
        self.assertEqual(events,["disk","disk_compact","sd15","full"])

    def test_exhaust_xl_only_on_resource_failure(self):
        with patch("zhengdao.adaptive_edit.probe_isolated",return_value=gpu(10)), \
             patch("zhengdao.isolated.run_stage",side_effect=StageError("OOM",True)) as xl, \
             patch("zhengdao.adaptive_edit.run_stage",return_value=({"policies":[]},self.rgb)) as sd:
            self.gen.generate(*self.args)
            self.assertEqual([c.args[1]["mode"] for c in xl.call_args_list],["full","offload","disk","compact","disk_compact"])
            sd.assert_called_once()
            xl.side_effect=StageError("invalid model")
            with self.assertRaisesRegex(StageError,"invalid model"):
                self.gen.generate(*self.args)
            sd.assert_called_once()

    def test_adapter_not_dropped(self):
        self.gen.xl.adapter="approved"
        with self.assertRaisesRegex(ValueError,"适配器"):
            self.gen.select(gpu(5))

    def test_no_xl_full_editor(self):
        def chat(payload,context):
            fields=payload["response_format"]["json_schema"]["schema"]["properties"]
            if "visible_content" in fields:
                return json.dumps({k:"evidence" for k in fields})
            if "operation" in fields:
                return json.dumps(dict(operation="remove",scene="s",protect="p",shadow="s",prompt="repair",negative="n"))
            if "identity_ok" in fields:
                return json.dumps(dict(intent=True,identity_ok=True,geometry_ok=True,texture_ok=True,lighting_ok=True,seam_ok=True,score=97,reason="ok",revised_prompt="",negative=""))
            return json.dumps(dict(intent=True,shadow_ok=True,seam_ok=True,score=97,reason="ok",revised_prompt="",negative=""))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"sd15").mkdir()
            for name in ("model_index.json", *SD_SAFETENSORS):
                p=root/"sd15"/name
                p.parent.mkdir(exist_ok=True,parents=True)
                p.touch()
            (root/".deployment.json").write_text(json.dumps(dict(vision="qwen",sdxl=False)))
            vision=Mock()
            vision.chat.side_effect=chat
            studio=Studio(root,root/"data",vision_worker=vision)
            notices=[]
            with patch("zhengdao.service.probe_isolated",return_value=gpu()), \
                 patch("zhengdao.adaptive_edit.probe_isolated",return_value=gpu()), \
                 patch("zhengdao.adaptive_edit.run_stage",return_value=({"policies":["sd15:cuda"]},self.rgb+51)):
                outcome=studio.require_editor(notices.append).run(Frame(self.rgb),"修复选区",self.mask,match=False)
            self.assertIn("SD1.5",notices[-1])
            self.assertTrue(outcome.report["passed"])
            self.assertEqual(outcome.report["attempts"][0]["offload"][0],"SD1.5")
            self.assertTrue(np.all(outcome.result.rgb[self.mask]==131))
            np.testing.assert_array_equal(outcome.result.rgb[~self.mask],self.rgb[~self.mask])

    def test_worker_cleanup_on_failure(self):
        from zhengdao.xl_worker import main
        with tempfile.TemporaryDirectory() as tmp, patch("zhengdao.hardware.probe",return_value=gpu()), \
             patch("zhengdao.local_engines.LocalDiffusion") as model:
            root=Path(tmp)
            np.save(root/"rgb.npy",self.rgb)
            np.save(root/"mask.npy",self.mask)
            (root/"request.json").write_text(json.dumps(dict(mode="sd15",path=tmp,prompt="repair",negative="n",seed=4)))
            model.return_value.generate.side_effect=ValueError("safety")
            self.assertEqual(main(root),1)
            model.return_value.release.assert_called_once()
            self.assertFalse(json.loads((root/"report.json").read_text())["resource"])
            self.assertFalse((root/"result.npy").exists())
