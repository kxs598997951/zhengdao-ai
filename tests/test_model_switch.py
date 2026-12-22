"""V0.1.7: no implicit 8B or raw training downloads on an existing installation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("switch_assets",ROOT/"scripts"/"prepare-full.py")
assets=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

class SwitchTests(unittest.TestCase):
    def test_default_manifest_contains_only_four_b_vision(self):
        rows=assets.weights_for(ROOT/"models")
        self.assertEqual({r[0] for r in rows},{"sd15","qwen4","lama","sdxl"})
        qwen=[r for r in rows if r[0]=="qwen4"]
        self.assertEqual(len(qwen),2)
        self.assertEqual(sum(r[4] for r in qwen),2951255968)
        self.assertTrue(all(r[1]=="Qwen/Qwen3-VL-4B-Instruct-GGUF" for r in qwen))

    def test_optional_training_is_four_b_pinned_and_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            # An old 8B cached manifest must never be consulted.
            (base/".qwen-training-lock.json").write_text("old 8B lock")
            rows=assets.training_weights(base,offline=True)
            self.assertEqual({r[0] for r in rows},{"qwen4-original"})
            self.assertEqual({r[2] for r in rows},{assets.TRAIN_REV})
            self.assertEqual(sum(r[4] for r in rows),8887284080)
            self.assertEqual(len([r for r in rows if r[3].endswith(".safetensors")]),2)
            self.assertEqual((base/".qwen-training-lock.json").read_text(),"old 8B lock")

    def test_old_model_assets_and_partial_remain_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            legacy=["qwen/old.gguf","qwen8/old.gguf","qwen-original/model-00002-of-00004.safetensors.part",".qwen-training-lock.json"]
            for name in legacy:
                p=base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b"keep")
            (base/".download-queue.json").write_text(json.dumps({"pending":{"qwen-original/model-00002-of-00004.safetensors":"paused"}}))
            requested=[]
            with patch.object(assets,"download",side_effect=lambda dst,*a,**kw:requested.append(dst.relative_to(base).as_posix())),patch.object(assets,"install_runtime"),patch.object(assets,"training_weights",side_effect=AssertionError("training must not run")), redirect_stdout(io.StringIO()):
                assets.prepare(base,offline=True)
            self.assertTrue((base/".quality-ready").is_file())
            self.assertFalse((base/".training-ready").exists())
            self.assertEqual(len([x for x in requested if x.startswith("qwen4/")]),2)
            self.assertFalse(any(x.startswith(("qwen/","qwen8/","qwen-original/","qwen4-original/")) for x in requested))
            for name in legacy:
                self.assertEqual((base/name).read_bytes(),b"keep")

if __name__=="__main__":unittest.main()
