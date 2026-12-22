import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zhengdao.sam_runtime import LocalSAM2


class RuntimeTests(unittest.TestCase):
    def test_lazy_load_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'model.pt'; checkpoint.touch()
            build, predictor, release = Mock(), Mock(), Mock()
            modules = {'sam2.build_sam': types.SimpleNamespace(build_sam2=build),
                       'sam2.sam2_image_predictor': types.SimpleNamespace(SAM2ImagePredictor=Mock(return_value=predictor)),
                       'zhengdao.hardware': types.SimpleNamespace(release=release)}
            with patch.dict(sys.modules, modules):
                worker = LocalSAM2(checkpoint, 'configs/sam2.1/test.yaml')
                build.assert_not_called()
                worker.set_image('pixels')
                build.assert_called_once_with('configs/sam2.1/test.yaml', str(checkpoint), device='cpu', mode='eval', apply_postprocessing=True)
                worker.predict(box='box')
                predictor.predict.assert_called_once_with(box='box')
                worker.reset_predictor()
                release.assert_called_once()
                with self.assertRaises(RuntimeError): worker.predict()

    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError): LocalSAM2(Path(tmp)/'missing.pt', 'config')
