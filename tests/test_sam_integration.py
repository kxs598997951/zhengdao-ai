"""Real child-process and editor orchestration tests with synthetic model output."""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from zhengdao.sam_auto import AutoSAM2
from zhengdao.sam_segmentation import SegmentationRejected
from zhengdao.isolated import run_stage
from zhengdao.hardware import Resources
from zhengdao.cancellation import scope, Cancelled
from zhengdao.core import Frame
from zhengdao.quality import Editor

class SAMIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.stage=self.root/'stages'
        self.rgb=np.zeros((100,200,3),np.uint8)
        self.mask=np.zeros(self.rgb.shape[:2],bool);self.mask[20:40,20:40]=True
        self.rgb[self.mask]=255
        self.resources=Resources('cuda','fixture',16,10,6,5)
        self.calls=[]
        self.env=patch.dict(os.environ,{'ZHENGDAO_STAGE_DIR':str(self.stage),'PYTHONPATH':str(Path(__file__).parent)+os.pathsep+os.environ.get('PYTHONPATH','')})
        self.env.start();self.addCleanup(self.env.stop)
    def run_auto(self,mode='ok',rgb=None,proposal=None):
        predictor=AutoSAM2(self.root);predictor.root=self.root/mode
        def execute(module,request,arrays,timeout):
            self.assertEqual(module,'zhengdao.sam_worker');self.calls.append(request['device'])
            return run_stage('sam_fixture_worker',request,arrays,timeout=8)
        with patch('zhengdao.sam_assets.verified',return_value=True),patch('zhengdao.hardware.probe_isolated',return_value=self.resources),patch('zhengdao.isolated.run_stage',side_effect=execute):
            return predictor.refine_mask(self.rgb if rgb is None else rgb,self.mask if proposal is None else proposal)
    def test_disposable_worker(self):
        np.testing.assert_array_equal(self.run_auto(),self.mask)
        self.assertEqual(self.calls,['cuda']);self.assertFalse(list(self.stage.iterdir()))
    def test_real_ipc_resource_fallback(self):
        np.testing.assert_array_equal(self.run_auto('oom'),self.mask)
        self.assertEqual(self.calls,['cuda','cpu']);self.assertFalse(list(self.stage.iterdir()))
    def test_rejected_mask_not_resource_fallback(self):
        with self.assertRaises(SegmentationRejected):self.run_auto('reject')
        self.assertEqual(self.calls,['cuda']);self.assertFalse(list(self.stage.iterdir()))
    def test_cancel_worker(self):
        event=threading.Event();timer=threading.Timer(.5,event.set);timer.start()
        try:
            with self.assertRaises(Cancelled),scope(event):
                self.run_auto('sleep')
        finally:
            timer.cancel();timer.join()
        self.assertFalse(list(self.stage.iterdir()))
    def test_editor_uses_refined_mask_and_protects_original(self):
        # Deliberately make the generator modify the entire requested crop.
        # The real Editor must compose only the refined, reviewed mask.
        evidence=dict(target='区域',evidence='可见边界',scope='目标',protect='背景',region_kind='visible_boundary',safe=True)
        plan=dict(target='区域',polygons=[[[100,200],[196,200],[196,394],[100,394]]],safe=True,confidence=95)
        verified=dict(correct=True,complete=True,protected=True,reason='符合')
        scene=dict(visible_content='目标',spatial_relations='局部',materials='纹理',lighting='自然光',occlusion='无',uncertainty='无')
        generation=dict(operation='fill',scene='背景',protect='外部',shadow='无',prompt='plain blue',negative='artifact')
        review=dict(intent=True,shadow_ok=True,seam_ok=True,score=100,reason='通过',revised_prompt='',negative='')
        worker=Mock(semantic_grounding=True,structured_polygons=True)
        worker.chat.side_effect=[json.dumps(x) for x in (evidence,plan,verified,scene,generation,review)]
        gen=Mock(policies=['fixture']);gen.generate.side_effect=lambda rgb,*a:np.full_like(rgb,80)
        predictor=Mock();predictor.refine_mask.side_effect=lambda rgb,proposal:self.run_auto(rgb=rgb,proposal=proposal)
        original=self.rgb.copy()
        outcome=Editor(worker,gen,predictor).run(Frame(self.rgb),'替换局部，保护背景',match=False)
        np.testing.assert_array_equal(outcome.mask,self.mask)
        np.testing.assert_array_equal(outcome.result.rgb[~self.mask],original[~self.mask])
        np.testing.assert_array_equal(self.rgb,original)
        self.assertTrue(np.all(outcome.result.rgb[self.mask]==80));self.assertTrue(outcome.report['passed'])
        gen.generate.assert_called_once()

    def test_missing_model_cannot_silently_use_polygon(self):
        predictor=AutoSAM2(self.root)
        with patch('zhengdao.isolated.run_stage') as run:
            with self.assertRaisesRegex(ValueError,'模型缺失'):
                predictor.refine_mask(self.rgb,self.mask)
            run.assert_not_called()

    def test_failed_segmentation_blocks_generator(self):
        evidence=dict(target='区域',evidence='可见边界',scope='目标',protect='背景',region_kind='visible_boundary',safe=True)
        plan=dict(target='区域',polygons=[[[100,200],[196,200],[196,394],[100,394]]],safe=True,confidence=95)
        worker=Mock(semantic_grounding=True,structured_polygons=True)
        worker.chat.side_effect=[json.dumps(x) for x in (evidence,plan,plan)]
        generator=Mock();predictor=Mock()
        predictor.refine_mask.side_effect=SegmentationRejected('不可靠边界')
        original=self.rgb.copy()
        with self.assertRaisesRegex(ValueError,'未修改原图'):
            Editor(worker,generator,predictor).run(Frame(self.rgb),'移除目标')
        self.assertEqual(predictor.refine_mask.call_count,2)
        generator.generate.assert_not_called()
        np.testing.assert_array_equal(original,self.rgb)
