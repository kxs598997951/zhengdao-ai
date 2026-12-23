import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from zhengdao.core import Frame
from zhengdao.hardware import Resources
from zhengdao.adaptive_edit import AdaptiveEdit
from zhengdao.sam_auto import AutoSAM2
from zhengdao.xl import XL
from zhengdao.quality import Editor
from zhengdao.personal import Personal
from zhengdao.isolated import run_stage


class QualityIntegration(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.rgb=np.zeros((100,200,3),np.uint8);self.mask=np.zeros((100,200),bool);self.mask[20:40,20:40]=True;self.rgb[self.mask]=255
        self.stage=self.root/'stages';self.resources=Resources('cuda','fixture',16,10,6,5)
        self.events=[]
        env=patch.dict(os.environ,{'ZHENGDAO_STAGE_DIR':str(self.stage),'PYTHONPATH':str(Path(__file__).parent)+os.pathsep+os.environ.get('PYTHONPATH',''),'ZHENGDAO_EXPERIMENTAL_INT8':'0'})
        env.start();self.addCleanup(env.stop)
    def run_case(self,fail=False):
        grounding=dict(target='可见区域',evidence='边界',scope='局部目标',protect='相邻背景',region_kind='visible_boundary',safe=True)
        locate=dict(target='区域',polygons=[[[100,200],[196,200],[196,394],[100,394]]],safe=True,confidence=95)
        verify=dict(correct=True,complete=True,protected=True,reason='符合')
        scene=dict(visible_content='目标',spatial_relations='局部',materials='纹理',lighting='自然光',occlusion='无',uncertainty='无')
        plan=dict(operation='fill',scene='背景',protect='外部',shadow='无',prompt='natural texture',negative='artifact')
        detail=dict(intent=True,identity_ok=True,geometry_ok=True,texture_ok=True,lighting_ok=True,seam_ok=True,score=95,reason='符合',revised_prompt='repair geometry',negative='deformation')
        review=dict(intent=True,shadow_ok=True,seam_ok=True,score=95,reason='符合',revised_prompt='repair geometry',negative='deformation')
        answers=[grounding,locate,verify,scene,plan,dict(detail,identity_ok=False,reason='人物边界异常'),review,dict(detail,identity_ok=not fail,reason='仍有异常' if fail else '符合'),review]
        vision=Mock(semantic_grounding=True,structured_polygons=True);vision.chat.side_effect=[json.dumps(a) for a in answers]
        def execute(module,request,arrays,**kw):
            if module=='zhengdao.sam_worker':
                target='sam_fixture_worker';self.events.append('sam:'+request['device'])
            elif module=='zhengdao.xl_worker':
                target='generation_fixture_worker';self.events.append('xl:'+request['mode'])
            else:raise AssertionError(module)
            return run_stage(target,request,arrays,timeout=12)
        predictor=AutoSAM2(self.root);predictor.root=self.root/'ok'
        gen=AdaptiveEdit(XL(self.root/'xl'),self.root/'sd15')
        with patch('zhengdao.sam_assets.verified',return_value=True),patch('zhengdao.hardware.probe_isolated',return_value=self.resources),patch('zhengdao.adaptive_edit.probe_isolated',return_value=self.resources),patch('zhengdao.isolated.run_stage',side_effect=execute),patch('zhengdao.adaptive_edit.run_stage',side_effect=execute):
            result=Editor(vision,gen,predictor).run(Frame(self.rgb),'替换目标，保护周围结构',match=False)
        self.assertEqual(self.events,['sam:cuda','xl:full','xl:offload','xl:full','xl:offload'])
        self.assertFalse(list(self.stage.iterdir()))
        np.testing.assert_array_equal(result.mask,self.mask)
        np.testing.assert_array_equal(result.result.rgb[~self.mask],self.rgb[~self.mask])
        return result
    def test_real_ipc_quality_retry(self):
        item=self.run_case();self.assertTrue(item.report['passed']);self.assertEqual(item.report['selected'],1)
        self.assertTrue((item.result.rgb[self.mask]==70).all());self.assertFalse(item.report['attempts'][0]['passed'])
        db=Personal(self.root/'learning');self.addCleanup(db.forget);ticket=db.remember(item)
        self.assertFalse((db.root/'accepted').exists());db.accept(ticket);self.assertTrue((db.root/'accepted').exists())
    def test_failed_quality_not_admitted(self):
        item=self.run_case(fail=True);self.assertFalse(item.report['passed'])
        db=Personal(self.root/'learning');self.addCleanup(db.forget);ticket=db.remember(item)
        with self.assertRaisesRegex(ValueError,'不能作为'):db.accept(ticket)
        self.assertFalse((db.root/'accepted').exists())
