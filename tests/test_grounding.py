import json
import unittest
from unittest.mock import Mock
import numpy as np
from zhengdao.core import Frame
from zhengdao.locator import locate
from zhengdao.grounding import detail_region

class Grounding(unittest.TestCase):
    def setUp(self):
        self.evidence = dict(target='不规则反光', evidence='左下方与边缘相接', scope='可见反光部分', protect='周围纹理和阴影', safe=True)
        self.plan = dict(target='反光', polygons=[[[100,100],[200,100],[200,200],[100,200]]], confidence=95, safe=True)
        self.ok = dict(correct=True,complete=True,protected=True,reason='符合')
        self.worker = Mock(semantic_grounding=True,structured_polygons=True)
    def run_case(self, shape, *answers):
        self.worker.chat.side_effect = [json.dumps(a) for a in answers]
        return locate(self.worker, Frame(np.zeros((*shape,3),np.uint8)), '去除左下方反光，保留纹理')
    def test_semantic_grounding(self):
        mask, info=self.run_case((200,300), self.evidence,self.plan,self.ok)
        self.assertEqual(info['grounding'],self.evidence)
        self.assertEqual(self.worker.chat.call_count,3)
        self.assertIn('周围纹理',self.worker.chat.call_args_list[1].args[0]['messages'][1]['content'][0]['text'])
        self.assertTrue(mask[30,45]);self.assertFalse(mask[100,150])
    def test_unsafe_does_not_locate(self):
        with self.assertRaisesRegex(ValueError,'未修改原图'):
            self.run_case((200,300),dict(self.evidence,safe=False))
        self.assertEqual(self.worker.chat.call_count,1)
    def test_crop_coordinates_and_review(self):
        local=dict(self.plan,polygons=[[[250,250],[750,250],[750,750],[250,750]]])
        mask, info=self.run_case((1200,2400),self.evidence,self.plan,local,self.ok,self.ok)
        self.assertEqual(info['method'],'vision_coarse_to_fine')
        self.assertEqual(info['detail_review'],self.ok)
        self.assertTrue(mask[180,360]);self.assertFalse(mask[600,1200]);self.assertEqual(self.worker.chat.call_count,5)
        req=self.worker.chat.call_args_list[2].args[0]['messages'][1]['content']
        self.assertIn('坐标只相对于第二张局部图',req[0]['text'])
        self.assertEqual(sum(x['type']=='image_url' for x in req),2)
    def test_retry_without_callback(self):
        bad=dict(self.ok,protected=False)
        second=dict(self.plan,polygons=[[[400,400],[500,400],[500,500],[400,500]]])
        mask,_=self.run_case((200,300),self.evidence,self.plan,bad,second,self.ok)
        self.assertTrue(mask[90,135]);self.assertFalse(mask[30,45])
    def test_identical_rejected(self):
        with self.assertRaisesRegex(ValueError,'未变化'):
            self.run_case((200,300),self.evidence,self.plan,dict(self.ok,protected=False),self.plan)
    def test_detail_only_when_useful(self):
        mask=np.ones((1200,2400),bool);self.assertIsNone(detail_region(mask))
        mask[:]=False;mask[100:200,100:200]=True;self.assertIsNotNone(detail_region(mask))
