import json
import unittest
from unittest.mock import Mock
import numpy as np
from zhengdao.core import Frame
from zhengdao.locator import locate
from zhengdao.grounding import detail_region

class Grounding(unittest.TestCase):
    def setUp(self):
        self.evidence = dict(target='不规则反光', evidence='左下方与边缘相接', scope='可见反光部分', protect='周围纹理和阴影', region_kind='visible_boundary', safe=True)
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

    def test_separated_crops_keep_both_and_review_each(self):
        from zhengdao.grounding import detail_regions
        p=dict(self.plan,polygons=[[[50,100],[100,100],[100,200],[50,200]],
                                   [[900,800],[950,800],[950,900],[900,900]]])
        local=dict(self.plan,polygons=[[[300,300],[700,300],[700,700],[300,700]]])
        mask,info=self.run_case((1200,2400),self.evidence,p,local,local,self.ok,self.ok,self.ok)
        self.assertEqual(len(info['details']),2)
        self.assertEqual(len(info['detail_reviews']),2)
        self.assertTrue(mask[180,180] and mask[1020,2220]);self.assertFalse(mask[600,1200])
        self.assertEqual(self.worker.chat.call_count,7)

    def test_spatial_region_bypasses_object_segmenter(self):
        predictor=Mock()
        self.worker.chat.side_effect=[json.dumps(a) for a in (dict(self.evidence,region_kind='spatial_extent'),self.plan,self.ok)]
        mask,info=locate(self.worker,Frame(np.zeros((200,300,3),np.uint8)),'在指定区域增加内容',predictor)
        self.assertIn('spatial_extent',info['method']);self.assertTrue(mask.any())
        predictor.refine_mask.assert_not_called()

    def test_local_review_denial_prevents_approval(self):
        local=dict(self.plan,polygons=[[[250,250],[750,250],[750,750],[250,750]]])
        bad=dict(self.ok,protected=False,reason='局部保护边界错误')
        with self.assertRaisesRegex(ValueError,'未修改原图'):
            self.run_case((1200,2400),self.evidence,self.plan,local,self.ok,bad,self.plan,local)

    def test_segmentation_rejection_retries_without_generation(self):
        from zhengdao.sam_segmentation import SegmentationRejected
        from zhengdao.locator import polygon_mask
        predictor=Mock()
        second=dict(self.plan,polygons=[[[400,400],[500,400],[500,500],[400,500]]])
        predictor.refine_mask.side_effect=[SegmentationRejected('边界不可靠'),polygon_mask((200,300),json.dumps(second['polygons']))]
        self.worker.chat.side_effect=[json.dumps(a) for a in (self.evidence,self.plan,second,self.ok)]
        mask,_=locate(self.worker,Frame(np.zeros((200,300,3),np.uint8)),'去除目标',predictor)
        self.assertTrue(mask[90,135]);self.assertFalse(mask[30,45]);self.assertEqual(predictor.refine_mask.call_count,2)

    def test_polygon_closing_duplicate_and_intersection(self):
        from zhengdao.locator import polygon_mask, InvalidGeometry
        points=[[100,100],[500,100],[500,500],[100,500]]
        np.testing.assert_array_equal(polygon_mask((100,100),json.dumps([points])),polygon_mask((100,100),json.dumps([points+[points[0]]])))
        with self.assertRaises(InvalidGeometry):polygon_mask((100,100),json.dumps([[[100,100],[900,900],[100,800],[900,100],[500,950]]]))

    def test_invalid_coordinates_retry(self):
        bad=dict(self.plan,polygons=[[[100,100],[1100,200],[300,300]]])
        mask,_=self.run_case((200,300),self.evidence,bad,self.plan,self.ok)
        self.assertTrue(mask[30,45]);self.assertEqual(self.worker.chat.call_count,4)
