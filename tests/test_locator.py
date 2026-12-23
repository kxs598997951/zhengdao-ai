import unittest
import json
from zhengdao.locator import polygon_mask

class LocatorTest(unittest.TestCase):
    def test_narrow_region(self):
        m=polygon_mask((100,200),json.dumps([[[0,480],[1000,480],[1000,520],[0,520]]]))
        self.assertTrue(m[50,100])
        self.assertFalse(m[20,100])
        self.assertLess(m.mean(),0.1)
    def test_large_region(self):
        m=polygon_mask((100,200),json.dumps([[[0,0],[800,0],[800,1000],[0,1000]]]))
        self.assertGreater(m.mean(),0.75)
        self.assertFalse(m[:,-1].any())
    def test_disconnected_regions(self):
        m=polygon_mask((100,100),json.dumps([[[0,0],[200,0],[200,200],[0,200]],[[800,800],[1000,800],[1000,1000],[800,1000]]]))
        self.assertTrue(m[5,5] and m[95,95])
        self.assertFalse(m[50,50])
    def test_reject(self):
        for p in ["bad","[]","[[[0,0],[1000,0],[1000,1000],[0,1000]]]","[[[0,0],[1001,0],[0,100]]]"]:
            with self.assertRaises(ValueError):polygon_mask((100,200),p)

class StructuredLocation(unittest.TestCase):
    def proposal(self, polygons, safe=True, protected=True):
        from unittest.mock import Mock
        import numpy as np
        from zhengdao.core import Frame
        from zhengdao.locator import locate
        worker = Mock(structured_polygons=True)
        worker.chat.side_effect = [
            json.dumps(dict(target="区域", safe=safe, confidence=94, polygons=polygons)),
            json.dumps(dict(correct=True, complete=True, protected=protected, reason="复核"))]
        result = locate(worker, Frame(np.zeros((100,100,3),np.uint8)), "清理选定区域")
        first, second = [call.args[0] for call in worker.chat.call_args_list]
        props = first["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(props["polygons"]["items"]["items"]["items"]["type"], "integer")
        self.assertNotIn("JSON 字符串", first["messages"][0]["content"])
        self.assertEqual(second["max_tokens"],640)
        return result

    def test_array_to_saved_contract(self):
        coords = [[[10,10],[500,10],[500,500]]]
        mask, info = self.proposal(coords)
        self.assertEqual(json.loads(info["proposal"]["polygons"]), coords)
        self.assertTrue(mask[10,30])

    def test_reject_bad_coordinates(self):
        for bad in ("bad", [[[0,0],[400,10],[500,1200]]], [[[True,0],[400,10],[500,500]]]):
            with self.assertRaisesRegex(ValueError,"画笔"):
                self.proposal(bad)

    def test_keep_safety_and_review(self):
        with self.assertRaisesRegex(ValueError,"可靠定位"):
            self.proposal([],safe=False)
        with self.assertRaisesRegex(ValueError,"复核未通过"):
            self.proposal([[[0,0],[400,10],[500,500]]],protected=False)


class RejectedSelection(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        import numpy as np
        from zhengdao.core import Frame
        self.frame = Frame(np.full((100,100,3),90,np.uint8))
        self.worker = Mock(structured_polygons=True)
        self.notify = Mock()
        self.first = dict(safe=True, confidence=90, target="区域", polygons=[[[0,0],[600,0],[600,600]]])
        self.second = dict(self.first, polygons=[[[300,350],[500,350],[500,500]]])
        self.fail = dict(correct=False, complete=False, protected=False, reason="范围过大并且遗漏")
        self.ok = dict(correct=True, complete=True, protected=True, reason="符合")

    def run_case(self, *answers):
        from zhengdao.locator import locate
        self.worker.chat.side_effect = [json.dumps(a) for a in answers]
        return locate(self.worker, self.frame, "去除目标", retry_notify=self.notify)

    def test_revise_and_review_original_goal(self):
        mask, info = self.run_case(self.first,self.fail,self.second,self.ok)
        self.assertFalse(mask[2,10])
        self.assertTrue(mask[40,46])
        self.assertEqual(info["review"],self.ok)
        self.notify.assert_called_once()
        messages = [c.args[0]["messages"][1]["content"] for c in self.worker.chat.call_args_list]
        self.assertIn(self.fail["reason"], messages[2][0]["text"])
        self.assertEqual(sum(m["type"]=="image_url" for m in messages[2]),2)
        self.assertEqual(messages[3][0]["text"],"去除目标")

    def test_identical_selection_stays_rejected(self):
        with self.assertRaisesRegex(ValueError,"复核未通过"):
            self.run_case(self.first,self.fail,self.first)
        self.assertEqual(self.worker.chat.call_count,3)

    def test_second_denial_never_generates(self):
        from unittest.mock import Mock
        from zhengdao.quality import Editor
        gen = Mock()
        self.worker.chat.side_effect = [json.dumps(a) for a in
                                        (self.first,self.fail,self.second,dict(self.ok,protected=False))]
        with self.assertRaisesRegex(ValueError,"画笔"):
            Editor(self.worker,gen).run(self.frame,"移除目标")
        gen.generate.assert_not_called()
        self.assertEqual(self.worker.chat.call_count,4)

    def test_unsafe_or_uncertain_retry_stops(self):
        for plan in (dict(self.second,safe=False),dict(self.second,confidence=79)):
            with self.assertRaisesRegex(ValueError,"可靠定位"):
                self.run_case(self.first,self.fail,plan)


class InvalidGeometryRetry(RejectedSelection):
    def test_collinear_retry_uses_original_and_reviews(self):
        bad = dict(self.first, polygons=[[[100,100],[200,200],[300,300]]])
        mask, info = self.run_case(bad,self.second,self.ok)
        self.assertTrue(mask[40,46])
        self.assertEqual(self.worker.chat.call_count,3)
        messages = self.worker.chat.call_args_list[1].args[0]["messages"][1]["content"]
        self.assertEqual(sum(m["type"]=="image_url" for m in messages),1)
        self.assertIn("去除目标",messages[0]["text"])
        self.notify.assert_called_once()

    def test_repeated_invalid_geometry_fails_closed(self):
        bad = dict(self.first, polygons=[[[100,100],[100,100],[100,100]]])
        with self.assertRaisesRegex(ValueError,"定位轮廓面积无效"):
            self.run_case(bad,bad)
        self.assertEqual(self.worker.chat.call_count,2)
