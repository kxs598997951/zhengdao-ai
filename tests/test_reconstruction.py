import json
import unittest
from unittest.mock import Mock
import numpy as np
from zhengdao.core import Frame
from zhengdao.quality import Editor
from zhengdao.reconstruction import reconstruction_regions,context_compose,detail_windows
from zhengdao.removal import proposal_area


class Vision:
    def __init__(self,operation='fill',details=None,globals=None):
        self.operation=operation;self.details=iter(details or []);self.globals=iter(globals or []);self.calls=[]
    def chat(self,payload,context):
        fields=payload['response_format']['json_schema']['schema']['properties']
        user=payload['messages'][1]['content'];self.calls.append((set(fields),user[0]['text'],sum(x['type']=='image_url' for x in user)))
        if 'visible_content' in fields:
            result={k:'可见证据' for k in fields}
        elif 'operation' in fields:
            result=dict(operation=self.operation,scene='光照与纹理',protect='保留人物结构',shadow='方向',prompt='natural texture',negative='artifacts')
        elif 'identity_ok' in fields:
            result=dict(intent=True,identity_ok=True,geometry_ok=True,texture_ok=True,lighting_ok=True,seam_ok=True,score=95,reason='符合',revised_prompt='repair fine texture',negative='deformed geometry')
            result.update(next(self.details,{}))
        else:
            result=dict(intent=True,shadow_ok=True,seam_ok=True,score=95,reason='符合',revised_prompt='repair lighting',negative='seams')
            result.update(next(self.globals,{}))
        return json.dumps(result)


class Generator:
    enhanced_quality=True
    def __init__(self,outputs=None):self.policies=['SDXL','test'];self.calls=[];self.outputs=iter(outputs or [])
    def generate(self,rgb,mask,prompt,negative,seed):
        self.calls.append((rgb.shape,mask.copy(),prompt,negative,seed))
        fn=next(self.outputs,None)
        result=fn(rgb,mask) if fn else np.full_like(rgb,80)
        mask[:]=True
        return result


class Reconstruction(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((180,260,3),120,np.uint8);self.mask=np.zeros(self.rgb.shape[:2],bool);self.mask[50:100,60:90]=True
    def run_case(self,vision=None,gen=None,rgb=None,mask=None,**kwargs):
        v=vision or Vision();g=gen or Generator();rgb=self.rgb if rgb is None else rgb;mask=self.mask if mask is None else mask
        return Editor(v,g).run(Frame(rgb),'修改目标并保留其他区域',mask,match=False,**kwargs),v,g
    def test_multi_view_preserves_source(self):
        before=self.rgb.copy();item,v,g=self.run_case()
        self.assertTrue(item.report['passed']);self.assertEqual(item.report['quality_protocol'],'multi_view_v1')
        np.testing.assert_array_equal(item.result.rgb[~self.mask],before[~self.mask]);np.testing.assert_array_equal(self.rgb,before)
        self.assertEqual([c[2] for c in v.calls],[1,3,3,5])
        self.assertIn('保留人物结构',v.calls[2][1]);self.assertEqual(len(g.calls),1)
    def test_identity_veto_and_specific_retry(self):
        item,v,g=self.run_case(Vision(details=[dict(identity_ok=False,reason='面部变形',score=99),{}]))
        self.assertEqual(item.report['selected'],1);self.assertFalse(item.report['attempts'][0]['passed']);self.assertTrue(item.report['passed'])
        self.assertIn('面部变形',item.report['attempts'][0]['judge']['reason']);self.assertEqual(g.calls[1][2],'repair fine texture')
        self.assertNotEqual(g.calls[0][4],g.calls[1][4])
    def test_global_veto(self):
        item,v,g=self.run_case(Vision(globals=[dict(intent=False,score=99),dict(intent=False,score=98)]))
        self.assertFalse(item.report['passed']);self.assertEqual(len(g.calls),2)
    def test_no_change_does_not_win(self):
        item,v,g=self.run_case(Vision(globals=[dict(score=100),dict(score=60)]),Generator([lambda rgb,mask:rgb,lambda rgb,mask:np.full_like(rgb,80)]))
        self.assertFalse(item.report['passed']);self.assertEqual(item.report['selected'],1)
    def test_distant_targets_get_local_resolution(self):
        rgb=np.full((1200,2400,3),120,np.uint8);mask=np.zeros(rgb.shape[:2],bool)
        mask[60:70,90:100]=True;mask[1050:1060,2250:2260]=True
        item,v,g=self.run_case(rgb=rgb,mask=mask)
        self.assertTrue(item.report['passed']);self.assertEqual(len(g.calls),2)
        self.assertTrue(all(max(c[0][:2])<400 for c in g.calls));self.assertEqual(len(item.report['attempts'][0]['regions']),2)
        np.testing.assert_array_equal(item.result.rgb[~mask],rgb[~mask]);self.assertTrue((item.result.rgb[mask]==80).all())
        self.assertEqual(sum('operation' in x[0] for x in v.calls),3)
    def test_one_distant_region_unchanged_veto(self):
        rgb=np.full((600,1600,3),120,np.uint8);mask=np.zeros(rgb.shape[:2],bool);mask[30:50,30:50]=True;mask[530:550,1530:1550]=True
        f=lambda rgb,mask:rgb
        g=Generator([f,lambda rgb,mask:np.full_like(rgb,80),f,lambda rgb,mask:np.full_like(rgb,90)])
        item,_,_=self.run_case(gen=g,rgb=rgb,mask=mask)
        self.assertFalse(item.report['passed']);self.assertTrue(item.report['attempts'][0]['local_reviews'][0]['unchanged'])
    def test_close_components_merge(self):
        mask=np.zeros((1200,2400),bool);mask[30:40,30:40]=True;mask[100:110,90:100]=True
        self.assertEqual(len(reconstruction_regions(mask)),1)
    def test_thin_pixel_not_lost_in_downsampling(self):
        mask=np.zeros((1200,2400),bool);mask[5,5]=True;mask[1199,2399]=True
        self.assertEqual(sum(int(mask[r].sum()) for r in reconstruction_regions(mask)),2)
    def test_color_reference_excludes_generated_band(self):
        area=self.mask;src=self.rgb;work=proposal_area(area,1);candidate=src.copy();candidate[work]=40
        result=context_compose(src,candidate,area,work,match=True)
        self.assertTrue((result[area]==40).all());np.testing.assert_array_equal(result[~area],src[~area])
    def test_color_reference_corrects_consistent_offset(self):
        area=self.mask;work=proposal_area(area,1);src=self.rgb;candidate=src.copy()-8;candidate[work]=72
        result=context_compose(src,candidate,area,work,match=True)
        self.assertTrue((result[area]==80).all());np.testing.assert_array_equal(result[~area],src[~area])
    def test_high_resolution_detail_windows(self):
        area=np.zeros((1600,2400),bool);area[600:650,:]=True
        windows=detail_windows(area);self.assertGreaterEqual(len(windows),2);self.assertLessEqual(len(windows),4)
        self.assertTrue(all(max(s.stop-s.start for s in r)<=768 and area[r].any() for r in windows))
    def test_fill_preserves_contours_when_requested(self):
        rgb=self.rgb.copy();rgb[self.mask]=210
        item,_,_=self.run_case(rgb=rgb)
        self.assertTrue(item.report['passed'])
    def test_removal_recolor_rejected(self):
        rgb=self.rgb.copy();rgb[55:95,65:85]=(220,30,50)
        def gray(src,mask):
            out=src.copy();out[(src[:,:,0]==220)]=160;return out
        item,_,_=self.run_case(Vision(operation='remove'),Generator([gray,gray]),rgb=rgb)
        self.assertFalse(item.report['passed']);self.assertTrue(item.report['attempts'][0]['local_reviews'][0]['residual'])
    def test_outpaint_preserves_original(self):
        item=Editor(Vision(operation='outpaint'),Generator()).run(Frame(self.rgb),'扩展背景',padding=[0,0,40,0],match=False)
        self.assertTrue(item.report['passed']);np.testing.assert_array_equal(item.result.rgb[:,:260],self.rgb)
