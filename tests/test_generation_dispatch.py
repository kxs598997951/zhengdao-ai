import unittest
from unittest.mock import patch
import numpy as np
from zhengdao.hardware import Resources
from zhengdao.adaptive_edit import AdaptiveEdit,sd15_resolution
from zhengdao.xl import XL,edit_policy,model_inputs
from zhengdao.xl_retry import StageError,retry_stage


def gpu(ram=7.22,vram=5.01):
    return Resources('cuda','test',15.78,ram,6,vram)

class Dispatch(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((96,160,3),80,np.uint8);self.mask=np.zeros((96,160),bool);self.mask[32:40,16:112]=True
        self.args=(self.rgb,self.mask,'texture','artifacts',103);self.gen=AdaptiveEdit(XL('sdxl'),'sd15')
    def test_disk_compact_keeps_sdxl(self):
        calls=[]
        def stage(module,req,arrays):
            calls.append(req['mode']);np.testing.assert_array_equal(arrays['mask'],self.mask)
            self.assertEqual(req['seed'],103)
            if req['mode']=='disk':raise StageError('OOM',True)
            return {'policies':['compact']},self.rgb.copy()
        with patch('zhengdao.adaptive_edit.probe_isolated',return_value=gpu()),patch('zhengdao.isolated.run_stage',side_effect=stage),patch('zhengdao.adaptive_edit.run_stage') as fallback:
            self.gen.generate(*self.args);fallback.assert_not_called()
        self.assertEqual(calls,['disk','disk_compact']);self.assertEqual(self.gen.policies[0],'SDXL')
        self.assertEqual(edit_policy(gpu(),mode='disk_compact'),'disk')
    def test_sdxl_exhaust_before_fallback(self):
        with patch('zhengdao.adaptive_edit.probe_isolated',return_value=gpu(10)),patch('zhengdao.isolated.run_stage',side_effect=StageError('OOM',True)) as xl,patch('zhengdao.adaptive_edit.run_stage',return_value=({'policies':['sd15:cuda','max_side:768']},self.rgb)) as sd:
            self.gen.generate(*self.args)
            self.assertEqual([c.args[1]['mode'] for c in xl.call_args_list],['full','offload','disk','compact','disk_compact'])
            self.assertEqual(sd.call_args.args[1]['max_side'],768)
            self.assertEqual(self.gen.policies[0],'SD1.5')
    def test_sd15_high_resolution_then_resource_retry(self):
        self.gen.xl_problem='missing XL';calls=[]
        def stage(module,req,arrays):
            calls.append(req['max_side']);self.assertEqual(req['seed'],103);np.testing.assert_array_equal(arrays['mask'],self.mask)
            if req['max_side']==768:raise StageError('OOM',True)
            return {'policies':['sd15:cuda','max_side:512']},self.rgb.copy()
        with patch('zhengdao.adaptive_edit.probe_isolated',return_value=gpu(9)),patch('zhengdao.adaptive_edit.run_stage',side_effect=stage):self.gen.generate(*self.args)
        self.assertEqual(calls,[768,512]);self.assertIn('max_side:512',self.gen.policies)
    def test_nonresource_failure_never_downgrades(self):
        with patch('zhengdao.adaptive_edit.probe_isolated',return_value=gpu(10)),patch('zhengdao.isolated.run_stage',side_effect=StageError('invalid weights')) as xl,patch('zhengdao.adaptive_edit.run_stage') as sd:
            with self.assertRaisesRegex(StageError,'invalid weights'):self.gen.generate(*self.args)
            xl.assert_called_once();sd.assert_not_called()
    def test_adapter_never_dropped(self):
        self.gen.xl.adapter='approved'
        with patch('zhengdao.adaptive_edit.probe_isolated',return_value=gpu(10)),patch('zhengdao.isolated.run_stage',side_effect=StageError('OOM',True)),patch('zhengdao.adaptive_edit.run_stage') as sd:
            with self.assertRaisesRegex(ValueError,'适配器'):self.gen.generate(*self.args)
            sd.assert_not_called()
    def test_resolution_budget(self):
        self.assertEqual(sd15_resolution(gpu(9,5)),768)
        self.assertEqual(sd15_resolution(gpu(5,5)),512)
        self.assertEqual(sd15_resolution(gpu(9,3)),512)
        self.assertEqual(sd15_resolution(Resources('mps','mac',16,13)),768)
        self.assertEqual(sd15_resolution(Resources('cpu','cpu',16,10)),512)
    def test_compact_resolution_and_thin_mask(self):
        image,mask,box=model_inputs(self.rgb,self.mask,compact=True)
        self.assertLessEqual(max(image.size),1024);self.assertEqual(mask.crop(box).getextrema(),(0,255))
