import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from PIL import Image
from zhengdao.core import Frame, expand
from zhengdao.quality import Outcome
from zhengdao.edit_acceptance import inventory,run,human_review,localization_metrics,identity,sha


class Acceptance(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name);self.source=self.root/'source';self.source.mkdir()
        self.out=self.root/'out';self.corpus=self.root/'training';self.corpus.mkdir()
        rng=np.random.default_rng(42);self.cases=[];self.truth={}
        for i in range(20):
            rgb=rng.integers(0,256,(160,180,3),dtype=np.uint8)
            m=np.zeros((160,180),bool)
            if i%4==0:m[20:22,30:150]=True
            elif i%4==1:m[20:35,20:35]=True;m[90:110,120:140]=True
            elif i%4==2:m[20:70,20:70]=True;m[30:60,30:60]=False
            else:m[40:110,50:130]=True
            src=f'{i}.png';mask=f'{i}.mask.png';Image.fromarray(rgb).save(self.source/src);Image.fromarray(m.astype(np.uint8)*255).save(self.source/mask)
            intent=('remove','fill','outpaint')[i%3]
            self.cases.append(dict(id=f'case-{i}',group=f'group-{i%5}',scene=f'scene-{i%5}',geometry=f'geometry-{i%4}',instruction=f'编辑意图-{i}',intent=intent,source=src,target=mask,annotator='标注人员',padding=[0,0,16,0]))
            self.truth[f'编辑意图-{i}']=(m,intent)
        self.write_corpus([dict(digest='a'*64,dhash=0)])
    def write_corpus(self,photos):
        (self.corpus/'manifest.json').write_text(json.dumps({'photos':photos}),encoding='utf-8')
    def editor(self,fail=None):
        def edit(source,instruction,**kwargs):
            mask,intent=self.truth[instruction];rgb=source.rgb.copy();base=source
            if intent=='outpaint':base,mask=expand(source,kwargs['padding']);rgb=base.rgb.copy()
            else:self.assertEqual(kwargs,{})
            rgb[mask]=123
            if fail==instruction:
                rgb[0,0]=255-rgb[0,0]
            return Outcome(base,mask,Frame(rgb),{'passed':True,'plan':{'operation':intent}})
        e=Mock();e.run.side_effect=edit;return e
    def test_multi_scene_and_geometry(self):
        report=run(self.source,self.cases,self.out,self.editor(),corpora=[self.corpus])
        self.assertTrue(report['coverage_ready']);self.assertTrue(report['screen_passed']);self.assertFalse(report['accepted']);self.assertEqual(len(report['rows']),20)
        self.assertTrue(all(r['protected_equal'] for r in report['rows']))
        self.assertTrue(all(r['localization']['iou']==1 for r in report['rows'] if r['localization']))
        self.assertEqual(len(list(self.out.glob('*.png'))),40)
        self.assertTrue(report['historical_manifest_screen'])
    def test_model_overconfident_protected_change_veto(self):
        report=run(self.source,self.cases[:2],self.out,self.editor('编辑意图-0'))
        self.assertFalse(report['screen_passed']);self.assertFalse(report['rows'][0]['protected_equal']);self.assertTrue(report['rows'][0]['auto_review'])
        self.assertFalse(report['coverage_ready']);self.assertFalse(report['historical_manifest_screen'])
    def test_metrics_veto_overreach_and_miss(self):
        target=np.zeros((160,180),bool);target[20:50,20:50]=True
        bad=target.copy();bad[0,0]=True
        self.assertFalse(localization_metrics(bad,target,target)['passed'])
        bad=target.copy();bad[20:35]=False
        self.assertFalse(localization_metrics(bad,target,target)['passed'])
        allowed=target.copy();allowed[19,20]=True
        self.assertTrue(localization_metrics(target,target,allowed)['passed'])
    def test_duplicate_and_training_manifest_leakage(self):
        dup=dict(self.cases[0],id='other')
        with self.assertRaisesRegex(ValueError,'重复'):inventory(self.source,[self.cases[0],dup])
        d,h=identity(np.asarray(Image.open(self.source/'0.png')));self.write_corpus([dict(digest=d,dhash=h)])
        with self.assertRaisesRegex(ValueError,'重复'):inventory(self.source,[self.cases[0]],[self.corpus])
    def test_path_escape_and_mask_validation(self):
        Image.new('RGB',(180,160)).save(self.root/'external.png')
        with self.assertRaisesRegex(ValueError,'独立素材'):inventory(self.source,[dict(self.cases[0],source='../external.png')])
        Image.new('L',(180,160),128).save(self.source/'bad.png')
        with self.assertRaisesRegex(ValueError,'二值'):inventory(self.source,[dict(self.cases[0],target='bad.png')])
    def test_run_retains_failures_and_continues(self):
        e=self.editor();fn=e.run.side_effect
        def fail(source,instruction,**kw):
            if instruction=='编辑意图-0':raise ValueError('定位失败')
            return fn(source,instruction,**kw)
        e.run.side_effect=fail
        result=run(self.source,self.cases[:2],self.out,e)
        self.assertEqual([r['status'] for r in result['rows']],['failed','evaluated']);self.assertFalse(result['screen_passed'])
    def review_rows(self,report):
        return [dict(id=r['id'],output_sha256=r['output_sha256'],intent=True,identity=True,geometry=True,texture=True,lighting=True,seam=True,reason='人工证据') for r in report['rows']]
    def test_fixture_never_accepted(self):
        report=run(self.source,self.cases,self.out,self.editor(),corpora=[self.corpus])
        reviews=self.review_rows(report)
        with self.assertRaisesRegex(ValueError,'独立'):human_review(self.out,reviews,reviewer='标注人员',declared_independent=True)
        self.assertFalse(human_review(self.out,reviews,reviewer='另一个审核者',declared_independent=True)['accepted'])
    def test_human_review_tampering_rejected(self):
        report=run(self.source,self.cases[:2],self.out,self.editor());reviews=self.review_rows(report)
        (self.out/report['rows'][0]['output']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'原始输出'):human_review(self.out,reviews,reviewer='另一个审核者',declared_independent=True)
    def test_reference_mask_changes_detected(self):
        e=self.editor();fn=e.run.side_effect
        def edit(source,instruction,**kw):
            if instruction=='编辑意图-0':
                m=np.zeros((160,180),np.uint8);m[25:30,25:30]=255;Image.fromarray(m).save(self.source/'0.mask.png')
            return fn(source,instruction,**kw)
        e.run.side_effect=edit
        with self.assertRaisesRegex(ValueError,'发生变化'):run(self.source,self.cases[:2],self.out,e)
        self.assertFalse((self.out/'report.json').exists())
