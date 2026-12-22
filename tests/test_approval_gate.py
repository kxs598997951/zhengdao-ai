import json
import tempfile
import unittest
from pathlib import Path
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import Registry, WEIGHT


class ApprovalTest(unittest.TestCase):
    def test_registry_requires_comprehensive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=root/'base'; base.mkdir(); (base/'model.safetensors').write_bytes(b'base')
            a=root/'adapter'; a.mkdir(); (a/WEIGHT).write_bytes(b'weight'); sha=fingerprint(a/WEIGHT)
            def write(p,v): p.write_text(json.dumps(v))
            write(a/'training.json',dict(status='candidate_unverified',base_snapshot=tree_snapshot(base),adapter_sha256=sha))
            primary=root/'primary.json'; write(primary,dict(schema=1,adapter_sha256=sha,reconstruction_screen_passed=True,samples=20,semantic_review_required=True))
            reg=Registry(root/'registry.json',base)
            with self.assertRaises(ValueError): reg.approve('old',a,primary,'human','notes')
            rows=[dict(id=str(i),group=str(i%2)) for i in range(20)]
            reviews=[dict(r,kind='generation',baseline={'verdict':'contradicted'},candidate={'verdict':'supported'}) for r in rows]
            report=root/'report.json'; data=dict(schema=1,kind='generation',screen_passed=True,approved_for_activation=False,comparable_policy=True,external_snapshot=dict(minimum=20,rows=rows),semantic=dict(semantic_screen_passed=True,rows=reviews),primary_report=str(primary),binding=dict(training=fingerprint(a/'training.json'),weights={WEIGHT:sha},primary=fingerprint(primary)))
            write(report,data)
            with self.assertRaises(ValueError): reg.approve('legacy',a,report,'human','notes')
            from zhengdao.external_inference import reviewer_binding
            from types import SimpleNamespace
            model,proj=root/'reviewer',root/'proj'; model.write_bytes(b'reviewer'); proj.write_bytes(b'projection')
            data['reviewer'],_=reviewer_binding(SimpleNamespace(model=model,mmproj=proj),'source-b','source-a',dict(base=tree_snapshot(base),current={},parent=None))
            write(report,data); reg.approve('v1',a,report,'human','notes'); reg.activate('v1'); self.assertEqual(reg.current(),a)
            data['semantic']['rows'][0]['candidate']['verdict']='uncertain'; write(report,data)
            with self.assertRaises(ValueError): reg.current()
            with self.assertRaises(ValueError): reg.approve('v2',a,report,'human','notes')
            reg.rollback(); self.assertIsNone(reg.current())
