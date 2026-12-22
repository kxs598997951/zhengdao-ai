import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.semantic_evaluation import screen


class SemanticTest(unittest.TestCase):
    def test_blind_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'image.png'; Image.new('RGB',(16,16)).save(p)
            cases=[dict(id=str(i),group=str(i),kind='vision',question='describe',images=[p],baseline='wrong',candidate='right') for i in range(2)]
            calls=[]
            def judge(kind,question,images,answer):
                calls.append(answer)
                return dict(verdict='supported' if answer=='right' else 'contradicted',reason='fixture')
            report=screen(cases,judge,minimum=2)
            self.assertTrue(report['semantic_screen_passed']); self.assertFalse(report['approved_for_activation'])
            self.assertEqual(len(calls),4)
            cases[0].update(baseline='right',candidate='wrong')
            self.assertFalse(screen(cases,judge,minimum=2)['semantic_screen_passed'])
            with self.assertRaises(ValueError): screen([cases[0],cases[0]],judge)
            with self.assertRaises(ValueError): screen(cases,lambda *a:dict(verdict='supported',reason=''))
