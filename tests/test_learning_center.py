import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.learning_center import LearningCenter
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS


class CenterTest(unittest.TestCase):
    def test_import_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); photos=root/'photos'; photos.mkdir()
            Image.new('RGB',(160,180),(1,2,3)).save(photos/'a.png')
            center=LearningCenter(root/'data')
            self.assertEqual(center.status()['photos'],0)
            with self.assertRaises(ValueError): center.dispatch('import',{'folder':'relative'})
            batch=center.dispatch('import',{'folder':str(photos)})['batch']
            self.assertEqual(center.status()['photos'],1)
            self.assertEqual(center.dispatch('import',{'folder':str(photos)})['duplicate'],1)
            with self.assertRaises(ValueError): center.dispatch('annotate',{'batch':batch})
            answer={k:'测试' for k in FIELDS}
            annotate(center.database,batch,lambda *a:answer,'fixture')
            req=dict(batch=batch,model_id='fixture')
            row=center.dispatch('list',req)['items'][0]
            self.assertTrue(center.thumbnail(row['digest']).startswith(b'\xff\xd8'))
            patch=dict(digest=row['digest'],revision=0,fields={'primary':'风景'})
            self.assertEqual(center.dispatch('confirm',dict(req,changes=[patch]))['confirmed'],1)
            self.assertEqual(center.dispatch('list',req)['items'][0]['fields'],['primary'])
            with self.assertRaises(ValueError): center.dispatch('confirm',dict(req,changes=[patch]))
            self.assertEqual(center.status()['models'][0]['count'],1)
