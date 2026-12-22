import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from zhengdao.learning_center import LearningCenter
from zhengdao.native_actions import NativeActions
from zhengdao.job_guard import lease
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS


class NativeIntegrationTest(unittest.TestCase):
    def test_tk_button_to_local_database(self):
        import tkinter as tk
        from tkinter import ttk
        try:
            window = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                photos = root/'photos'; photos.mkdir()
                Image.new('RGB',(160,180),(20,40,60)).save(photos/'one.png')
                center = LearningCenter(root/'data')
                jobs = SimpleNamespace(busy=lambda:False,lock=root/'resource.lock')
                evaluations = SimpleNamespace(busy=lambda:False)
                api = NativeActions(center,jobs,evaluations,None,lease=lease,release=lambda:None)
                result = []
                button = ttk.Button(window,text='导入',command=lambda:result.append(api.dispatch('import',{'folder':str(photos)})))
                button.pack(); window.update(); button.invoke()
                batch = result[0]['batch']
                self.assertEqual(result[0]['added'],1)
                annotate(center.database,batch,lambda *args:{k:'测试' for k in FIELDS},'fixture')
                req = dict(batch=batch,model_id='fixture')
                row = api.dispatch('list',req)['items'][0]
                self.assertTrue(center.thumbnail(row['digest']).startswith(b'\xff\xd8'))
                patch = dict(digest=row['digest'],revision=0,fields={'primary':'风景'})
                self.assertEqual(api.dispatch('confirm',dict(req,changes=[patch]))['confirmed'],1)
                self.assertEqual(api.dispatch('list',req)['items'][0]['answer']['primary'],'风景')
                self.assertEqual(api.dispatch('status',{})['photos'],1)
        finally:
            window.destroy()
