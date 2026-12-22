import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from PIL import Image
from zhengdao.learning_center import LearningCenter
from zhengdao.native_actions import NativeActions
from zhengdao.native_learning import LearningPanel
from zhengdao.job_guard import lease
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS


class NativePanelTest(unittest.TestCase):
    def test_real_panel(self):
        import tkinter as tk
        root = tk.Tk()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                photos = path/'photos'; photos.mkdir()
                Image.new('RGB',(160,180),(20,40,60)).save(photos/'one.png')
                center = LearningCenter(path/'data')
                jobs = Mock(); jobs.busy.return_value = False; jobs.lock = path/'lock'
                evaluations = Mock(); evaluations.busy.return_value = False
                versions = Mock()
                api = NativeActions(center,jobs,evaluations,versions,lease=lease,release=lambda:None)
                panel = LearningPanel(root,api,lambda work,done:done(work()),tk.StringVar())
                panel.vars['folder'].set(str(photos))
                panel.call('import',panel.values(['folder']),lambda r:panel.refresh())
                batch = int(panel.vars['batch'].get())
                annotate(center.database,batch,lambda *args:{k:'测试' for k in FIELDS},'fixture')
                panel.refresh();panel.page(0);root.update()
                self.assertEqual(len(panel.rows),1)
                checked,text = panel.rows[0][1]['primary'];checked.set(True);text.set('风景')
                panel.confirm()
                self.assertEqual(panel.rows[0][0]['answer']['primary'],'风景')
                panel.apply_training(dict(jobs=['round1','round2'],status='idle'))
                panel.vars['previous'].set('round1')
                panel.vars['evaluation_job'].set('round2')
                self.assertEqual(panel.version_request()['name'],'round2')
                panel.vars['eval_reviewer_model'].set('reviewer')
                evaluations.start.return_value=dict(id='fixture',status='running')
                panel.start_evaluation()
                self.assertEqual(evaluations.start.call_args.args[0]['name'],'round2')
                panel.apply_evaluation(dict(status='failed',error=None))
                panel.clear();self.assertEqual(panel.total,0)
        finally:
            root.destroy()
