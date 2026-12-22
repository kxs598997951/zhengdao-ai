import sys, time, tempfile, unittest, tkinter as tk
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image
import zhengdao
from zhengdao.learning_center import LearningCenter
from zhengdao.native_actions import NativeActions
from zhengdao.job_guard import lease

def load(path):
    with Image.open(path) as im: return SimpleNamespace(rgb=np.array(im.convert('RGB')),icc=None)
def thumb(rgb,side=768):
    im=Image.fromarray(rgb);im.thumbnail((side,side));return np.array(im)
class DesktopTest(unittest.TestCase):
    def test_joint_window(self):
        core=ModuleType('zhengdao.core');core.load_image_file=load;core.Frame=SimpleNamespace
        quality=ModuleType('zhengdao.quality');quality.thumbnail=thumb
        service=ModuleType('zhengdao.service');service.Studio=Mock()
        with patch.dict(sys.modules,{'zhengdao.core':core,'zhengdao.quality':quality,'zhengdao.service':service}),patch.object(zhengdao,'__version__','test',create=True):
            from zhengdao import desktop as desktop_module
            Desktop=desktop_module.Desktop
        root=tk.Tk()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp); photos=p/'photos';photos.mkdir();src=photos/'a.png';Image.new('RGB',(180,160),(30,50,80)).save(src)
                center=LearningCenter(p/'data');jobs=Mock();jobs.busy.return_value=False;jobs.lock=p/'lock';jobs.status.return_value=dict(jobs=[],status='idle')
                ev=Mock();ev.busy.return_value=False;ev.status.return_value=dict(status='idle')
                personal=Mock(); personal.remember.return_value='ticket'
                def edit(frame,instruction,area,**options):
                    self.assertEqual(instruction,'移除测试区域');self.assertTrue(area.any());out=frame.rgb.copy();out[area]=200
                    return SimpleNamespace(result=SimpleNamespace(rgb=out,icc=None),report={'passed':True})
                editor=Mock();editor.run.side_effect=edit
                api=NativeActions(center,jobs,ev,Mock(),lease=lease,release=lambda:None)
                app=Desktop(root,SimpleNamespace(personal=personal,editor=editor),api)
                def wait():
                    until=time.monotonic()+5
                    while app.busy and time.monotonic()<until: root.update();time.sleep(.01)
                    self.assertFalse(app.busy,app.status.get());self.assertFalse(app.status.get().startswith(('未完成','界面更新失败')),app.status.get())
                with patch.object(desktop_module.filedialog,'askopenfilename',return_value=str(src)),patch.object(desktop_module.messagebox,'showerror',side_effect=AssertionError('unexpected dialog')),patch.object(desktop_module.messagebox,'askyesno',return_value=True):
                    app.open();wait();self.assertEqual(app.shape,(160,180))
                    app.paint(SimpleNamespace(x=80,y=70));app.prompt.insert('1.0','移除测试区域');app.edit();wait();self.assertEqual(app.ticket,'ticket')
                    personal.get.return_value=personal.remember.call_args.args[0]
                    dest=p/'out.png'
                    with patch.object(desktop_module.filedialog,'asksaveasfilename',return_value=str(dest)):app.save();wait()
                    with Image.open(dest) as im:self.assertEqual(im.size,(180,160))
                    app.discard();self.assertIsNone(app.ticket)
                    app.learning.vars['folder'].set(str(photos));app.learning.call('import',app.learning.values(['folder']),lambda r:app.learning.refresh());wait()
                    self.assertEqual(center.dispatch('status',{})['photos'],1)
                    self.assertEqual(app.learning.vars['batch'].get(),'1')
                    app.close();root=None
        finally:
            if root is not None:root.destroy()
if __name__=='__main__':unittest.main()
