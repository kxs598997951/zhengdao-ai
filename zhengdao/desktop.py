"""Native local editor. No browser or HTTP image transport."""
import argparse
import threading
import queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageDraw

from . import __version__
from .core import load_image_file, Frame
from .quality import thumbnail
from .service import Studio
from .native_runtime import release_preview, poll_status


class Desktop:
    def __init__(self, root, studio, actions=None):
        self.root, self.studio = root, studio
        self.actions = actions
        self.path = self.result = self.ticket = None
        self.mask = self.preview = self.photo = self.original_preview = None
        self.original_shape = None
        self.busy = False
        self.edit_cancel = None
        self.completions=queue.Queue()
        self.last = None
        root.title("正道的光 AI "+__version__+" | 本地客户端")
        root.geometry("1100x820")
        tabs=ttk.Notebook(root); tabs.pack(fill="both",expand=True)
        editor=ttk.Frame(tabs); tabs.add(editor,text="智能修图")
        bar=ttk.Frame(editor); bar.pack(fill="x",padx=10,pady=8)
        self.buttons=[]
        for label, fn in [("打开原图",self.open),("清除选区",self.clear),
                          ("恢复原图",self.restore),("高质量编辑",self.edit),("保存结果",self.save),
                          ("认可并保存学习样本",self.accept),("释放编辑结果",self.discard)]:
            b=ttk.Button(bar,text=label,command=fn); b.pack(side="left",padx=4); self.buttons.append(b)
        self.cancel_button=ttk.Button(bar,text='取消修图',command=self.cancel_edit)
        self.cancel_button.pack(side='left',padx=4)
        self.cancel_button.state(['disabled'])
        self.brush=tk.IntVar(value=18)
        ttk.Label(bar,text="画笔").pack(side="left")
        ttk.Scale(bar,from_=3,to=80,variable=self.brush).pack(side="left")
        settings=ttk.Frame(editor);settings.pack(fill="x",padx=10)
        self.mode=tk.StringVar(value="edit")
        ttk.Radiobutton(settings,text="局部编辑",variable=self.mode,value="edit").pack(side="left")
        ttk.Radiobutton(settings,text="生成式扩图",variable=self.mode,value="expand").pack(side="left")
        self.padding=[]
        for name in ("左","上","右","下"):
            ttk.Label(settings,text=name).pack(side="left")
            var=tk.StringVar(value="0");self.padding.append(var)
            ttk.Entry(settings,textvariable=var,width=5).pack(side="left")
        self.feather=tk.StringVar(value="2")
        ttk.Label(settings,text="羽化").pack(side="left")
        ttk.Entry(settings,textvariable=self.feather,width=4).pack(side="left")
        self.match=tk.BooleanVar(value=True);self.reference=tk.BooleanVar(value=False)
        ttk.Checkbutton(settings,text="色彩融合",variable=self.match).pack(side="left")
        ttk.Checkbutton(settings,text="使用参考",variable=self.reference).pack(side="left")
        ref=ttk.Button(settings,text="导入参考图",command=self.add_reference);ref.pack(side="left");self.buttons.append(ref)
        self.prompt=tk.Text(editor,height=3); self.prompt.pack(fill="x",padx=10)
        self.prompt.insert("1.0","")
        self.canvas=tk.Canvas(editor,bg="#252525",highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=10,pady=8)
        self.canvas.bind("<Button-1>",self.paint)
        self.canvas.bind("<B1-Motion>",self.paint)
        self.canvas.bind("<ButtonRelease-1>",lambda e:setattr(self,"last",None))
        self.status=tk.StringVar(value="打开原图并输入中文指令；未标记时尝试自动定位。")
        ttk.Label(root,textvariable=self.status,wraplength=1000).pack(fill="x",padx=10,pady=8)
        if actions is not None:
            from .native_learning import LearningPanel
            learning=ttk.Frame(tabs);tabs.add(learning,text="模型学习中心")
            self.learning=LearningPanel(learning,actions,self.task,self.status)
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(100,self.drain)
        if actions is not None: root.after(500,self.poll_learning)

    def close(self):
        if self.busy or (self.actions and (self.actions.jobs.busy() or self.actions.evaluations.busy())):
            messagebox.showinfo("任务运行中","请等待模型进程退出后关闭。")
            return
        self.studio.personal.forget()
        self.root.destroy()

    def cancel_edit(self):
        if self.edit_cancel is not None:
            self.edit_cancel.set()
            self.cancel_button.state(['disabled'])
            self.status.set('正在取消修图并清理资源……')

    def task(self, work, done):
        if self.busy: return
        self.busy=True
        for b in self.buttons: b.state(["disabled"])
        def worker():
            try:
                value=work()
                self.completions.put((done,value,None))
            except Exception as exc:
                msg=str(exc)
                self.completions.put((done,None,msg))
        threading.Thread(target=worker,daemon=True).start()

    def drain(self):
        try:
            while True:
                done,value,error=self.completions.get_nowait()
                if done is None:
                    self.status.set(value)
                else:
                    self.finish(done,value,error)
        except queue.Empty:
            pass
        finally:
            self.root.after(100,self.drain)

    def poll_learning(self):
        if not self.busy:
            def work():
                return poll_status(self.actions)
            def done(data):
                self.learning.apply_training(data[0]);self.learning.apply_evaluation(data[1])
            self.task(work,done)
        self.root.after(5000,self.poll_learning)

    def discard(self):
        if self.ticket and not messagebox.askyesno("释放结果","请确认已导出或不再需要当前高清结果。释放后不能再次导出。"):
            return
        release_preview(self)
        self.status.set("已释放高清编辑结果；保留预览。")

    def add_reference(self):
        paths=filedialog.askopenfilenames(filetypes=[("照片","*.jpg *.jpeg *.png *.tif *.tiff *.webp")])
        if not paths:return
        def work():
            for path in paths: self.studio.personal.add(load_image_file(path))
            return len(paths)
        self.task(work,lambda count:self.status.set(f"已导入 {count} 张本地参考图"))

    def finish(self,done,value,error):
        self.busy=False
        if self.edit_cancel is not None:
            self.edit_cancel = None
            self.cancel_button.state(['disabled'])
        for b in self.buttons: b.state(["!disabled"])
        if error:
            self.status.set("未完成："+error)
            messagebox.showerror("任务未完成",error)
        else:
            try: done(value)
            except Exception as exc:
                self.status.set("界面更新失败："+str(exc))

    def open(self):
        path=filedialog.askopenfilename(filetypes=[("照片","*.jpg *.jpeg *.png *.tif *.tiff *.webp *.cr3 *.cr2 *.nef *.arw *.dng *.raf *.orf *.rw2")])
        if not path:return
        self.status.set("读取原图并建立预览……")
        def work():
            frame=load_image_file(path)
            return Image.fromarray(thumbnail(frame.rgb,900)).copy(),frame.rgb.shape[:2]
        def done(value):
            release_preview(self)
            self.path=path; self.result=self.ticket=None
            self.preview,self.shape=value
            self.original_preview,self.original_shape=value
            self.mask=Image.new("L",self.preview.size)
            self.last=None
            self.draw()
            self.status.set(f"原图 {self.shape[1]}×{self.shape[0]}；输入中文指令；可选手动画笔。")
        self.task(work,done)

    def restore(self):
        if self.busy or self.original_preview is None:
            return
        if self.ticket and not messagebox.askyesno("恢复原图","当前未释放的编辑结果将被丢弃，是否继续？"):
            return
        release_preview(self)
        self.preview,self.shape=self.original_preview,self.original_shape
        self.result=None
        self.mask=Image.new("L",self.preview.size)
        self.last=None
        self.draw()
        self.status.set("已恢复原图；可重新编辑。")

    def draw(self):
        if self.preview is None:return
        overlay=Image.new("RGB",self.preview.size,(230,50,50))
        alpha=self.mask.point(lambda x:x//2)
        shown=Image.composite(overlay,self.preview,alpha)
        self.photo=ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")

    def paint(self,event):
        if self.busy or self.mask is None or self.result is not None:return
        x,y=event.x,event.y
        if not (0<=x<self.mask.width and 0<=y<self.mask.height):
            self.last=None;return
        r=max(1,int(self.brush.get())//2)
        draw=ImageDraw.Draw(self.mask)
        if self.last:draw.line([self.last,(x,y)],fill=255,width=2*r)
        draw.ellipse((x-r,y-r,x+r,y+r),fill=255)
        self.last=(x,y);self.draw()

    def clear(self):
        if self.path is None:return
        if self.result is not None:
            self.status.set("请点击恢复原图以开始新任务。");return
        self.mask=Image.new("L",self.preview.size);self.draw()

    def edit(self):
        if not self.path or self.result is not None:
            messagebox.showinfo("编辑","请先打开原图。");return
        instruction=self.prompt.get("1.0","end").strip()
        if not instruction:
            messagebox.showinfo("编辑","请输入中文修图指令。");return
        from .native_options import edit_options
        try: options=edit_options(self.mode.get(),[v.get() for v in self.padding],self.feather.get(),self.match.get())
        except ValueError as exc: self.status.set(str(exc));return
        reference=self.reference.get()
        path,mask=self.path,self.mask.copy() if self.mask.getbbox() and options["padding"] is None else None
        if self.busy: return
        from .cancellation import scope, check
        self.edit_cancel = threading.Event()
        event = self.edit_cancel
        self.cancel_button.state(['!disabled'])
        self.status.set("正在理解照片、生成及复核；详细资源信息见控制台。")
        def work():
            self.studio.personal.forget()
            frame=load_image_file(path)
            if frame.rgb.shape[:2]!=self.shape:raise ValueError("原图尺寸已变化，请重新打开。")
            area=np.asarray(mask.resize(frame.rgb.shape[1::-1],Image.Resampling.NEAREST))>0 if mask is not None else None
            from contextlib import nullcontext
            guard=self.actions.lease(self.actions.jobs.lock) if self.actions else nullcontext()
            if self.actions and (self.actions.jobs.busy() or self.actions.evaluations.busy()):
                raise ValueError("模型训练或评估正在运行")
            with guard, scope(event):
                from .hardware import probe_isolated
                try:
                    editor=self.studio.require_editor(lambda msg:self.completions.put((None,msg,None)))
                    outcome=editor.run(frame,instruction,area,reference=self.studio.personal.nearest(frame) if reference else None,**options)
                    check()
                finally:
                    import gc
                    gc.collect()
                    try:
                        remaining=probe_isolated().status()
                        print('编辑结束后资源实测:',remaining,flush=True)
                    except Exception as exc:
                        print('编辑结束后资源检测失败:',exc,flush=True)
            if event.is_set():
                raise ValueError('用户已取消修图任务')
            ticket=self.studio.personal.remember(outcome)
            return ticket,Image.fromarray(thumbnail(outcome.result.rgb,900)).copy(),outcome.report
        def done(value):
            self.ticket,self.preview,report=value
            self.result=True;self.mask=Image.new("L",self.preview.size);self.draw()
            route=report["attempts"][report["selected"]]["offload"]
            label=route[0] + ("（"+route[1]+"）" if route[0]=="SD1.5" else "")
            reason=report["attempts"][report["selected"]]["judge"]["reason"]
            self.status.set(label+" 生成完成；"+("自动复核通过，请检查细节" if report["passed"] else "复核未通过（仅供诊断，不进入学习库）："+reason[:100]))
        self.task(work,done)

    def save(self):
        if not self.ticket:return
        try:
            report=self.studio.personal.get(self.ticket).report
        except ValueError as exc:
            self.status.set(str(exc));return
        if report.get("quality_protocol")=="multi_view_v1" and report.get("passed") is not True:
            if not messagebox.askyesno("诊断导出","本次生成未通过完整质量复核，可能存在结构、纹理或光影问题。仅作为诊断结果导出，是否继续？"):
                return
        path=filedialog.asksaveasfilename(defaultextension=".jpg",filetypes=[("JPEG","*.jpg"),("PNG","*.png")])
        if not path:return
        ticket=self.ticket
        def work():
            item=self.studio.personal.get(ticket)
            suffix=Path(path).suffix.lower()
            if suffix not in (".jpg",".jpeg",".png"):raise ValueError("仅支持 JPG 或 PNG。")
            with open(path,"xb") as out:
                im=Image.fromarray(item.result.rgb)
                if suffix==".png":im.save(out,format="PNG",icc_profile=item.result.icc)
                else:im.save(out,format="JPEG",quality=100,subsampling=0,icc_profile=item.result.icc)
            return path
        self.task(work,lambda p:self.status.set("已保存："+p))

    def accept(self):
        if not self.ticket:return
        try:
            report=self.studio.personal.get(self.ticket).report
        except ValueError as exc:
            self.status.set(str(exc));return
        if report.get("quality_protocol")=="multi_view_v1" and report.get("passed") is not True:
            self.status.set("复核未通过；仅供查看或诊断导出，不能作为认可学习样本。");return
        if not messagebox.askyesno("学习样本","确认将原图、结果、遮罩及报告保存到本地学习样本库？请先导出结果。"):return
        ticket=self.ticket
        def done(_):
            self.ticket=None;self.status.set("学习样本已保存；尚未执行训练。")
        self.task(lambda:self.studio.personal.accept(ticket),done)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",type=Path,default=Path(__file__).resolve().parent.parent/"models")
    parser.add_argument("--personal-dir",type=Path,help="学习数据根目录；默认项目 local-data，兼容已有旧数据")
    parser.add_argument('--experimental-sam2', type=Path, help='本地可信 SAM2 checkpoint，仅实验测试')
    parser.add_argument('--sam2-config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--sam2-device', choices=('cpu','cuda','mps'), default='cpu')
    parser.add_argument('--experimental-vision-base', type=Path)
    parser.add_argument('--experimental-vision-adapter', type=Path)
    args=parser.parse_args()
    from .storage import resolve_layout, configure_cache, describe
    try:
        args.models,args.personal_dir = resolve_layout(models=args.models,personal=args.personal_dir)
        configure_cache()
        storage_report=describe(args.personal_dir,args.models)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    import json
    print('本地存储：',json.dumps(storage_report,ensure_ascii=False),flush=True)
    if not args.personal_dir.is_relative_to(Path(__file__).resolve().parent.parent):
        print('学习数据使用已有或指定的外部目录，不自动迁移。',flush=True)
    if bool(args.experimental_vision_base) != bool(args.experimental_vision_adapter):
        parser.error('候选视觉模型必须同时指定基础权重与适配器。')
    override = (args.experimental_vision_base, args.experimental_vision_adapter) if args.experimental_vision_adapter else None
    from .sam_auto import AutoSAM2
    predictor = AutoSAM2(args.models)
    if args.experimental_sam2:
        from .sam_runtime import LocalSAM2
        predictor = LocalSAM2(args.experimental_sam2, args.sam2_config, args.sam2_device)
    from .inference_binding import selection
    selected = selection(args.models, args.personal_dir, vision_override=override)
    root=tk.Tk()
    if override is not None:
        root.title("正道的光 AI — 未验收视觉候选")
    studio=Studio(args.models,predictor=predictor,**selected)
    from .learning_center import LearningCenter
    from .learning_jobs import Jobs
    from .evaluation_jobs import Evaluations
    from .learning_versions import Versions
    from .native_actions import NativeActions
    from .job_guard import lease
    from .local_engines import ManagedVision
    from .deployment import vision_paths
    import sys
    binary=args.models/"runtime"/("llama-server.exe" if sys.platform=="win32" else "llama-server")
    paths=vision_paths(args.models)
    worker=ManagedVision(binary,*paths) if binary.is_file() and all(p.is_file() for p in paths) else None
    jobs=Jobs(selected['data_dir'],args.models)
    def release():
        if studio.personal.pending is not None:
            raise ValueError("请先导出并释放当前高清编辑结果，再启动训练或评估。")
        import gc
        gc.collect()
    actions=NativeActions(LearningCenter(selected['data_dir'],worker),jobs,Evaluations(jobs),
                          Versions(selected['data_dir'],args.models,jobs),lease=lease,release=release)
    Desktop(root,studio,actions)
    if override is not None:
        root.title("正道的光 AI — 未验收视觉候选")
    root.mainloop()


if __name__=="__main__":
    main()
