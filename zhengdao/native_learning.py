"""Native Tk learning workspace. No browser or HTTP transport."""
import io
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from .native_runtime import scroll_page

FIELDS = dict(primary='主要题材', tags='其他标签', visible_content='可见内容',
              spatial_relations='空间关系', materials='材质纹理', lighting='光影',
              occlusion='遮挡', uncertainty='不确定内容')


class LearningPanel:
    def __init__(self, parent, api, task, status):
        self.api, self.task, self.status = api, task, status
        self.rows, self.offset, self.total = [], 0, 0
        self.models = []
        self.vars = {}
        self.eval_id = None
        self.last_eval_report = None
        self.last_eval_log = None
        tabs = ttk.Notebook(parent)
        tabs.pack(fill='both', expand=True)
        self.material, self.training, self.evaluation = [ttk.Frame(tabs) for _ in range(3)]
        for frame, title in zip((self.material,self.training,self.evaluation),('素材与审核','持续训练','评估与版本')):
            tabs.add(frame,text=title)
        self.training=scroll_page(self.training)
        self.evaluation=scroll_page(self.evaluation)
        self.build_material()
        self.build_training()
        self.build_evaluation()

    def field(self, parent, key, title, default='', path=None, choices=None):
        row = ttk.Frame(parent); row.pack(fill='x',padx=5,pady=2)
        ttk.Label(row,text=title,width=22).pack(side='left')
        var = self.vars[key] = tk.StringVar(value=default)
        if choices is not None:
            widget = ttk.Combobox(row,textvariable=var,values=choices,state='readonly')
        else:
            widget = ttk.Entry(row,textvariable=var)
        widget.pack(side='left',fill='x',expand=True)
        if path:
            def browse():
                value = filedialog.askdirectory() if path=='dir' else filedialog.askopenfilename()
                if value: var.set(value)
            ttk.Button(row,text='选择',command=browse).pack(side='right')
        return widget

    def button(self, parent, title, fn):
        ttk.Button(parent,text=title,command=fn).pack(side='left',padx=3,pady=3)

    def call(self, action, req=None, done=None):
        self.task(lambda:self.api.dispatch(action,req or {}),done or self.show)

    def show(self, value):
        self.status.set(json.dumps(value,ensure_ascii=False)[:1000])

    def values(self, keys):
        return {key:self.vars[key].get() for key in keys}

    def request(self):
        return dict(batch=int(self.vars['batch'].get()),model_id=self.vars['model_id'].get())

    def build_material(self):
        p=self.material
        self.field(p,'folder','素材文件夹',path='dir')
        self.batch=self.field(p,'batch','批次',choices=[])
        self.model=self.field(p,'model_id','标注模型',choices=[])
        self.batch.bind('<<ComboboxSelected>>',lambda e:self.select_batch())
        self.model.bind('<<ComboboxSelected>>',lambda e:self.clear())
        bar=ttk.Frame(p);bar.pack(fill='x')
        self.button(bar,'刷新',self.refresh)
        self.button(bar,'导入',lambda:self.call('import',self.values(['folder']),lambda r:self.refresh()))
        self.button(bar,'自动标注',lambda:self.material_call('annotate',lambda r:self.refresh()))
        self.button(bar,'查看素材',lambda:self.page(0))
        self.button(bar,'上一页',lambda:self.page(max(0,self.offset-8)))
        self.button(bar,'下一页',lambda:self.page(self.offset+8) if self.offset+8<self.total else None)
        self.button(bar,'确认勾选字段',self.confirm)
        canvas=tk.Canvas(p,highlightthickness=0)
        scroll=ttk.Scrollbar(p,orient='vertical',command=canvas.yview)
        scroll.pack(side='right',fill='y');canvas.pack(fill='both',expand=True)
        canvas.configure(yscrollcommand=scroll.set)
        self.cards=ttk.Frame(canvas)
        window=canvas.create_window((0,0),window=self.cards,anchor='nw')
        self.cards.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width))

    def material_call(self, action, done):
        try: req=self.request()
        except ValueError: self.status.set('请先选择批次');return
        self.call(action,req,done)

    def refresh(self):
        self.call('status',done=self.apply_status)

    def apply_status(self,data):
        self.clear()
        self.models=data['models']
        self.batch.configure(values=[str(x['id']) for x in data['batches']])
        if self.vars['batch'].get() not in self.batch['values']:
            self.vars['batch'].set(str(data['batches'][0]['id']) if data['batches'] else '')
        self.select_batch()
        self.status.set('去重后素材 '+str(data['photos'])+' 张')

    def select_batch(self):
        self.clear()
        values=[m['model_id'] for m in self.models if str(m['batch'])==self.vars['batch'].get()]
        self.model.configure(values=values)
        if self.vars['model_id'].get() not in values:
            self.vars['model_id'].set(values[0] if values else '')

    def clear(self):
        for widget in self.cards.winfo_children(): widget.destroy()
        self.rows=[]
        self.offset=self.total=0

    def page(self, offset):
        try: req=self.request()
        except ValueError: self.status.set('请先选择批次');return
        if not req['model_id']: self.status.set('请先完成自动标注');return
        def work():
            data=self.api.dispatch('list',dict(req,offset=offset,limit=8))
            for item in data['items']:
                item['thumbnail']=self.api.center.thumbnail(item['digest'])
            return data
        def done(data):
            try: current=self.request()
            except ValueError: return
            if current==req: self.render(data,offset)
        self.task(work,done)

    def render(self,data,offset):
        self.clear();self.offset=offset;self.total=data['total']
        for item in data['items']:
            card=ttk.LabelFrame(self.cards,text=item['answer']['primary']);card.pack(fill='x',padx=4,pady=4)
            with Image.open(io.BytesIO(item['thumbnail'])) as im:
                im.thumbnail((150,150)); photo=ImageTk.PhotoImage(im)
            label=ttk.Label(card,image=photo);label.image=photo;label.pack(side='left',anchor='n')
            fields=ttk.Frame(card);fields.pack(side='left',fill='x',expand=True)
            edits={}
            for key,value in item['answer'].items():
                row=ttk.Frame(fields);row.pack(fill='x')
                checked=tk.BooleanVar(value=False);text=tk.StringVar(value=value)
                ttk.Checkbutton(row,text=FIELDS.get(key,key)+('（已审核）' if key in item['fields'] else ''),variable=checked).pack(side='left')
                ttk.Entry(row,textvariable=text).pack(side='left',fill='x',expand=True)
                edits[key]=(checked,text)
            self.rows.append((item,edits))
        self.status.set(f'共 {self.total} 张，当前第 {offset//8+1} 页；仅保存勾选字段')

    def confirm(self):
        changes=[]
        for item,edits in self.rows:
            fields={k:v.get() for k,(c,v) in edits.items() if c.get()}
            if fields: changes.append(dict(digest=item['digest'],revision=item['revision'],fields=fields))
        if not changes: self.status.set('请勾选需审核的字段');return
        self.call('confirm',dict(self.request(),changes=changes),lambda r:self.page(self.offset))

    def build_training(self):
        p=self.training
        self.field(p,'name','训练任务名称')
        self.field(p,'mode','训练模式（joint=顺序联合 / vision=千问 / generation=SDXL）','joint',choices=['joint','vision','generation'])
        self.field(p,'vision_base','视觉原始权重目录',path='dir')
        self.field(p,'epochs','训练轮次','1')
        self.history=self.field(p,'previous','历史任务（可空）',choices=[''])
        self.audit=tk.BooleanVar()
        ttk.Checkbutton(p,text='启用独立自动语义审核',variable=self.audit).pack(anchor='w')
        for role,title in [('teacher','教师'),('reviewer','审核')]:
            for key,caption in [('binary','引擎'),('model','权重'),('mmproj','投影')]:
                self.field(p,role+'_'+key,title+caption,path='file')
        bar=ttk.Frame(p);bar.pack(fill='x')
        self.button(bar,'硬件检测',lambda:self.call('hardware'))
        self.button(bar,'存储位置',lambda:self.call('storage',done=lambda value:messagebox.showinfo('存储位置',json.dumps(value,ensure_ascii=False,indent=2))))
        self.button(bar,'开始训练',self.start_training)
        self.button(bar,'恢复历史任务',lambda:self.call('resume',dict(name=self.vars['previous'].get())))
        self.button(bar,'取消训练',lambda:self.call('cancel_training',done=self.apply_training))
        self.button(bar,'刷新训练日志',self.poll_training)
        self.train_log=tk.Text(p,height=12,wrap='word');self.train_log.pack(fill='both',expand=True)

    def start_training(self):
        keys=['name','mode','vision_base','epochs','previous']+[r+'_'+k for r in ('teacher','reviewer') for k in ('binary','model','mmproj')]
        req=self.values(keys)
        try: req['epochs']=int(req['epochs'])
        except ValueError: self.status.set('训练轮次必须为整数');return
        req['auto_audit']=self.audit.get()
        self.call('train',req,self.apply_training)

    def apply_training(self,data):
        self.history.configure(values=['']+data['jobs'])
        self.evaluation_job.configure(values=data['jobs'])
        if self.vars['evaluation_job'].get() not in data['jobs']:
            self.vars['evaluation_job'].set(data.get('name') or (data['jobs'][-1] if data['jobs'] else ''))
        state={'partial':'部分模型训练成功，其他可恢复','cancelled':'已取消','idle':'未启动','running':'训练中','failed':'训练失败','unknown':'历史状态待核对','published_unchecked':'已发布，待完整校验','candidate_unverified':'候选权重已发布，未验收','invalid':'权重无效'}.get(data.get('status'),data.get('status',''))
        stage_names={'vision':'千问','generation':'SDXL'}
        stage_states={'pending':'待执行','running':'训练中','failed':'训练失败','interrupted':'已中断','candidate_unverified':'候选已发布（未验收）'}
        stages='；'.join(stage_names.get(k,k)+': '+stage_states.get(v.get('status'), '未知') for k,v in data.get('stages',{}).items())
        self.set_text(self.train_log,state+('\n'+stages if stages else '')+'\n'+data.get('log',''))

    def poll_training(self):
        self.call('job',done=self.apply_training)

    def build_evaluation(self):
        p=self.evaluation
        self.evaluation_job=self.field(p,'evaluation_job','待评估训练任务',choices=[])
        self.field(p,'kind','模型类型','vision',choices=['vision','generation'])
        for key,title,path in [('external_root','独立测试照片','dir'),('cases','测试案例JSON','file'),('reviewer_binary','审核引擎','file'),('reviewer_model','审核模型','file'),('reviewer_projection','审核投影','file'),('reviewer_source','审核模型来源',None),('evaluated_source','被评估模型来源',None),('report','综合评估报告','file'),('version','版本名称',None),('reviewer','人工审核者',None),('notes','审核意见',None)]:
            self.field(p,'eval_'+key,title,path=path) if key in ('reviewer_binary','reviewer_model') else self.field(p,key,title,path=path)
        bar=ttk.Frame(p);bar.pack(fill='x')
        self.button(bar,'运行评估',self.start_evaluation)
        self.button(bar,'重试失败评估',lambda:self.call('retry_evaluation',dict(id=self.eval_id),self.apply_evaluation) if self.eval_id else None)
        self.button(bar,'取消评估',lambda:self.call('cancel_evaluation',done=self.apply_evaluation))
        self.button(bar,'刷新评估日志',self.poll_evaluation)
        bar=ttk.Frame(p);bar.pack(fill='x')
        for action,title in [('report','读取报告'),('versions','版本列表'),('approve','人工批准'),('activate','激活'),('rollback','回滚')]:
            self.button(bar,title,lambda a=action:self.version_action(a))
        self.eval_log=tk.Text(p,height=10,wrap='word');self.eval_log.pack(fill='both',expand=True)

    def version_request(self):
        return dict(self.values(['kind','report','version','reviewer','notes']),name=self.vars['evaluation_job'].get())

    def start_evaluation(self):
        req=dict(self.version_request(),**self.values(['external_root','cases','reviewer_projection','reviewer_source','evaluated_source']))
        req.update(reviewer_binary=self.vars['eval_reviewer_binary'].get(),reviewer_model=self.vars['eval_reviewer_model'].get())
        self.call('evaluate',req,self.apply_evaluation)

    def apply_evaluation(self,data):
        self.eval_id=data.get('id')
        report=data.get('result',{}).get('report')
        if report and report!=self.last_eval_report:
            self.vars['report'].set(report);self.last_eval_report=report
        log=data.get('status','')+'\n'+data.get('log','')+'\n'+(data.get('error') or '')
        if log!=self.last_eval_log:
            self.set_text(self.eval_log,log);self.last_eval_log=log

    def poll_evaluation(self):
        self.call('evaluation_status',done=self.apply_evaluation)

    def version_action(self,action):
        if action in ('approve','activate','rollback') and not messagebox.askyesno('模型版本','确认执行此操作？激活或回滚需重启。'):return
        self.call(action,self.version_request(),lambda data:self.set_text(self.eval_log,json.dumps(data,ensure_ascii=False,indent=2)))

    @staticmethod
    def set_text(widget,value):
        if widget.get('1.0','end-1c') != value:
            widget.delete('1.0','end');widget.insert('1.0',value)
