(() => {
  const el = id => document.getElementById(id);
  let state = {}, offset = 0, rows = [], busy = false;
  const status = s => el('learnStatus').textContent = s;
  async function api(action, fields={}) {
    const res = await fetch('/api/learning', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,...fields})});
    const data = await res.json();
    if (!res.ok) throw Error(data.error || '操作失败');
    return data;
  }
  function options(id, values) {
    const select=el(id), previous=select.value;
    select.replaceChildren(...values.map(([v,t])=>new Option(t,v)));
    if (values.some(([v])=>String(v)===previous)) select.value=previous;
  }
  function models() {
    options('learnModel',(state.models||[]).filter(m=>m.batch===Number(el('learnBatch').value)).map(m=>[m.model_id,m.model_id+' · '+m.count+' 张']));
  }
  async function refresh() {
    state=await api('status');
    options('learnBatch',state.batches.map(b=>[b.id,'批次 '+b.id+' · '+b.root]));
    models(); status('去重后素材 '+state.photos+' 张；'+(state.annotation_available?'本地标注可用':'本地标注模型未配置'));
  }
  const request=()=>({batch:Number(el('learnBatch').value),model_id:el('learnModel').value});
  const fieldNames={primary:'主要题材',tags:'其他标签',visible_content:'可见内容',spatial_relations:'空间关系',materials:'材质纹理',lighting:'光影',occlusion:'遮挡',uncertainty:'不确定内容'};
  function clear(){ rows=[];el('learnItems').replaceChildren(); }
  async function list() {
    const data=await api('list',{...request(),offset,limit:24});
    clear();
    for (const item of data.items) {
      const card=document.createElement('section'), img=document.createElement('img');
      img.src='/api/learning/thumbnail/'+item.digest; img.width=160;img.alt='素材缩略图';card.append(img);
      const fields=[];
      for (const [key,value] of Object.entries(item.answer)) {
        const label=document.createElement('label'), check=document.createElement('input'), input=document.createElement('textarea');
        check.type='checkbox';input.value=value;
        label.append(check,document.createTextNode((fieldNames[key]||key)+(item.fields.includes(key)?'（已审核）':'')),input);
        card.append(label);fields.push({key,check,input});
      }
      rows.push({item,fields});el('learnItems').append(card);
    }
    status('当前 '+data.total+' 张；第 '+(Math.floor(offset/24)+1)+' 页。只保存勾选字段。');
  }
  function bind(id,fn){el(id).addEventListener('click',async()=>{if(busy)return;busy=true;try{await fn()}catch(e){status(e.message)}finally{busy=false}})}
  bind('learnRefresh',async()=>{clear();await refresh()});
  bind('learnImport',async()=>{const r=await api('import',{folder:el('learnFolder').value});clear();await refresh();status('新增 '+r.added+'，重复 '+r.duplicate+'，拒绝 '+r.rejected)});
  bind('learnAnnotate',async()=>{status('正在自动标注，请等待实际结果…');const r=await api('annotate',request());clear();await refresh();status('新增标注 '+r.annotated+'，已有 '+r.existing+'，失败 '+r.errors.length)});
  bind('learnList',async()=>{offset=0;await list()});
  bind('learnPrev',async()=>{offset=Math.max(0,offset-24);await list()});
  bind('learnNext',async()=>{if(rows.length===24){offset+=24;await list()}});
  bind('learnConfirm',async()=>{const changes=rows.map(({item,fields})=>({digest:item.digest,revision:item.revision,fields:Object.fromEntries(fields.filter(f=>f.check.checked).map(f=>[f.key,f.input.value]))})).filter(x=>Object.keys(x.fields).length);if(!changes.length)throw Error('请勾选需要确认的字段');await api('confirm',{...request(),changes});await list()});
  el('learnBatch').addEventListener('change',()=>{clear();models()});
  el('learnModel').addEventListener('change',clear);
  async function pollJob(){
    const res=await fetch('/api/learning/job');
    if(!res.ok)throw Error('任务状态读取失败');
    const j=await res.json();
    el('jobState').textContent=({idle:'未启动',running:'训练进程运行中',failed:'训练失败',unknown:'历史状态待核对',invalid:'候选权重或记录无效',candidate_unverified:'候选权重已发布，未验收'})[j.status]||j.status;
    el('jobLog').textContent=j.log||'';
    options('jobParent',[['','首次训练'],...j.jobs.map(n=>[n,n])]);
    el('jobStart').disabled=j.status==='running';
  }
  bind('jobHardware',async()=>{const r=await api('hardware');status(r.name+' · RAM '+r.free_ram+'/'+r.total_ram+' GiB'+(r.free_vram==null?'':' · VRAM '+r.free_vram+'/'+r.total_vram+' GiB'))});
  bind('jobStart',async()=>{await api('train',{name:el('jobName').value,vision_base:el('jobBase').value,epochs:Number(el('jobEpochs').value),previous:el('jobParent').value,auto_audit:el('auditEnabled').checked,...Object.fromEntries(['teacher','reviewer'].flatMap(r=>['binary','model','mmproj'].map(k=>[r+'_'+k,el('audit_'+r+'_'+k).value])))});await pollJob()});
  bind('jobResume',async()=>{await api('resume',{name:el('jobParent').value});await pollJob()});
  const versionRequest=()=>({name:el('jobParent').value,kind:el('versionKind').value,report:el('versionReport').value,version:el('versionName').value,reviewer:el('versionReviewer').value,notes:el('versionNotes').value});
  function showVersion(data){
    const body=el('versionSummary').querySelector('tbody');
    body.replaceChildren();
    for(const [label,value] of (data.summary||[])){
      const row=body.insertRow();row.insertCell().textContent=label;row.insertCell().textContent=String(value);
    }
    el('versionDetails').textContent=JSON.stringify(data.report||data,null,2);
  }
  let evalId=null;
  async function pollEvaluation(){
    const res=await fetch('/api/learning/evaluation');
    if(!res.ok)throw Error('评估状态读取失败');
    const data=await res.json();evalId=data.id;
    el('evalState').textContent=({idle:'未启动',queued:'等待启动',running:'评估运行中',completed:'评估结束，仍需人工审批',failed:'评估失败',interrupted:'评估中断'})[data.status]||data.status;
    el('evalLog').textContent=(data.log||'')+(data.error?'\n'+data.error:'');
    el('evalRetry').disabled=!['failed','interrupted'].includes(data.status);
    el('evalStart').disabled=['queued','running'].includes(data.status);
    if(data.result?.report)el('versionReport').value=data.result.report;
  }
  bind('evalStart',async()=>{await api('evaluate',{...versionRequest(),external_root:el('evalRoot').value,cases:el('evalCases').value,reviewer_binary:el('evalBinary').value,reviewer_model:el('evalModel').value,reviewer_projection:el('evalProjection').value,reviewer_source:el('evalSource').value,evaluated_source:el('evalTargetSource').value});await pollEvaluation()});
  bind('evalRetry',async()=>{await api('retry_evaluation',{id:evalId});await pollEvaluation()});
  setInterval(()=>pollEvaluation().catch(e=>{el('evalState').textContent=e.message}),3000);
  pollEvaluation().catch(e=>{el('evalState').textContent=e.message});
  bind('versionRead',async()=>showVersion(await api('report',versionRequest())));
  bind('versionRefresh',async()=>showVersion(await api('versions')));
  for(const [id,action] of [['versionApprove','approve'],['versionActivate','activate'],['versionRollback','rollback']]){
    bind(id,async()=>{if(!window.confirm('确认执行模型'+({approve:'人工批准',activate:'激活',rollback:'回滚'})[action]+'？'))return;const result=await api(action,versionRequest());showVersion(await api('versions'));status(result.restart_required?'已保存，重启工作台生效':'已批准，尚未激活')});
  }
  setInterval(()=>pollJob().catch(e=>{el('jobState').textContent=e.message}),3000);
  pollJob().catch(e=>{el('jobState').textContent=e.message});
  refresh().catch(e=>status(e.message));
})();
