'use strict';
const $=id=>document.getElementById(id);
const overlay=$('overlay'), pen=overlay.getContext('2d');
const mask=document.createElement('canvas'), ink=mask.getContext('2d');
let source=null, width=0,height=0, tool='brush', start=null,last=null, pick=null, place=null, undo=[],resultURL='',previewURL='',busy=false, engines={}, prepared=null;
let ticket=null;
const modes={remove:'快速修补',lama:'LaMa 智能物体消除',clone:'仿制图章',fill:'生成式填充',outpaint:'生成式扩图','extend-edge':'边缘延展'};
const toolIds=['brush','erase','box','sample','place'];
const state=s=>{$('status').textContent=s;};
const blob64=file=>new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=()=>reject(new Error('文件无法读取。'));r.readAsDataURL(file);});
const maskBlob=()=>new Promise(resolve=>{const c=document.createElement('canvas');c.width=mask.width;c.height=mask.height;const cx=c.getContext('2d');cx.fillStyle='black';cx.fillRect(0,0,c.width,c.height);cx.drawImage(mask,0,0);c.toBlob(resolve,'image/png');});
async function request(path, data){
 const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 if(!r.ok){let e;try{e=(await r.json()).error;}catch{}throw Error(e||'本地服务返回 '+r.status);}
 return r;
}
function controls(){
 const live=!!source&&!busy&&!$('stage').hidden;
 for(const id of [...toolIds,'back','clear','radius'])$(id).disabled=!live;
 $('source').disabled=busy;
 $('agent').disabled=busy||!source||!engines.quality?.ready;
 $('references').disabled=busy;
 $('accept').disabled=busy||!ticket||$('result').hidden;
 for(const id of ['mode','personal','prompt','fmt','feather','match','l','t','r','b'])$(id).disabled=busy;
 $('go').disabled=busy||!source;
 $('interpret').disabled=busy;
 $('vision').disabled=busy||!source||!engines.vision;
 $('toggle').disabled=busy;
}
async function work(label,fn){
 if(busy)return;busy=true;controls();state(label);
 try{await fn();}catch(e){state(e.message);}finally{busy=false;controls();}
}
function snapshot(){
 if(!overlay.width||!overlay.height)return;
 undo.push(ink.getImageData(0,0,mask.width,mask.height));
 if(undo.length>6)undo.shift();
}
function marker(p,color){
 if(!p)return;pen.strokeStyle=color;pen.lineWidth=2;pen.beginPath();pen.moveTo(p.x-8,p.y);pen.lineTo(p.x+8,p.y);pen.moveTo(p.x,p.y-8);pen.lineTo(p.x,p.y+8);pen.stroke();
}
function draw(rect=null){
 pen.clearRect(0,0,overlay.width,overlay.height);
 pen.drawImage(mask,0,0);pen.globalCompositeOperation='source-in';pen.fillStyle='rgba(255,81,76,.48)';pen.fillRect(0,0,overlay.width,overlay.height);pen.globalCompositeOperation='source-over';
 marker(pick,'#ffe09a');marker(place,'#a6e6ff');
 if(rect){pen.strokeStyle='#b1e5a2';pen.lineWidth=2;pen.setLineDash([5,4]);pen.strokeRect(rect[0].x,rect[0].y,rect[1].x-rect[0].x,rect[1].y-rect[0].y);pen.setLineDash([]);}
}
function modeState(){const mode=$('mode').value;$('padding').hidden=!['outpaint','extend-edge'].includes(mode);}
function setTool(id){tool=id;for(const option of toolIds)$(option).classList.toggle('active',option===id);}
function show(isResult){$('result').hidden=!isResult;$('stage').hidden=isResult||!source;$('view').textContent=isResult?'编辑结果':'原图';controls();}
function resetReview(){
 ticket=null;$('review').textContent='';$('accept').hidden=true;$('consent').hidden=true;
}
function forgetResult(){
 resetReview();
 if(resultURL)URL.revokeObjectURL(resultURL);resultURL='';$('result').removeAttribute('src');$('download').hidden=true;$('toggle').hidden=true;
}
async function sliceImage(blob,img){
 const url=URL.createObjectURL(blob);
 img.src=url;
 try{await img.decode();return url;}catch(e){URL.revokeObjectURL(url);throw Error('图片预览加载失败。');}
}
function hasMask(){
 const b=ink.getImageData(0,0,mask.width,mask.height).data;
 for(let i=3;i<b.length;i+=4)if(b[i]>=128)return true;
 return false;
}
$('source').onchange=()=>work('正在读取原图…',async()=>{
 const f=$('source').files[0]; if(!f){state('未选择文件。');return;}
 if(f.size>62_000_000){throw Error('原文件超出 62 MB 上限。');}
 const next=await blob64(f);
 const r=await request('/api/preview',{image:next});
 const newURL=await sliceImage(await r.blob(),$('preview'));
 if(previewURL)URL.revokeObjectURL(previewURL);previewURL=newURL;
 source=next;prepared=null;$('description').textContent='';width=Number(r.headers.get('X-Image-Width'));height=Number(r.headers.get('X-Image-Height'));
 forgetResult(); undo=[];pick=null;place=null;
 overlay.width=mask.width=$('preview').naturalWidth;overlay.height=mask.height=$('preview').naturalHeight;
 $('placeholder').hidden=true;$('size').textContent=width+' × '+height+' px';
 show(false);draw();state('已载入原图。用画笔涂目标，或用「框选主体」生成遮罩。');
});
const pos=e=>{const q=overlay.getBoundingClientRect();return {x:Math.max(0,Math.min(mask.width-.01,(e.clientX-q.left)*mask.width/q.width)),y:Math.max(0,Math.min(mask.height-.01,(e.clientY-q.top)*mask.height/q.height))};};
const raw=p=>[Math.floor(p.x*width/mask.width),Math.floor(p.y*height/mask.height)];
function stroke(a,b){
 ink.globalCompositeOperation=tool==='erase'?'destination-out':'source-over';ink.lineWidth=+$('radius').value;ink.strokeStyle='white';ink.fillStyle='white';ink.lineCap='round';ink.lineJoin='round';
 if(a.x===b.x&&a.y===b.y){ink.beginPath();ink.arc(a.x,a.y,ink.lineWidth/2,0,2*Math.PI);ink.fill();}
 else {ink.beginPath();ink.moveTo(a.x,a.y);ink.lineTo(b.x,b.y);ink.stroke();}
 ink.globalCompositeOperation='source-over';draw();
}
overlay.onpointerdown=e=>{
 if(e.button!==0||busy||!source)return;
 const p=pos(e);
 if(tool==='sample'||tool==='place'){
  if(tool==='sample')pick=p;else place=p;
  draw();state(tool==='sample'?'已设取样点。':'已设落点。现在标出要覆盖的区域。');setTool('brush');return;
 }
 start=last=p;overlay.setPointerCapture(e.pointerId);
 if(tool!=='box'){snapshot();stroke(p,p);}
};
overlay.onpointermove=e=>{if(!start||busy)return;const p=pos(e);if(tool==='box')draw([start,p]);else stroke(last,p);last=p;};
overlay.onpointercancel=()=>{start=null;last=null;draw();};
overlay.onpointerup=e=>{
 if(!start)return;
 const first=start,p=pos(e);start=null;last=null;
 if(tool!=='box')return;
 draw();
 const a=raw(first),b=raw(p);
 const box=[Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.min(width,Math.max(a[0],b[0])+1),Math.min(height,Math.max(a[1],b[1])+1)];
 work('正在分割框内前景…',async()=>{
  const r=await request('/api/select',{image:source,box});const bm=await createImageBitmap(await r.blob());
  const c=document.createElement('canvas');c.width=mask.width;c.height=mask.height;const cx=c.getContext('2d');cx.imageSmoothingEnabled=false;cx.drawImage(bm,0,0,c.width,c.height);bm.close();
  const data=cx.getImageData(0,0,c.width,c.height);for(let i=0;i<data.data.length;i+=4){const a=data.data[i]>=128?255:0;data.data[i]=data.data[i+1]=data.data[i+2]=255;data.data[i+3]=a;}
  snapshot();ink.putImageData(data,0,0);draw();state('已生成主体遮罩。红色多了可擦，少了可补。');
 });
};
for(const id of toolIds)$(id).onclick=()=>setTool(id);
$('back').onclick=()=>{const old=undo.pop();if(old)ink.putImageData(old,0,0);draw();};
$('clear').onclick=()=>{snapshot();ink.clearRect(0,0,mask.width,mask.height);draw();};
$('radius').oninput=()=>{$('radiusValue').value=$('radius').value;};
$('mode').onchange=modeState;
$('toggle').onclick=()=>show($('result').hidden);
function parsePrompt(use_vision){
 return work('正在理解指令…',async()=>{
  const r=await request('/api/interpret',{prompt:$('prompt').value,use_vision,...(use_vision?{image:source}:{})});const p=await r.json();
  const mode=p.source==='vision'?p.model_mode:null;
  prepared=use_vision&&p.generation_prompt?{prompt:$('prompt').value,mode:p.model_mode,text:p.generation_prompt}:null;
  $('description').textContent=(mode?'建议：'+modes[mode]+'。':'未获得视觉模型的明确操作建议，请看图理解或手动选择。')+' 遮罩仍由你确认。'+(p.description?'\n'+p.description:'');
  if(mode){$('mode').value=mode;modeState();}
  state('不会自动执行或改变选区。');
 });
}
$('interpret').onclick=()=>parsePrompt(false);$('vision').onclick=()=>parsePrompt(true);
$('go').onclick=()=>work('正在处理照片…',async()=>{
 const mode=$('mode').value, expand=['outpaint','extend-edge'].includes(mode);
 if(!expand&&!hasMask())throw Error('请先涂选要编辑的区域。');
 if(mode==='lama'&&!engines.lama)throw Error('未启动 LaMa。可选快速修补，或按部署说明加载模型。');
 if((mode==='fill'||mode==='outpaint')&&!engines.generation)throw Error('完整生成模型尚未安装。用完整模式启动一次即可，不必切换界面。');
 if(mode==='clone'&&(!pick||!place))throw Error('需要取样点和落点。');
 const offset=pick&&place?raw(pick).map((v,i)=>v-raw(place)[i]):null;
 const fmt=$('fmt').value;
 const r=await request('/api/edit',{image:source,mode,offset,format:fmt,prompt:$('prompt').value,
  generation_prompt:prepared&&prepared.mode===mode&&prepared.prompt===$('prompt').value?prepared.text:'',
  feather:Number($('feather').value), match:$('match').checked, padding:['l','t','r','b'].map(id=>Number($(id).value)),
  ...(expand?{}:{mask:await blob64(await maskBlob()),preview_mask:true})});
 await displayResult(r,mode,fmt);
 resetReview();
});
async function displayResult(r,mode,fmt){
 const next=await sliceImage(await r.blob(),$('result'));
 if(resultURL)URL.revokeObjectURL(resultURL);resultURL=next;
 $('download').href=resultURL;$('download').download='正道的光_'+mode+'.'+fmt;$('download').hidden=false;$('toggle').hidden=false;
 show(true);state('已生成 '+$('result').naturalWidth+' × '+$('result').naturalHeight+' px。'+(fmt==='jpg'?'JPG 导出有损；像素保护请选 PNG。':'PNG 未编辑区域保持原图解码像素。'));
}
$('references').onchange=()=>work('正在建立本机参考库…',async()=>{
 const files=[...$('references').files];$('references').value='';
 for(const file of files){
  if(file.size>62_000_000)throw Error('参考照片超出 62 MB。');
  const r=await request('/api/reference',{image:await blob64(file)});
  $('refCount').textContent='本机已存 '+(await r.json()).count+' 张参考缩略图。';
 }
 state('已添加参考照片。勾选个人参考后，规划模型将查看色彩与质感最接近的一张。');
});
$('agent').onclick=()=>work('正在本机看图、生成并复核，最多生成两次。请保持页面打开。',async()=>{
 const expand=$('mode').value==='outpaint', fmt=$('fmt').value;
 if(!expand&&!hasMask())throw Error('先涂出目标及其投影。扩图请选择生成式扩图。');
 if(!$('prompt').value.trim())throw Error('请输入中文修图指令。');
 forgetResult();show(false);
 const r=await request('/api/quality',{image:source,prompt:$('prompt').value,personal:$('personal').checked,
  feather:Number($('feather').value),match:$('match').checked,
  ...(expand?{padding:['l','t','r','b'].map(id=>Number($(id).value))}:{mask:await blob64(await maskBlob()),preview_mask:true})});
 const data=await r.json(), rep=data.report;
 const image=await request('/api/render',{ticket:data.ticket,format:fmt});
 await displayResult(image,'SDXL',fmt);
 ticket=data.ticket;
 const summary=rep.passed?'模型复核通过，请目视确认。':'复核未通过，当前显示评分较高的候选。请检查选区和指令。';
 $('review').className=rep.passed?'passed':'failed';
 $('review').textContent=[summary,rep.plan.scene,'保留：'+rep.plan.protect,'阴影：'+rep.plan.shadow,
  ...rep.attempts.map((a,i)=>(i===rep.selected?'已选 ':'')+'第 '+(i+1)+' 次 '+a.judge.score+' 分 · '+a.judge.reason+' ('+a.offload.join(' → ')+')')].join('\n');
 state(summary+' '+$('status').textContent);
 $('accept').hidden=false;$('consent').hidden=false;
});
$('accept').onclick=()=>work('正在本机保存已认可样本…',async()=>{
 await request('/api/accept',{ticket,consent:true});
 ticket=null;$('accept').hidden=true;$('consent').hidden=true;
 state('已将原图、结果、遮罩和复核记录保存到本机 accepted 目录。');
});
function showQuality(q){
 const h=q?.hardware;
 const device=h?[h.name,'可用内存 '+h.free_ram+'/'+h.total_ram+' GiB',h.free_vram==null?'':'空闲显存 '+h.free_vram+'/'+h.total_vram+' GiB'].filter(Boolean).join(' · ')+'。':'';
 $('qualityStatus').textContent=device+(q?.ready?'Qwen3-VL 4B + SDXL'+(q.lora?' + LoRA':'')+' · '+q.policy:q?.message||'高质量模式不可用。');
}
fetch('/api/status').then(r=>r.json()).then(v=>{engines=v;showQuality(v.quality);$('engines').textContent='配置：LaMa '+(v.lama?'已配置':'未配置')+'；生成引擎 '+(v.generation==='comfy'?'ComfyUI':v.generation==='sd15'?'本地 SD 1.5': '未安装')+'；视觉理解 '+(v.vision?'已配置':'未配置')+'。';controls();}).catch(()=>state('无法读取本地状态。'));
modeState();controls();

