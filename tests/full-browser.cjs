const { chromium }=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const out=process.env.ZD_FULL_TEST_DIR;
const url=process.env.ZD_FULL_URL||'http://127.0.0.1:18966/';
(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,args:['--no-sandbox']});
 try {
  const p=await b.newPage({acceptDownloads:true,viewport:{width:1260,height:960}});
  const external=[],errors=[];
  p.on('request',r=>{
   if(!r.url().startsWith(url)&&!r.url().startsWith('blob:'))external.push(r.url());
   if(r.url()===url+'api/edit'&&r.method()==='POST'){
    const payload=r.postDataJSON();
    if(payload.mode==='fill'&&payload.mask)fs.writeFileSync(out+'/submitted-mask.png',Buffer.from(payload.mask,'base64'));
   }
  });
  p.on('pageerror',e=>errors.push(String(e)));
  await p.goto(url);
  await p.locator('#source').setInputFiles(out+'/photo.png');
  await p.locator('#preview').waitFor({state:'visible',timeout:20000});
  await p.locator('#prompt').fill('描述照片中最醒目的建筑和背景。在右上天空选区生成式填充一小片浅白薄云，保留原照片的光线和建筑。');
  await p.locator('#vision').click();
  const t0=Date.now();
  await p.waitForFunction(()=>/建筑|塔|楼|阁|屋檐|古/.test(document.querySelector('#description').textContent),{},{timeout:180000});
  assert.equal(await p.locator('#mode').inputValue(),'fill');
  const description=await p.locator('#description').textContent();
  fs.writeFileSync(out+'/vision.txt',description);
  console.log('PASS 视觉理解、中文及填充路由，耗时 '+((Date.now()-t0)/1000).toFixed(1)+' 秒；'+description);
  const c=await p.locator('#overlay').boundingBox();
  await p.locator('#radius').evaluate(el=>{el.value='98';el.dispatchEvent(new Event('input',{bubbles:true}));});
  await p.mouse.move(c.x+c.width*.70,c.y+c.height*.20);
  await p.mouse.down();
  await p.mouse.move(c.x+c.width*.79,c.y+c.height*.20,{steps:5});
  await p.mouse.up();
  async function generate(name){
   const start=Date.now();
   await p.locator('#go').click();
   await p.waitForFunction(()=>!document.querySelector('#go').disabled,{},{timeout:340000});
   const status=await p.locator('#status').textContent();
   assert.match(status,/已生成/);
   const expected=p.waitForEvent('download');
   await p.locator('#download').click();
   await (await expected).saveAs(out+'/'+name+'.png');
   console.log('PASS '+name+'，耗时 '+((Date.now()-start)/1000).toFixed(1)+' 秒；'+status);
  }
  await generate('generated-fill');
  await p.locator('#toggle').click();
  await p.locator('#mode').selectOption('outpaint');
  await p.locator('#r').fill('128');
  await p.locator('#prompt').fill('natural landscape photograph, continuing the existing trees near the right edge, distant lake and pale blue sky, matching light and colors');
  await generate('generated-outpaint');
  assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
  console.log('PASS 同一个浏览器页面完成看图、中文、真实填充、真实扩图；无外部网络请求');
 } finally {await b.close();}
})().catch(e=>{console.error(e);process.exit(1)});
