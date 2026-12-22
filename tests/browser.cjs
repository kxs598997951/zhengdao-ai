const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const url=process.env.ZD_URL||'http://127.0.0.1:8765/';
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,args:['--no-sandbox']});
 try{
  const p=await browser.newPage({acceptDownloads:true,viewport:{width:1250,height:900}});
  const net=[],errs=[];
  p.on('request',r=>{if(!r.url().startsWith(url)&&!r.url().startsWith('blob:'))net.push(r.url())});
  p.on('pageerror',e=>errs.push(e.message));
  await p.goto(url);
  await p.locator('#source').setInputFiles(process.env.ZD_BROWSER_INPUT);
  await p.locator('#preview').waitFor({state:'visible'});
  await p.waitForFunction(()=>document.querySelector('#size').textContent.includes('400 × 260'));
  const c=await p.locator('#overlay').boundingBox();
  const move=(x,y)=>p.mouse.move(c.x+c.width*x,c.y+c.height*y);
  await p.locator('#box').click();await move(.41,.35);await p.mouse.down();await move(.63,.68);await p.mouse.up();
  await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('已生成主体遮罩'));
  await p.locator('#prompt').fill('去掉红色物体，保留原背景');
  await p.locator('#interpret').click();
  await p.waitForFunction(()=>document.querySelector('#description').textContent.includes('未获得视觉模型'));
  await p.locator('#mode').selectOption('lama');
  await p.locator('#go').click();
  await p.locator('#download').waitFor({state:'visible',timeout:90000});
  const get=async name=>{const event=p.waitForEvent('download');await p.locator('#download').click();await (await event).saveAs(name);};
  await get(process.env.ZD_BROWSER_RESULT);
  await p.locator('#toggle').click(); await p.locator('#stage').waitFor({state:'visible'});
  await p.locator('#mode').selectOption('extend-edge');await p.locator('#r').fill('80');
  await p.locator('#go').click();
  await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('480 × 260'));
  await get(process.env.ZD_BROWSER_EXTENDED);
  assert.deepEqual(net,[]);assert.deepEqual(errs,[]);
  console.log('PASS browser: file input, GrabCut box gesture, manual operation, real LaMa, PNG download, comparison, expansion, no external requests');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
