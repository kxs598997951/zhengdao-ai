const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const url=process.env.ZD_URL, dir=process.env.ZD_DIR;
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,args:['--no-sandbox']});
 try{
  const page=await browser.newPage({acceptDownloads:true,viewport:{width:1250,height:1000}});
  const errors=[];
  page.on('request',r=>{if(!r.url().startsWith(url)&&!r.url().startsWith('blob:'))errors.push(r.url());});
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url);
  await page.locator('#source').setInputFiles(dir+'/input.png');
  await page.locator('#preview').waitFor({state:'visible'});
  await page.locator('#overlay').click({position:{x:195,y:125}});
  await page.locator('summary').click();
  await page.locator('#references').setInputFiles(dir+'/input.png');
  await page.waitForFunction(()=>document.querySelector('#refCount').textContent.includes('1 张'));
  await page.locator('#personal').check();
  await page.locator('#prompt').fill('去掉纸屑与阴影，保持人物不变');
  await page.locator('#agent').click();
  await page.locator('#accept').waitFor({state:'visible', timeout:10000});
  assert.match(await page.locator('#review').textContent(),/已选 第 2 次 95 分/);
  assert.ok(!fs.existsSync(dir+'/accepted'));
  const download=page.waitForEvent('download');
  await page.locator('#download').click();
  await (await download).saveAs(dir+'/result.png');
  await page.locator('#accept').click();
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('accepted'));
  assert.deepEqual(errors,[]);
 } finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
