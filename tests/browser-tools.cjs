const assert=require('node:assert/strict');
const fs=require('node:fs');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const out=process.env.ZD_FULL_TEST_DIR;
const url=process.env.ZD_TEST_URL||'http://127.0.0.1:18967/';
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,args:['--no-sandbox']});
 try{
  const p=await browser.newPage({acceptDownloads:true,viewport:{width:1260,height:960}});
  p.on('request',r=>{
   if(r.url()===url+'api/edit'&&r.method()==='POST'){
    const q=r.postDataJSON();
    fs.writeFileSync(out+'/tool-'+q.mode+'-mask.png',Buffer.from(q.mask,'base64'));
    fs.writeFileSync(out+'/tool-'+q.mode+'.json',JSON.stringify({offset:q.offset,match:q.match}));
   }
  });
  await p.goto(url);
  await p.locator('#source').setInputFiles(out+'/source.png');
  await p.locator('#preview').waitFor({state:'visible'});
  const c=await p.locator('#overlay').boundingBox();
  const x=(a,b)=>({x:c.x+c.width*a,y:c.y+c.height*b});
  const click=async(a,b)=>{const q=x(a,b);await p.mouse.click(q.x,q.y);};
  await p.locator('#sample').click();await click(.20,.68);
  await p.locator('#place').click();await click(.52,.60);
  await p.locator('#radius').evaluate(el=>{el.value="40";el.dispatchEvent(new Event('input'));});
  await p.locator('#brush').click();await click(.52,.60);
  async function generate(mode){
   await p.locator('#mode').selectOption(mode);
   await p.locator('#go').click();
   await p.waitForFunction(()=>!document.querySelector('#go').disabled);
   assert.match(await p.locator('#status').textContent(),/已生成/);
   const d=p.waitForEvent('download');await p.locator('#download').click();
   await (await d).saveAs(out+'/tool-'+mode+'.png');
  }
  await generate('clone');
  await p.locator('#toggle').click();
  await generate('remove');
  console.log('PASS 浏览器克隆图章（取样点、落点、遮罩）及局部修复');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
