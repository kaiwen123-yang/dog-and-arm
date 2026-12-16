const {chromium}=require("playwright");
const {pathToFileURL}=require('url');
const path=require('path');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
  for(const w of [1360,390,320]){
   const p=await browser.newPage({viewport:{width:w,height:935}});
   const errors=[];p.on('pageerror',e=>errors.push(e.message));
   await p.context().setOffline(true);
   await p.goto(pathToFileURL(path.resolve(__dirname,'result.html')).href);
   await p.locator('#newcases').waitFor();
   const width=await p.evaluate(()=>document.documentElement.scrollWidth);
   const report=await p.locator('#newcases').innerText();
   for (const id of [93,403,411,510]){
    await p.locator('button[data-sample="'+id+'"]').first().click({force:true});
   }
   const n=await p.locator('select#loadcase option').count();
   if(n>1)await p.locator('select#loadcase').selectOption({index:1});
   console.log(w,width,n,errors,report.slice(0,w==1360?350:54));
   if(errors.length||width>w||n<1)process.exitCode=1;
   if(w===1360)await p.locator('#newcases').screenshot({path:path.join(__dirname,'dash_dev','transfer.png')});
   await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
