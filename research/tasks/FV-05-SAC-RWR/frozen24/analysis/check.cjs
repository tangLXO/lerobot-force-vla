const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),assert=require('node:assert'),fs=require('fs');
(async()=>{
const browser=await chromium.launch({executablePath:process.env.ProgramFiles+'\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--disable-background-networking']});
try{
const file=pathToFileURL(path.join(__dirname,process.argv[2]||'Force-VLA_24抓纠偏真机复测.html')).href;
for(const ww of [1280,390]){
 const p=await browser.newPage({viewport:{width:ww,height:ww>500?1080:860},deviceScaleFactor:1});
 const errors=[];
 p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if (!r.url().startsWith('file:'))errors.push(r.url())});
 await p.goto(file);await p.evaluate(()=>document.fonts.ready);
 const $=s=>p.locator(s);
 const total=await $('#records tbody tr').count();
 console.log('layout',ww,await p.evaluate(()=>[document.body.scrollWidth,document.body.scrollHeight]),total,errors);
 assert([6,12,18,24].includes(total));
 assert.equal(await p.evaluate(()=>document.body.scrollWidth),ww);
 assert.equal(await $('#comparison tbody tr').count(),6);
 assert.equal(await $('#stages tbody tr').count(),6);
 assert.equal(await $('#models tbody tr').count(),6);
 assert.equal(await $('#plateau tbody tr').count(),12);
 const snap=async(name,sel)=>{await $(sel).evaluate(x=>x.scrollIntoView({block:'start'}));await p.screenshot({path:path.join(__dirname,name+'-'+ww+'.png')})};
 const allwidths=await p.evaluate(()=>Array.from(document.querySelectorAll('.scroll')).map(t=>[t.firstElementChild.id,t.scrollWidth-t.clientWidth]));
 console.log('widths',allwidths);
 await p.screenshot({path:path.join(__dirname,'first-'+ww+'.png')});
 await snap('pair','.pairg');
 await snap('trace','#actual');
 await snap('quality','#quality');
 await snap('records','#list');
 await snap('checks','#limits');
 for(const option of ['late_mae_N','late_band03','late_bias_N','late_sd_N','first3_ms','peak_over_first_s_N']){
    await $('#metric').selectOption(option);
    for(const k of ['2','3','all']) {
       if(total<12&&k==='3')continue;
       await $('#filter [data-group="'+k+'"]').click();
       assert.equal(await $('#comparison tbody tr').count(),6)
    }
 }
 await $('#ac').click({position:{x:100,y:40}});
 assert.equal(await $('#choice').inputValue(),"a");
 assert.equal(await $('#plateau tbody tr').count(),9);
 for(const choice of ['main','r','a','all']){
   await $('#choice').selectOption(choice);
   for(let j=0;j<total/6;j++)await $('#setBlock').selectOption(String(j));
 }
 for(const k of ["0","1","2","3","4","5","6"]){
    await $('#short').selectOption(k);
    await $('#modeSel').selectOption('s');
    await $('#modeSel').selectOption('q');
    await $('#modeSel').selectOption('a');
    await $('#forceType').selectOption('force');
    await $('#forceType').selectOption('raw');
 }
 await $('#short').selectOption('4');
 await $('#force').hover({position:{x:170,y:120}});
 assert((await $('#tip').innerText()).includes('RWR'));
 await snap('detail','#actual');
 await $('#records tbody a').last().click();
 assert.equal(await $('#choice').inputValue(),"custom");
 assert.equal(await $('#plateau tbody tr').count(),3);
 assert((await $('#plateau').innerText()).includes('F0'+total));
 assert.equal(await $('#short').inputValue(),"0");
 await $('#key input[data-series="T"]').check();
 assert.equal(await $('#plateau tbody tr').count(),6);
 const bad=await p.evaluate(()=>document.body.innerText.match(/NaN|undefined|Infinity/g));
 assert(!bad, String(bad));
 for (const dims of await p.evaluate(()=>Array.from(document.querySelectorAll('canvas')).map(x=>[x.id,x.clientWidth,x.clientHeight])))assert(dims[1]>180&&dims[2]>130,dims[0]);
 assert(!errors.length,errors.join(' '));
 console.log("passed",ww);await p.close()
 }
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
