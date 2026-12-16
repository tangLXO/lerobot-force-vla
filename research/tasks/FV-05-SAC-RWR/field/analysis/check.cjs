const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),assert=require('node:assert'),fs=require('fs');
(async()=>{
const browser=await chromium.launch({executablePath:process.env.ProgramFiles+'\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--disable-background-networking']});
try{
const file=pathToFileURL(path.join(__dirname,'Force-VLA_32抓真机结果.html')).href;
for(const ww of [1280,390]){
 const p=await browser.newPage({viewport:{width:ww,height:ww>500?1080:860},deviceScaleFactor:1});
 const errors=[];
 p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if (!r.url().startsWith('file:'))errors.push(r.url())});
 await p.goto(file);await p.evaluate(()=>document.fonts.ready);
 const $=s=>p.locator(s);
 console.log('layout',ww,await p.evaluate(()=>[document.body.scrollWidth,document.body.scrollHeight,document.documentElement.clientWidth]));
 console.log('errors',errors.slice(0,3));
 assert.equal(await p.evaluate(()=>document.body.scrollWidth),ww);
 assert.equal(await $('#comparison tbody tr').count(),8);
 assert.equal(await $('#diag tbody tr').count(),8);
 assert.equal(await $('#records tbody tr').count(),32);
 assert.equal(await $('#weights tbody tr').count(),4);
 assert.equal(await $('#responses tbody tr').count(),8);
 assert.equal(await $('#plateau tbody tr').count(),12);
 await p.screenshot({path:path.join(__dirname,'summary-'+ww+'.png')});
 await $('#trend1').hover({position:{x:105,y:70}});assert((await $('#trendDetail').innerText()).includes("0.16315"));
 await p.screenshot({path:path.join(__dirname,'trend-'+ww+'.png')});
 console.log('table widths',await p.evaluate(()=>Array.from(document.querySelectorAll('.scroll')).map(t=>[t.firstElementChild.id,t.scrollWidth-t.clientWidth])));
 for(let id of ['#actual','#net']){
   await $(id).evaluate(x=>x.scrollIntoView({block:'start'}));
   await p.screenshot({path:path.join(__dirname,id.slice(1)+'-'+ww+'.png')})
 }
 await $('#filter [data-group="3"]').click();
 assert((await $('#comparison').innerText()).includes('0.1861')|| (await $('#comparison').innerText()).includes('0.1862'));
 await $('#filter [data-group="2"]').click();
 assert((await $('#comparison').innerText()).includes('0.2233')|| (await $('#comparison').innerText()).includes('0.2232'));
 await $('#choice').selectOption("4");
 assert.equal(await $('#plateau tbody tr').count(),2);
 assert(await $('#short option[value="3"]').isDisabled());
 await $('#choice').selectOption("2");
 await $('#short').selectOption("4");
 await $('#force').hover({position:{x:160,y:125}});
 assert((await $('#tip').innerText()).includes('A10'));
 await $('#actual').evaluate(x=>x.scrollIntoView({block:'start'}));
 await p.screenshot({path:path.join(__dirname,'zoom-'+ww+'.png')});
 await $('#records a[data-trace="32"]').click();
 assert.equal(await $('#choice').inputValue(),"35");
 assert.equal(await $('#plateau tbody tr').count(),3);
 assert((await $('#plateau').innerText()).includes('F032'));
 assert.equal(await $('#short').inputValue(),"0");
 if(ww===1280) {
   await p.evaluate(()=>{
     for(let i=0;i<36;i++){
       const a=document.getElementById('choice');a.value=String(i);a.onchange();
       const b=document.getElementById('short');
       for(const o of b.options)if(!o.disabled){b.value=o.value;b.onchange()}
     }
   });
 }
 const nums=await p.evaluate(()=>Array.from(document.querySelectorAll('canvas')).map(x=>[x.id,x.clientWidth,x.clientHeight]));
 console.log(nums);
 for(const [name,w,h] of nums)assert(w>180&&h>130,name);
 const bad=await p.evaluate(()=>document.body.innerText.match(/NaN|undefined|Infinity/g));
 assert(!bad, String(bad));
 console.log('checked',ww,errors);
 assert(!errors.length, errors.join(' '));
 await p.close();
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
