const $=id=>document.getElementById(id);
const show=name=>{for(const id of ['login','upload','wait','result'])$(id).hidden=id!==name;};
const fail=text=>{$('error').textContent=text||'';$('error').hidden=!text;};
let timer,file;
const saved={get id(){try{return localStorage.song}catch{return ''}},set id(v){try{v?localStorage.song=v:localStorage.removeItem('song')}catch{}}};

async function ask(path,options){
  const r=await fetch(path,options);
  const data=await r.json().catch(()=>({error:'The page could not be reached. Try again soon.'}));
  if(!r.ok)throw Object.assign(new Error(data.error||'Something went wrong.'),{code:r.status});
  return data;
}

async function start(){
  fail('');
  try{const site=await ask('/songs');if(site.public)open_to_all(site);}catch(e){show('login');if(e.code!==401)fail(e.message);return;}
  if(saved.id)follow(saved.id);else show('upload');
}

function open_to_all(site){
  $('public').hidden=false;
  $('kept').textContent=`Up to ${site.per_visitor} songs a day. Your song is deleted once its sheet is done, and the sheet after a day.`;
}

function pick(chosen){
  file=chosen;
  $('picked').textContent=file?file.name:'Choose a song or drop it here';
  $('go').disabled=!file;
  fail(file&&file.size>80*2**20?'Choose a file up to 80 MB.':'');
}

function progress(text,value){
  $('stage').textContent=text;
  if(value===undefined)$('bar').removeAttribute('value');else $('bar').value=value;
}

function send(path,body){       // fetch cannot report how much has been uploaded
  return new Promise((done,stop)=>{
    const x=new XMLHttpRequest();
    x.open('POST',path);
    x.upload.onprogress=e=>progress('Uploading',e.loaded/e.total*100);
    x.upload.onload=()=>progress('Checking the file');
    x.onerror=()=>stop(new Error('The upload was interrupted. Try again.'));
    x.onload=()=>{let d={};try{d=JSON.parse(x.responseText)}catch{}x.status===202?done(d):stop(new Error(d.error||'The upload did not work. Try again.'));};
    x.send(body);
  });
}

async function follow(id){
  clearTimeout(timer);
  try{
    const s=await ask('/songs/'+id);
    fail('');
    if(s.status==='ready')return finish(s);
    if(s.status==='failed'){saved.id='';show('upload');return fail(s.error);}
    $('song').textContent=s.title;
    show('wait');
    const songs=s.ahead===1?'1 song is':`${s.ahead} songs are`;
    progress(s.status==='working'?(s.stage||'Starting'):s.paused?'Waiting: the computer is busy right now':s.ahead?`${songs} ahead of yours`:'Starting soon');
  }catch(e){
    if(e.code===401)return show('login');
    if(e.code===404){saved.id='';show('upload');return fail('That song has been deleted. Add it again.');}
    fail(e.message);
  }
  timer=setTimeout(follow,4000,id);
}

async function finish(s){
  $('title').textContent=s.title;
  $('note').textContent=s.note||'';
  for(const kind of ['pdf','musicxml','mid']){$(kind).href=`/songs/${s.id}/${kind}`;$(kind).download=`${s.title}.${kind}`;}
  show('result');
  $('pages').replaceChildren();
  try{
    const pages=await ask(`/songs/${s.id}/pages`);
    $('pages').replaceChildren(...pages.map((svg,i)=>{
      const img=new Image();
      img.src=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml'}));
      img.alt=`Page ${i+1} of the sheet`;
      return img;
    }));
  }catch(e){fail(e.message);}
}

$('login').onsubmit=async e=>{
  e.preventDefault();
  try{await ask('/login',{method:'POST',body:$('password').value});$('password').value='';start();}catch(x){fail(x.message);}
};
$('file').onchange=e=>pick(e.target.files[0]);
for(const kind of ['dragover','dragleave','drop'])$('drop').addEventListener(kind,e=>{
  e.preventDefault();$('drop').classList.toggle('over',kind==='dragover');
  if(kind==='drop'&&e.dataTransfer.files[0])pick(e.dataTransfer.files[0]);
});
$('upload').onsubmit=async e=>{
  e.preventDefault();
  const words=new TextEncoder().encode($('lyrics').value.trim());
  const q=new URLSearchParams({name:file.name,language:document.querySelector('[name=language]:checked').value,lyrics:words.length});
  $('song').textContent=file.name;show('wait');fail('');
  try{const s=await send('/songs?'+q,new Blob([words,file]));saved.id=s.id;follow(s.id);}
  catch(x){show('upload');fail(x.message);}
};
$('again').onclick=()=>{saved.id='';pick();$('upload').reset();show('upload');};
start();
