const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const family=(image,cases)=>cases.map(c=>({image,variant:c.variant,query:c.query,behavior:c.behavior,boxes:c.boxes}));
const taskData=[
 {name:'Attribute',num:'01',desc:'Follow material or appearance conditions instead of stopping at category-level plausibility.',variants:'positive original · edited image · null',rule:'the target may stay or become empty',family:family('assets/examples/attribute.jpg',[
  {variant:'positive',query:'Locate the glass vase under the flowers.',behavior:'Preserve the matching target',boxes:[[39,218,58,128]]},
  {variant:'null',query:'Locate the changed attribute under the flowers.',behavior:'Return an empty output',boxes:[]}
 ])},
 {name:'Quantity',num:'02',desc:'Return the requested number of instances in the specified left-to-right order.',variants:'smaller · equal · larger',rule:'cardinality and order must change correctly',family:family('assets/examples/quantity.jpg',[
  {variant:'smaller',query:'Locate the 3 men from left to right.',behavior:'Return the requested subset',boxes:[[127,111,59,184],[165,126,53,193],[258,110,52,165]]},
  {variant:'equal',query:'Locate the 4 men from left to right.',behavior:'Return all visible matches',boxes:[[127,111,59,184],[165,126,53,193],[258,110,52,165],[353,72,49,170]]},
  {variant:'larger',query:'Locate the 6 men from left to right.',behavior:'Do not invent extra boxes',boxes:[[127,111,59,184],[165,126,53,193],[258,110,52,165],[353,72,49,170]]}
 ])},
 {name:'Disambiguation',num:'03',desc:'Bind all query conditions to one candidate rather than mixing cues across objects.',variants:'easy · same target · other target · null',rule:'the referent may rebind or disappear',family:family('assets/examples/disambiguation.jpg',[
  {variant:'easy',query:'Locate the bear with a woman holding it.',behavior:'Preserve the easy referent',boxes:[[257,70,212,305]]},
  {variant:'same target',query:'Locate the bear with a round badge pinned on its ear.',behavior:'Preserve the same target',boxes:[[257,70,212,305]]},
  {variant:'other target',query:'Locate the bear with its muzzle resting on the table edge.',behavior:'Rebind to another target',boxes:[[0,148,232,227]]},
  {variant:'null',query:'Locate the bear satisfying all conditions jointly.',behavior:'Return an empty output',boxes:[]}
 ])},
 {name:'Spatial',num:'04',desc:'Reason over anchor-conditioned relations and reject an unsatisfied relation.',variants:'easy · hard · null',rule:'the relation changes, not the object category',family:family('assets/examples/spatial.jpg',[
  {variant:'easy',query:'Locate the bottle to the left of the pizza.',behavior:'Preserve the spatial referent',boxes:[[50,59,63,136]]},
  {variant:'hard',query:'Locate the bottle behind the folded napkin.',behavior:'Follow the harder anchor',boxes:[[50,59,63,136]]},
  {variant:'null',query:'Locate the bottle under the unsatisfied relation.',behavior:'Return an empty output',boxes:[]}
 ])},
 {name:'Language',num:'05',desc:'Preserve the target set across English, Chinese, German, and Japanese queries.',variants:'English · Chinese · German · Japanese',rule:'the target should remain stable',family:family('assets/examples/language.jpg',[
  {variant:'English',query:'Locate the toasted meat sauce and cheese sandwich.',behavior:'Preserve the target across language',boxes:[[121.6,34.4,147.2,147.2]]},
  {variant:'Chinese',query:'定位带肉酱和奶酪的烤面包三明治。',behavior:'Preserve the same target',boxes:[[121.6,34.4,147.2,147.2]]},
  {variant:'German',query:'Lokalisieren Sie das Toast-Sandwich mit Fleischsauce und Käse.',behavior:'Preserve the same target',boxes:[[121.6,34.4,147.2,147.2]]},
  {variant:'Japanese',query:'ミートソースとチーズを挟んだトーストサンドイッチを探してください。',behavior:'Preserve the same target',boxes:[[121.6,34.4,147.2,147.2]]}
 ])}
];
let taskIndex=0,taskTimer=null;
function selectCase(item){$('#task-query').textContent=item.query;$('#task-variant').textContent=item.variant;$('#task-behavior').textContent=item.behavior;$('#task-box-count').textContent=item.boxes.length?item.boxes.length+' ordered ground-truth box'+(item.boxes.length===1?'':'es'):'empty output (0 boxes)';$$('.family-card').forEach(c=>c.classList.toggle('selected',c.dataset.variant===item.variant))}
function renderFamily(items){const box=$('#task-family');box.innerHTML='';items.forEach(item=>{const card=document.createElement('button');card.type='button';card.className='family-card'+(item.boxes.length?'':' null-card');card.dataset.variant=item.variant;const label=document.createElement('span');label.textContent=item.variant;card.appendChild(label);if(item.boxes.length){const canvas=document.createElement('canvas'),img=new Image();img.onload=()=>{canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);ctx.lineWidth=Math.max(3,img.naturalWidth/180);ctx.strokeStyle='#d46b63';item.boxes.forEach(b=>ctx.strokeRect(b[0],b[1],b[2],b[3]))};img.src=item.image;card.insertBefore(canvas,label)}else{label.textContent=item.variant+' · empty output'}card.onclick=()=>selectCase(item);box.appendChild(card)})}
function setTask(i){taskIndex=(i+taskData.length)%taskData.length;const t=taskData[taskIndex];$('#task-number').textContent=t.num+' / 05';$('#task-title').textContent=t.name;$('#task-desc').textContent=t.desc;$('#task-variants').textContent=t.variants;$('#task-rule').textContent=t.rule;renderFamily(t.family);selectCase(t.family[0]);$$('#task-menu button').forEach((b,j)=>b.classList.toggle('active',j===taskIndex));$('#task-playback-label').textContent='auto-plays every 6s'} 
taskData.forEach((t,i)=>{const b=document.createElement('button');b.type='button';b.textContent=t.name;b.onclick=()=>{setTask(i);restartTaskTimer()};$('#task-menu').appendChild(b)});
function restartTaskTimer(){clearInterval(taskTimer);if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches)taskTimer=setInterval(()=>setTask(taskIndex+1),6000)}
$('#task-prev').onclick=()=>{setTask(taskIndex-1);restartTaskTimer()};$('#task-next').onclick=()=>{setTask(taskIndex+1);restartTaskTimer()};$('#task-panel').onmouseenter=()=>clearInterval(taskTimer);$('#task-panel').onmouseleave=restartTaskTimer;setTask(0);restartTaskTimer();
const observer=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)e.target.classList.add('visible')}),{threshold:.12});$$('.reveal').forEach(e=>observer.observe(e));
const countObserver=new IntersectionObserver(es=>es.forEach(e=>{if(!e.isIntersecting||e.target.dataset.done)return;e.target.dataset.done='1';const end=Number(e.target.dataset.count),start=performance.now();function tick(now){const p=Math.min(1,(now-start)/1100);e.target.textContent=Math.floor((1-Math.pow(1-p,3))*end).toLocaleString();if(p<1)requestAnimationFrame(tick)}requestAnimationFrame(tick)}),{threshold:.7});$$('[data-count]').forEach(e=>countObserver.observe(e));
const states=['reference condition','counterfactual challenge','target-set transition','family-level check'];let state=0;setInterval(()=>{$('#hero-state').textContent=states[++state%states.length]},2600);window.addEventListener('scroll',()=>{const h=document.documentElement.scrollHeight-innerHeight;$('#scroll-progress').style.width=(h?scrollY/h*100:0)+'%'},{passive:true});
