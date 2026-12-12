const examples=[
  {task:'Quantity',title:'Cardinality changes',query:'Locate the 3 men from left to right.',image:'../data_demo/images/2351230.jpg',boxes:[[127,111,59,184],[165,126,53,193],[258,110,52,165]]},
  {task:'Disambiguation',title:'Rebind to another target',query:'Locate the bear with its muzzle resting on the table edge and one long arm hanging down.',image:'../data_demo/images/2370428.jpg',boxes:[[0,148,232,227]]},
  {task:'Spatial',title:'Relation-aware grounding',query:'Locate the bottle to the left of the pizza.',image:'../data_demo/images/2412337.jpg',boxes:[[50,59,63,136]]},
  {task:'Attribute',title:'Condition-sensitive grounding',query:'Locate the glass vase under the flowers.',image:'../data_demo/images/2379718.jpg',boxes:[[39,218,58,128]]},
  {task:'Language',title:'Same target, new language',query:'ミートソースとチーズを挟んだトーストサンドイッチを探してください。',image:'../data_demo/images/culture-mdvp-v2-2k-local-000139__COCO_train2014_000000246641.jpg',boxes:[[121.6,34.4,147.2,147.2]]}
];
const canvas=document.getElementById('example-canvas'),ctx=canvas.getContext('2d'),tabs=document.getElementById('example-tabs');
function render(i){const e=examples[i],img=new Image();img.onload=()=>{canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ctx.drawImage(img,0,0);ctx.lineWidth=Math.max(3,img.naturalWidth/180);ctx.strokeStyle='#dd4035';e.boxes.forEach(b=>ctx.strokeRect(b[0],b[1],b[2],b[3]));};img.src=e.image;document.getElementById('example-task').textContent=e.task;document.getElementById('example-title').textContent=e.title;document.getElementById('example-query').textContent=e.query;document.getElementById('example-boxes').textContent=`${e.boxes.length} ground-truth box${e.boxes.length===1?'':'es'} · ordered target set`;[...tabs.children].forEach((b,j)=>b.classList.toggle('active',j===i));}
examples.forEach((e,i)=>{const b=document.createElement('button');b.textContent=e.task;b.onclick=()=>render(i);tabs.appendChild(b)});render(0);
