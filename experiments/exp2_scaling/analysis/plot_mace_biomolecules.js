// Rebuild the standalone 2W49/ApoA1 chart from committed result.json files.
const fs=require('fs'), path=require('path');
const root=path.resolve(__dirname,'../results_local_cuda/strong');
const out=path.join(__dirname,'mace_biomolecule_scaling.svg');
const all=[];
function walk(d){if(!fs.existsSync(d))return;for(const e of fs.readdirSync(d,{withFileTypes:true})){const p=path.join(d,e.name);if(e.isDirectory())walk(p);else if(e.name==='result.json'){const x=JSON.parse(fs.readFileSync(p,'utf8'));if(x.dataset_file?.startsWith('2w49')||x.dataset_file?.startsWith('apoa1'))all.push(x);}}}
walk(root);
const defs=[
 ['2W49 vacuum · MPA','2w49_vacuum_openmm.xyz','#177f6e'],
 ['2W49 solvated · MPA','2w49_solvated_openmm.xyz','#b26722'],
 ['ApoA1 · OFF24','apoa1_vacuum_openmm.xyz','#385d9e'],
];
const W=[1,2,4,8,16,32], X=w=>85+Math.log2(w)*98, Y1=v=>330-v*11.5, Y2=v=>670-v*38;
let s=`<svg xmlns="http://www.w3.org/2000/svg" width="850" height="785" viewBox="0 0 850 785"><rect width="850" height="785" fill="white"/><style>text{font:14px Arial,sans-serif;fill:#222}.small{font-size:12px}.title{font-size:19px;font-weight:bold}.axis{stroke:#777}.grid{stroke:#e4e4e4}</style><text class="title" x="35" y="30">MACE end-to-end strong scaling: 2W49 and ApoA1</text><text class="small" x="35" y="50">CuEq, GPUDirect, TF32 off; 10 warmup + 50 timed steps. Performance-only results.</text>`;
function axis(bottom,top,ticks,Y,label){s+=`<line class="axis" x1="80" y1="${bottom}" x2="610" y2="${bottom}"/><line class="axis" x1="80" y1="${top}" x2="80" y2="${bottom}"/><text x="35" y="${top-8}">${label}</text>`;for(const t of ticks)s+=`<line class="grid" x1="80" y1="${Y(t)}" x2="610" y2="${Y(t)}"/><text class="small" x="48" y="${Y(t)+4}">${t}</text>`;for(const w of W)s+=`<text class="small" x="${X(w)-7}" y="${bottom+20}">${w}</text>`;s+=`<text class="small" x="300" y="${bottom+39}">Active GPUs</text>`;}
axis(330,75,[0,5,10,15,20],Y1,'Steps/s');
for(let i=0;i<defs.length;i++){const [name,file,color]=defs[i];const p=all.filter(x=>x.dataset_file===file&&x.status==='ok').sort((a,b)=>a.world_size-b.world_size);s+=`<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${p.map(x=>`${X(x.world_size)},${Y1(x.steps_per_sec)}`).join(' ')}"/>`;for(const x of p)s+=`<circle cx="${X(x.world_size)}" cy="${Y1(x.steps_per_sec)}" r="4.5" fill="${color}"/>`;s+=`<line x1="635" y1="${112+i*24}" x2="659" y2="${112+i*24}" stroke="${color}" stroke-width="3"/><text class="small" x="666" y="${116+i*24}">${name}</text>`;}
for(const [file,w] of [['2w49_vacuum_openmm.xyz',1],['2w49_solvated_openmm.xyz',8]]){const x=all.find(v=>v.dataset_file===file&&v.world_size===w&&v.status==='oom');if(x)s+=`<text x="${X(w)-7}" y="${Y1(0)+1}" fill="#a33">×</text>`;}
s+=`<text class="small" x="635" y="220">× = recorded GPU OOM</text>`;
axis(670,425,[0,2,4,6],Y2,'Speedup from first feasible GPU count');
for(let i=0;i<defs.length;i++){const [name,file,color]=defs[i];const p=all.filter(x=>x.dataset_file===file&&x.status==='ok').sort((a,b)=>a.world_size-b.world_size);if(!p.length)continue;const base=p[0].steps_per_sec;s+=`<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${p.map(x=>`${X(x.world_size)},${Y2(x.steps_per_sec/base)}`).join(' ')}"/>`;for(const x of p)s+=`<circle cx="${X(x.world_size)}" cy="${Y2(x.steps_per_sec/base)}" r="4.5" fill="${color}"/>`;}
s+=`<text class="small" x="80" y="741">Baselines: vacuum 2 GPUs; solvated 16 GPUs; ApoA1 1 GPU. 32-GPU timing traces pending collection.</text><text class="small" x="80" y="759">Source: committed Dynamis result.json files. OOM cells excluded from scaling lines.</text></svg>`;
fs.writeFileSync(out,s);console.log(out);
