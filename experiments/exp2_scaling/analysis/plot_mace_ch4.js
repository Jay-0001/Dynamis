// Rebuild the standalone CH4/O2 scaling chart from committed result.json files.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '../results_local_cuda');
const out = path.join(__dirname, 'mace_ch4_scaling.svg');
const rows = [];
function walk(dir) {
  if (!fs.existsSync(dir)) return;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p);
    else if (e.name === 'result.json') {
      const x = JSON.parse(fs.readFileSync(p, 'utf8'));
      if (x.dataset_file?.startsWith('ch4_') && x.status === 'ok') rows.push(x);
    }
  }
}
walk(root);
function cell(tag, w) { return rows.find(x => x.tag === tag && x.world_size === w); }
const W = [1,2,4,8,16,32], colors = {strong64k:'#1f77b4', strong256k:'#d97706', strong1m:'#13806e', weak16k:'#8148a3', weak32k:'#c05a7a', weak64k:'#178d72', weak128k:'#aa6a26'};
const S = {
  strong64k: W.slice(0,5).map(w=>cell('strong64k',w)),
  strong256k: W.slice(1).map(w=>cell('strong256k',w)),
  strong1m: [cell('strong1m',8),cell('strong1m',16),cell('weak32k',32)],
  weak16k: W.map(w=>cell('weak16k',w)),
  weak32k: W.map(w=>cell('weak32k',w)),
  weak64k: W.map(w=>w===16?cell('weak64k_r2',16):cell('weak64k',w)),
  weak128k: W.slice(0,5).map(w=>cell('weak128k',w)),
};
const X = w => 86 + Math.log2(w)*91;
const Y1 = v => 295 - v*9.1;
const Y2 = v => 651 - v*290;
let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="820" height="760" viewBox="0 0 820 760"><rect width="820" height="760" fill="#fff"/><style>text{font:14px Arial,sans-serif;fill:#222}.small{font-size:12px}.title{font-size:19px;font-weight:bold}.axis{stroke:#777;stroke-width:1}.grid{stroke:#e5e5e5;stroke-width:1}</style><text class="title" x="35" y="30">MACE OFF24 Medium on CH4/O2: end-to-end scaling</text><text class="small" x="35" y="49">CuEq, GPUDirect, TF32 off; 10 warmup + 50 timed steps. Performance-only parity waiver.</text>`;
function axes(y0,y1, ticks, fn, label){
  svg += `<line class="axis" x1="80" y1="${y0}" x2="610" y2="${y0}"/><line class="axis" x1="80" y1="${y1}" x2="80" y2="${y0}"/><text x="35" y="${y1-9}">${label}</text>`;
  for(const w of W)svg+=`<text class="small" x="${X(w)-9}" y="${y0+20}">${w}</text>`;
  for(const t of ticks)svg+=`<line class="grid" x1="80" y1="${fn(t)}" x2="610" y2="${fn(t)}"/><text class="small" x="50" y="${fn(t)+4}">${t}</text>`;
  svg+=`<text class="small" x="290" y="${y0+39}">Active GPUs</text>`;
}
axes(295,75,[0,5,10,15,20,25],Y1,'Steps/s (strong scaling)');
function draw(key, points, y, labelY){
  const p=points.filter(Boolean); const c=colors[key];
  svg+=`<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${p.map(v=>`${X(v.world_size)},${y(v.steps_per_sec)}`).join(' ')}"/>`;
  for(const v of p)svg+=`<circle cx="${X(v.world_size)}" cy="${y(v.steps_per_sec)}" r="4" fill="${c}"/>`;
  svg+=`<line x1="635" y1="${labelY}" x2="659" y2="${labelY}" stroke="${c}" stroke-width="3"/><text class="small" x="666" y="${labelY+4}">${key}</text>`;
}
draw('strong64k',S.strong64k,Y1,110); draw('strong256k',S.strong256k,Y1,133); draw('strong1m',S.strong1m,Y1,156);
const bad=cell('strong64k',32);if(bad)svg+=`<circle cx="${X(32)}" cy="${Y1(bad.steps_per_sec)}" r="6" fill="white" stroke="#b33" stroke-width="2"/><text class="small" x="627" y="205" fill="#b33">64K/32: suspect first pass</text>`;
svg+=`<text class="small" x="80" y="357">1.02M/32 point uses the identical XYZ from the weak32k-tag run (job 246452).</text>`;
axes(651,405,[0.5,0.75,1],Y2,'Weak scaling throughput / 1-GPU throughput');
for(const [i,key] of ['weak16k','weak32k','weak64k','weak128k'].entries()){
  const p=S[key].filter(Boolean);const base=p[0]?.steps_per_sec;if(!base)continue;
  draw(key,p.map(v=>({...v,steps_per_sec:v.steps_per_sec/base})),Y2,453+i*23);
}
svg+=`<text class="small" x="80" y="712">Weak 128K/GPU ends at 16 GPUs; 4.10M/32 was not a valid 50-step result.</text><text class="small" x="80" y="731">Source: committed Dynamis result.json files. Suspect 64K/32 excluded from line.</text></svg>`;
fs.mkdirSync(__dirname,{recursive:true});fs.writeFileSync(out,svg);console.log(out);
