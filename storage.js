// IndexedDB: one atomic checkpoint per experiment, including complete episode history.
const CONFIG={algorithm:'Double DQN',version:2,layers:[4,32,32,2],optimizer:'Adam',learningRate:.001,gamma:.99,batchSize:32,replayCapacity:20000,warmup:500,trainEvery:4,targetEvery:250,epsilonMin:.05,epsilonDecay:30000,rewards:{alive:.1,pass:10,death:-10,alignment:.02}};
const dbReady=new Promise((resolve,reject)=>{const r=indexedDB.open('flappy-training-dqn2',1);r.onupgradeneeded=()=>r.result.createObjectStore('runs',{keyPath:'id'});r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error)});
async function dbOp(mode,fn){const db=await dbReady;return new Promise((resolve,reject)=>{const tx=db.transaction('runs',mode),r=fn(tx.objectStore('runs'));tx.oncomplete=()=>resolve(r.result);tx.onabort=tx.onerror=()=>reject(tx.error||r.error)})}
const saveRun=r=>dbOp('readwrite',s=>s.put(r));
const listRuns=()=>dbOp('readonly',s=>s.getAll());
function downloadData(name,data,type){const url=URL.createObjectURL(new Blob([data],{type})),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),60000)}
function csvRun(r){const keys=['episode','steps','score','reward','epsilon','loss','updates','timestamp','jump_rate','death_cause','mean_q_idle','mean_q_jump'];return '\uFEFF'+[ ['run_id','algorithm',...keys].join(','),...r.rows.map(x=>[r.id,r.config.algorithm,...keys.map(k=>x[k])].join(','))].join('\r\n')}
