// Dependency-free dense neural network, ReLU hidden layers and linear Q outputs.
class Network {
 constructor(){this.layers=[4,32,32,2].slice(1).map((n,i)=>{const m=[4,32,32][i];return {m,n,w:Array.from({length:n*m},()=> (Math.random()*2-1)*Math.sqrt(6/m)),b:Array(n).fill(0)}})}
 forward(s){const acts=[s];for(let k=0;k<this.layers.length;k++){const {m,n,w,b}=this.layers[k],x=acts[k];acts.push(b.map((v,j)=>{for(let i=0;i<m;i++)v+=w[j*m+i]*x[i];return k===this.layers.length-1?v:Math.max(0,v)}))}return acts}
 predict(s){return this.forward(s).at(-1)}
 copy(other){this.layers=other.layers.map(l=>({m:l.m,n:l.n,w:l.w.slice(),b:l.b.slice()}))}
 train(batch,lr){const grads=this.layers.map(l=>({w:Array(l.w.length).fill(0),b:Array(l.n).fill(0)}));let loss=0;
 for(const {s,a,y} of batch){const acts=this.forward(s),err=acts.at(-1)[a]-y;loss+=Math.abs(err)<=1?.5*err*err:Math.abs(err)-.5;let d=[0,0];d[a]=Math.max(-1,Math.min(1,err));
 for(let k=this.layers.length-1;k>=0;k--){const {m,n,w}=this.layers[k],g=grads[k],prev=Array(m).fill(0);for(let j=0;j<n;j++){g.b[j]+=d[j];for(let i=0;i<m;i++){g.w[j*m+i]+=d[j]*acts[k][i];prev[i]+=w[j*m+i]*d[j]}}d=prev.map((v,i)=>acts[k][i]>0?v:0)}}
 this.adamStep=(this.adamStep||0)+1;this.layers.forEach((l,k)=>{for(const key of ['w','b']){const mk='m_'+key,vk='v_'+key;l[mk]??=Array(l[key].length).fill(0);l[vk]??=Array(l[key].length).fill(0);for(let i=0;i<l[key].length;i++){const g=grads[k][key][i]/batch.length;l[mk][i]=.9*l[mk][i]+.1*g;l[vk][i]=.999*l[vk][i]+.001*g*g;l[key][i]-=lr*(l[mk][i]/(1-.9**this.adamStep))/(Math.sqrt(l[vk][i]/(1-.999**this.adamStep))+1e-8)}}});return loss/batch.length}
}
class DQNAgent {
 constructor(){this.reset()}
 reset(){this.online=new Network();this.target=new Network();this.target.copy(this.online);this.memory=[];this.cursor=0;this.steps=0;this.updates=0;this.episodes=0;this.best=0;this.epsilon=1;this.history=[];this.lastQ=[0,0];this.loss=0}
 act(s){this.lastQ=this.online.predict(s);return Math.random()<this.epsilon?Math.floor(Math.random()*2):Number(this.lastQ[1]>this.lastQ[0])}
 learn(s,a,r,next,dead){this.memory[this.cursor]={s,a,r,next,dead};this.cursor=(this.cursor+1)%20000;this.steps++;this.epsilon=Math.max(.05,Math.exp(-Math.max(0,this.steps-500)/30000));if(this.memory.length<500||this.steps%4)return;
 const batch=Array.from({length:32},()=>{const t=this.memory[Math.floor(Math.random()*this.memory.length)];return {s:t.s,a:t.a,y:t.r+(t.dead?0:.99*this.target.predict(t.next)[Number(this.online.predict(t.next)[1]>this.online.predict(t.next)[0])])}});this.loss=this.online.train(batch,.001);if(++this.updates%250===0)this.target.copy(this.online)}
 finish(score){this.episodes++;this.best=Math.max(this.best,score);this.history.push(score);if(this.history.length>3000)this.history.shift()}
}
