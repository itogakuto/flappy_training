class QAgent {
 constructor(){this.reset()}
 reset(){this.Q=new Map();this.episodes=0;this.best=0;this.epsilon=1;this.history=[];this.lastQ=[0,0]}
 values(s){if(!this.Q.has(s))this.Q.set(s,[0,0]);return this.Q.get(s)}
 act(s){const q=this.values(s);this.lastQ=q.slice();return Math.random()<this.epsilon?Math.floor(Math.random()*2):(q[1]>q[0]?1:0)}
 learn(s,a,r,next,dead){const q=this.values(s);const target=r+(dead?0:.97*Math.max(...this.values(next)));q[a]+=.18*(target-q[a])}
 finish(score){this.episodes++;this.best=Math.max(this.best,score);this.history.push(score);if(this.history.length>3000)this.history.shift();this.epsilon=Math.max(.025,Math.pow(.997,this.episodes))}
}