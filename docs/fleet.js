// Draw one-second samples exported by work/rss_extension/raw/trace.py.
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const fleet = el('fleet-size'), treatment = el('treatment'), focus = el('focus-order');
  const run = el('run-fleet'), seek = el('seek'), jump = document.querySelectorAll('.jumps button');
  const timely = j => j[14] >= 0 && j[14] <= j[11];
  const reached = (x,t) => x >= 0 && x <= t;
  const palette = {private:'Private', clean:'Clean', masked:'Masked'};
  let data, pods, t = 0, timer, version = 0;
  function map(which, arm, order) {
    const ctx = el('map-' + which).getContext('2d');
    const i = data.ids.indexOf(order[1]);
    const X = x => x / 5 + 16, Y = y => 576 - y / 5;
    const disc = (x,y,r,color,border,width) => {
      ctx.beginPath(); ctx.arc(X(x),Y(y),r,0,2*Math.PI);
      ctx.fillStyle = color; ctx.fill();
      if (border) { ctx.lineWidth = width; ctx.strokeStyle = border; ctx.stroke(); }
    };
    ctx.fillStyle='#0c242c'; ctx.fillRect(0,0,1160,592);
    ctx.fillStyle='#385860';
    for (const [,x,y] of data.pods) ctx.fillRect(X(x)-7,Y(y)-7,14,14);
    ctx.fillStyle='#ffbf6b';
    for (const [,x,y] of data.stations) ctx.fillRect(X(x)-10,Y(y)-17,20,34);
    if(t>=order[10]) {
      const [,x,y]=pods.get(order[3+order[5]]);
      ctx.strokeStyle='#fca9b2';ctx.lineWidth=5;
      ctx.strokeRect(X(x)-14,Y(y)-14,28,28);
      const stop = reached(order[14],t) ? order[14] : t;
      ctx.beginPath();ctx.lineWidth=5;ctx.strokeStyle='#80efd1';ctx.lineJoin='round';
      for (let k=order[10];k<=stop;k++) {
        const [a,b]=arm.frames[k][i];
        if (k===order[10]) ctx.moveTo(X(a),Y(b)); else ctx.lineTo(X(a),Y(b));
      }
      ctx.stroke();
    }
    const frame=arm.frames[t];
    for (const [k,[x,y,cargo]] of frame.entries()) {
      if(k===i) continue;
      disc(x,y,10,'#70b5ff',cargo<0?'#081f26':'#fff',cargo<0?3:5);
    }
    const [x,y,cargo]=frame[i];
    disc(x,y,24,'rgba(123,247,204,.18)','#96f6d8',3);
    disc(x,y,13,'#91f6d3',cargo<0?'#0b2428':'white',4);
  }
  function panel(key,which) {
    const arm=data.arms[key], j=arm.jobs[Number(focus.value)];
    map(which,arm,j);
    const served=arm.jobs.filter(q=>reached(q[14],t));
    const on=served.filter(timely).length;
    el('count-'+which).textContent=on+' on time  ·  '+served.length+' served';
    const released=t>=j[10];
    const msg=key==='masked'?'Withheld':j[8]===-1?'Blank report':'Report '+(j[8]===0?'A':'B');
    const first=j[9]===0?'A':'B', truth=j[5]===0?'A':'B';
    el('detail-'+which).textContent=released?msg+'  ·  First stop '+first+'  ·  Target '+truth:'Releases at '+j[10]+' s';
    let txt='Due at '+j[11]+' s';
    if(reached(j[14],t)) txt='Served at '+j[14]+' s · '+(timely(j)?'On time':'Late')+' · Due '+j[11]+' s';
    else if(released) {
      let state=reached(j[19],t)?'At station':reached(j[13],t)?'Rack collected':reached(j[18],t)?'First stop reached':reached(j[12],t)?'En route':'Awaiting dispatch';
      txt=state+' · '+(t>=j[11]?'Missed deadline':txt);
    }
    el('progress-'+which).textContent=txt;
  }
  function draw(){
    if(!data) return;
    seek.value=t; el('elapsed').textContent=t+' / 300 s';
    el('arm-title').textContent=palette[treatment.value];
    panel('masked','a');panel(treatment.value,'b');
    const count=key=>data.arms[key].jobs.filter(timely).length;
    el('start-result').textContent='In this '+data.n+'-robot start, '+treatment.value+' access met '+count(treatment.value)+' of '+2*data.n+' deadlines. Masking met '+count('masked')+'. The study estimates below use all paired starts.';
    run.textContent=timer?'Pause':t===300?'Replay':'Play';
  }
  function stop(){clearInterval(timer);timer=null;}
  function go(to){stop();t=to;draw();}
  function play(){
    if(!data) return;
    stop();if(t===300) t=0;
    timer=setInterval(()=>{t++; if(t>=300) stop();draw();},1000/Number(el('rate').value));draw();
  }
  function enable(ok) {for(const item of [run,seek,focus,treatment,...jump])item.disabled=!ok;}
  async function loadTrace(){
    stop();const tag=++version;data=null;enable(false);
    el('trace-id').textContent='Loading…';
    try {
      const response=await fetch('assets/e10-'+fleet.value+'.json');
      if(!response.ok) throw Error('missing data');
      const trace=await response.json();
      if(tag!==version)return;
      if(trace.n!==Number(fleet.value)||!Object.values(trace.arms).every(a=>a.frames.length===301&&a.jobs.length===2*trace.n))throw Error('invalid trace');
      data=trace;pods=new Map(data.pods.map(p=>[p[0],p]));
      focus.replaceChildren(...data.arms.masked.jobs.map(j=>new Option('Order '+(j[0]+1)+' · Bot '+j[1], String(j[0]))));
      el('trace-id').textContent='Seed '+data.seed+' · 1 s samples';
      enable(true);go(0);
    }catch(err){
      if(tag===version){data=null;enable(false);el('trace-id').textContent='Replay unavailable. Reload or change fleets.';}
    }
  }
  run.onclick=()=>timer?go(t):play();
  el('rate').onchange=()=>{if(timer)play();};
  seek.oninput=()=>go(Number(seek.value));
  treatment.onchange=draw;
  focus.onchange=()=>go(data.arms.masked.jobs[Number(focus.value)][10]);
  fleet.onchange=loadTrace;
  jump.forEach(b=>b.onclick=()=>go(Number(b.dataset.at)));
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&timer)go(t);});
  loadTrace();
})();
