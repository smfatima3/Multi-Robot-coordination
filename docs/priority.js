// Matched RAWSim-O observations. Each tick is a recorded sample, never interpolated.
(() => {
  'use strict';
  const $ = id => document.getElementById('p-' + id);
  const select = $('case'), seek = $('seek'), play = $('play');
  let cases, timer;
  const label = n => ['A','B'][n] || 'blank';
  const stop = () => {clearInterval(timer); timer=null; play.textContent='Play';};
  function draw(canvas, r, arm, frame) {
    const ctx = canvas.getContext('2d'), w=600, h=335;
    const landmarks = r.racks.concat(r.stations).map(row=>row.slice(1));
    const xy = r.arms.flatMap(a=>a.frames.flat()).concat(landmarks);
    const xs=xy.map(z=>z[0]), ys=xy.map(z=>z[1]);
    const x0=Math.min(...xs), y0=Math.min(...ys), x1=Math.max(...xs), y1=Math.max(...ys);
    const scale=Math.min((w-70)/(x1-x0),(h-58)/(y1-y0));
    const pos = ([x,y]) => [w/2+(x-(x1+x0)/2)*scale,h/2-(y-(y1+y0)/2)*scale];
    ctx.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);
    ctx.fillStyle='#112e36'; ctx.fillRect(0,0,w,h);
    ctx.fillStyle='#29444d';
    for(let x=13;x<w;x+=16)for(let y=9;y<h;y+=16)ctx.fillRect(x,y,1.6,1.6);
    const circle=(x,y,a,color)=>{ctx.beginPath();ctx.arc(x,y,a,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();};
    for(const row of r.stations) {
      const [x,y]=pos(row.slice(1));
      ctx.fillStyle='#ffbf6b';ctx.fillRect(x-5,y-7,10,14);
    }
    arm.frames[frame].forEach((p,i)=>{if(i!==r.carrier)circle(...pos(p),4.2,'#8db8df');});
    const trail=arm.frames.slice(0,frame+1).map(f=>pos(f[r.carrier]));
    for(const p of trail)circle(...p,2.6,'#89e6bd');
    r.racks.forEach((row,i)=>{
      const [x,y]=pos(row.slice(1));
      ctx.strokeStyle=i===arm.choice?'#f7fbf9':'#88a4a8';
      ctx.lineWidth=i===arm.choice?2.5:1.5;
      ctx.strokeRect(x-9,y-9,18,18);
      const sign=i===0?-1:1;
      ctx.font='bold 15px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillStyle='#112e36';ctx.fillRect(x-10,y+sign*20-9,20,18);
      ctx.fillStyle='#fff';ctx.fillText(label(i),x,y+sign*20);
    });
    const focus=trail[trail.length-1];
    circle(...focus,8,'#a6ffcb'); circle(...focus,3.6,'#183941');
    ctx.beginPath();ctx.arc(...focus,12,0,Math.PI*2);ctx.strokeStyle='#a6ffcb';ctx.lineWidth=1;ctx.stroke();
  }
  function render() {
    const key=select.value, r=cases[key], frame=Number(seek.value);
    $('time').textContent='+'+(5*frame)+' s / 100 s';
    $('id').textContent=(r.layout===3?'East':'West')+' · Start '+r.seed+' · Order '+r.order;
    $('facts').textContent='Robot '+r.carrier+'  ·  Correct rack '+label(r.truth)+'  ·  Local read '+(r.local<0?'none':label(r.local))+'  ·  Private packet '+label(r.packet);
    const changed=r.otherChanges===1?'One other robot changed destination.':r.otherChanges+' other robots changed destination.';
    $('explain').textContent=(r.local>=0?'Both runs kept the same local choice. ':'The packet changed the carrier’s first choice. ')+changed+' The last recorded position is 20 seconds before the deadline. Pick times come from the station event log.';
    r.arms.forEach((a,i)=>{
      draw($('map'+i),r,a,frame);
      $('first'+i).textContent='First rack '+label(a.choice);
      const good=a.picked>=150 && a.picked<=270;
      const el=$('event'+i);
      el.textContent=a.picked<0?'No pick by +150 s':(good?'On time':'Late')+' · picked at +'+(a.picked-150)+' s';
      el.classList.toggle('late',!good);
    });
  }
  function start() {
    if(timer){stop();return;}
    if(+seek.value===20)seek.value=0;
    play.textContent='Pause';render();
    timer=setInterval(()=>{seek.value=+seek.value+1;render();if(+seek.value===20)stop();},340);
  }
  fetch('assets/e13.json').then(r=>{if(!r.ok)throw Error(r.status);return r.json();}).then(data=>{
    cases=data.cases;
    select.addEventListener('change',()=>{stop();seek.value=0;render();});
    seek.addEventListener('input',()=>{stop();render();});
    play.addEventListener('click',start);
    document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
    render();play.disabled=false;select.disabled=false;seek.disabled=false;
  }).catch(()=>{$('facts').textContent='The replay could not load. Follow the results link below to inspect the archived records.';});
})();
