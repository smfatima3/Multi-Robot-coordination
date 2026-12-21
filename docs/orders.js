// One matched order. Coordinates are native observations, sampled at five-second intervals.
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const layout=$('t-layout'), order=$('t-order'), slider=$('t-seek'), button=$('t-play');
  const title=['No local read or matched view','Peer opportunity only','Local read available'];
  const letter=v=>v===0?'A':v===1?'B':'blank';
  let starts,timer;
  function reset(){clearInterval(timer);timer=null;button.textContent='Play';}
  function show(){
    if(!starts)return;
    const sample=starts[+layout.value],job=sample.orders[+order.value],k=+slider.value;
    $('t-time').textContent=k*5+' / 100 s';
    $('t-caption').textContent='Seed '+sample.seed+' · Carrier '+job.carrier+' · Peer '+job.peer;
    $('t-group').textContent=title[job.group];
    const reading=job.local_age===null?'No local scan':('Local scan '+letter(job.local)+' · '+job.local_age+' s old');
    $('t-local').textContent=reading+'. Older warehouse record '+letter(job.record)+'.';
    $('t-peer').textContent=job.opportunity_age===null?'The assigned peer had no view. The receiver ignores its packet.':
      (job.peer_age===null?'The peer had a view but missed the read.':'The peer recorded '+letter(job.scan)+' '+job.peer_age+' s before release.')+(job.message<0?' The private packet was blank.':' The private packet indicated '+letter(job.message)+'.');
    const c=$('t-map').getContext('2d');
    c.fillStyle='#112e37';c.fillRect(0,0,1060,548);
    const X=x=>55+x*.142,Y=y=>507-y*.142;
    c.strokeStyle='#23434b';c.lineWidth=1;
    for(let i=0;i<14;i++){c.beginPath();c.moveTo(X(i*500),30);c.lineTo(X(i*500),518);c.stroke();}
    for(let i=0;i<7;i++){c.beginPath();c.moveTo(27,Y(i*500));c.lineTo(1032,Y(i*500));c.stroke();}
    c.fillStyle='#ffd090';for(const [,x,y] of sample.stations)c.fillRect(X(x)-9,Y(y)-16,18,32);
    for(const [a,color] of [['masked','#b5c9ff'],['private','#7aefb2']]){
      const record=job[a];
      c.beginPath();c.lineWidth=a==='masked'?10:5;c.strokeStyle=color;c.lineJoin='round';
      c.setLineDash(a==='masked'?[12,7]:[]);
      record.path.slice(0,k+1).forEach(([x,y],i)=>i?c.lineTo(X(x),Y(y)):c.moveTo(X(x),Y(y)));
      c.stroke();c.setLineDash([]);
      const [x,y]=record.path[k];
      c.beginPath();c.arc(X(x),Y(y),a==='masked'?15:9,0,2*Math.PI);c.fillStyle=color;c.fill();
      const status=record.service===-1?'Unserved at 150 s':(record.service<=270?'On time':'Late')+' · '+(record.service-150)+' s';
      $('t-'+a).textContent='First stop '+letter(record.first)+' · '+status;
    }
    c.font='bold 27px Segoe UI, sans-serif';c.textAlign='center';c.textBaseline='middle';
    job.coords.forEach(([,x,y],i)=>{
      c.strokeStyle='#f3f8fc';c.lineWidth=3;c.strokeRect(X(x)-11,Y(y)-11,22,22);
      const dy=(i===0||y<220)&&y<3000?-33:33;
      c.lineWidth=7;c.strokeStyle='#112e37';c.strokeText(letter(i),X(x),Y(y)+dy);
      c.fillStyle='white';c.fillText(letter(i),X(x),Y(y)+dy);
    });
    $('t-target').textContent='Requested address '+letter(job.truth)+' · Service cutoff 120 s';
  }
  function change(){reset();slider.value=0;show();}
  async function init(){
    const res=await fetch('assets/paths12.json');
    if(!res.ok)throw Error();
    starts=(await res.json()).starts;
    order.replaceChildren(...starts[0].orders.map((_,i)=>new Option('Order '+(i+1),i)));
    layout.onchange=()=>{order.value='0';change();};order.onchange=change;
    slider.oninput=()=>{reset();show();};
    button.onclick=()=>{
      if(timer){reset();return;}
      if(+slider.value===20)slider.value=0;
      button.textContent='Pause';show();
      timer=setInterval(()=>{slider.value=+slider.value+1;show();if(+slider.value===20)reset();},400);
    };
    for(const a of [layout,order,button,slider])a.disabled=false;
    document.addEventListener('visibilitychange',()=>{if(document.hidden)reset();});
    show();
  }
  init().catch(()=>{$('t-caption').textContent='Unable to load the recorded paths. The results below are available offline.';});
})();
