"use strict";
const find = id => document.getElementById(id);
const colors = ["#73e5bd","#ffb981","#aaafff","#f1d36d"];
let study, tick = 0, timer;
function paint(canvas, metrics, arm) {
  const ctx = canvas.getContext("2d"), size = 24, x0 = (canvas.width-size*study.width)/2, y0=18;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle = "#234249"; ctx.fillRect(x0,y0,size*study.width,size*study.height);
  ctx.fillStyle = "#586b69";
  for (const [x,y] of study.racks) ctx.fillRect(x0+x*size+2,y0+y*size+2,size-4,size-4);
  ctx.strokeStyle="#efcd7f";ctx.lineWidth=3;
  for (const [x,y] of study.goals) ctx.strokeRect(x0+x*size+3,y0+y*size+3,size-6,size-6);
  arm.frames[tick].forEach(([x,y,carried],i)=>{
    const cx=x0+(x+.5)*size,cy=y0+(y+.5)*size;
    ctx.beginPath();ctx.arc(cx,cy,size*.44,0,Math.PI*2);ctx.fillStyle=colors[i];ctx.fill();
    ctx.strokeStyle=carried?"#fff":"#214047";ctx.lineWidth=2;ctx.stroke();
    ctx.fillStyle="#112b32";ctx.font="bold 14px sans-serif";ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillText(String(i+1),cx,cy);
  });
  const served=arm.jobs.filter(j=>j.completion>=0&&j.completion<=tick);
  const timely=served.filter(j=>j.completion<=j.due&&j.due<=500).length;
  const received=arm.slots.filter(s=>s.t<=tick).reduce((sum,s)=>sum+s.read,0);
  metrics.textContent = timely+" on time · "+served.length+" delivered · "+received+" reports read";
}
function redraw() {
  paint(find("left"),find("lm"),study.arms.masked);
  paint(find("right"),find("rm"),study.arms[find("arm").value]);
  find("step").value=tick;find("clock").textContent=tick+" / 500";
}
function stop(){clearInterval(timer);timer=undefined;find("play").textContent=tick===500?"Replay":"Play";}
async function init(){
  const response=await fetch("assets/replay.json");
  if(!response.ok)throw new Error("replay unavailable");
  study=await response.json();redraw();find("play").disabled=false;find("status").textContent="";
  find("step").oninput=e=>{tick=Number(e.target.value);stop();redraw();};
  find("arm").onchange=redraw;
  find("next").onclick=()=>{stop();tick=tick>=400?500:(Math.floor(tick/100)+1)*100;redraw();stop();};
  find("play").onclick=()=>{
    if(timer){stop();return;}if(tick===500)tick=0;
    find("play").textContent="Pause";redraw();
    timer=setInterval(()=>{tick++;redraw();if(tick>=500)stop();},50);
  };
}
init().catch(()=>{find("status").textContent="Interactive data could not load. The recorded video below shows this shift.";});
