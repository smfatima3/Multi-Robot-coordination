"""Render the paper figures and replay an outcome-independent held-out shift."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rware.warehouse import ObservationType, RewardType

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "work/deadline_rss_v2"
MEDIA = ROOT / "docs/assets"
ARMS = {"masked":"Reports masked", "proposed":"Selective reading", "all":"Accept all"}
COLORS = ["#73e5bd", "#ffb981", "#aaafff", "#f1d36d"]
sys.path.insert(0,str(STUDY))
from physics_audit import verify


def read(path):
    return json.loads(path.read_bytes())


def replay():
    path = min((STUDY/"traces/e2").glob("original-moderate-original-*.json.gz"))
    receipt = read(STUDY/"runs/e2"/path.name.replace(".json.gz",".json"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["evidence_sha256"]
    traces = json.loads(gzip.decompress(path.read_bytes()))["arms"]
    output = {"seed":receipt["seed"],"trace":path.relative_to(ROOT).as_posix(),
              "sha256":receipt["evidence_sha256"],"arms":{}}
    for name in ARMS:
        ep = traces[name]
        verify(ep, True)
        env = gym.make("rware-small-4ag-v2",observation_type=ObservationType.DICT,
                       reward_type=RewardType.GLOBAL,sensor_range=2,request_queue_size=4,
                       max_steps=500,max_inactivity_steps=500,normalised_coordinates=False,
                       msg_bits=0,disable_env_checker=True)
        try:
            env.reset(seed=ep["seed"])
            raw=env.unwrapped
            raw.request_queue=[]
            output.update(width=int(raw.highways.shape[1]),height=int(raw.highways.shape[0]),
                          racks=[[int(s.x),int(s.y)] for s in raw.shelfs],goals=[list(map(int,g)) for g in raw.goals])
            def poses():
                return [[int(a.x),int(a.y),int(a.carrying_shelf is not None)] for a in raw.agents]
            frames=[poses()]
            for action in np.frombuffer(bytes.fromhex(ep["actions"]),dtype=np.uint8).reshape(500,4):
                env.step(tuple(map(int,action)))
                frames.append(poses())
            slots=[{"t":s["t"],"robot":s["i"],"read":s["received"]} for s in ep["slots"]]
            output["arms"][name]={"frames":frames,"jobs":ep["jobs"],"slots":slots,"metrics":receipt["arms"][name]}
        finally:
            env.close()
    (MEDIA/"replay.json").write_text(json.dumps(output,separators=(",",":")),encoding="utf8")
    return output


def figures():
    a=read(STUDY/"analysis.json")
    single=read(STUDY/"older_windows_audit.json")["single_order"]["timely_per_condition_and_channel"]
    def save(fig,name):
        fig.savefig(MEDIA/(name+".png"),dpi=180,bbox_inches="tight",facecolor="white")
        fig.savefig(MEDIA/(name+".pdf"),bbox_inches="tight",facecolor="white")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    xs=np.arange(2)
    for off,(arm,label,color) in enumerate([("masked","Masked","#62727c"),("private","Private","#117b69"),("clean","Clean","#d77730")]):
        vals=[single[f"{c}/{arm}"]/768*100 for c in ("peer_only","local80")]
        bars=ax.bar(xs+(off-1)*.22,vals,.20,color=color,label=label)
        ax.bar_label(bars,fmt="%.1f",padding=2,fontsize=9)
    ax.set_xticks(xs,["Only peers have advance information","Carrier has an 80%-reliable cue"])
    ax.set_ylim(0,113); ax.set_ylabel("On-time rack service (%)"); ax.legend(ncol=3,loc="lower center")
    ax.set_title("Which robot knows the requested rack?",loc="left",fontweight="bold")
    ax.spines[["right","top"]].set_visible(False)
    save(fig,"receiver-information")
    fig,ax=plt.subplots(figsize=(8.4,3.7),layout="constrained")
    rows=[("Original / reports masked",a["e2"]["contrasts"]["masked_on"]),
          ("Original / accept all",a["e2"]["contrasts"]["all_on"]),
          ("Original / local-information rule",a["e2"]["contrasts"]["local_on"]),
          ("Transfer / local-information rule",a["e3"]["new_congestion"]["contrasts"]["local_on"])]
    ax.axvline(0,color="#64747b",lw=1,ls="--")
    for i,(label,v) in enumerate(rows):
        x,lo,hi=(100*v[k] for k in ("mean","lo","hi"))
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt="o",color="#117b69" if i==0 else "#39536a",capsize=5,lw=2)
        ax.text(3.85,i,f"{x:+.2f}  [{lo:+.2f}, {hi:+.2f}]",va="center",size=9)
    ax.set_yticks(range(4),[r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(-3.75,7.2);ax.set_xticks([-3,-2,-1,0,1,2,3]);ax.set_xlabel("Selective reading minus comparator (percentage points)")
    ax.set_title("Does selective reading improve on-time service?",loc="left",fontweight="bold")
    ax.spines[["right","top","left"]].set_visible(False)
    save(fig,"shift-deadlines")


def font(size):
    for file in [Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/segoeui.ttf",Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
        if file.exists():
            return ImageFont.truetype(str(file),size)
    return ImageFont.load_default(size=size)


def movie(data):
    big,med,small=font(29),font(21),font(16)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
         "-s","960x640","-r","20","-i","-","-an","-c:v","libx264","-crf","20","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(MEDIA/"warehouse-shift.mp4")]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for tick in range(501):
            im=Image.new("RGB",(960,640),"#10252c");d=ImageDraw.Draw(im)
            d.text((32,13),"Private peer reports in a four-robot warehouse",font=big,fill="#eff7ef")
            d.text((32,55),f"Matched start {data['seed']}    /    Moderate load    /    Elapsed actions {tick:03d} of 500",font=small,fill="#acc7c5")
            for panel,key in enumerate(["masked","proposed"]):
                arm=data["arms"][key];left=37+panel*475;top=123;c=23
                d.text((left,85),ARMS[key],font=med,fill="#eff7ef")
                d.rectangle([left,top,left+c*data["width"],top+c*data["height"]],fill="#1a383e")
                def box(x,y,pad):
                    return (left+x*c+pad,top+y*c+pad,left+(x+1)*c-pad,top+(y+1)*c-pad)
                for x,y in data["racks"]:d.rounded_rectangle(box(x,y,2),radius=3,fill="#516666")
                for x,y in data["goals"]:d.rectangle(box(x,y,2),outline="#f2d490",width=3)
                for i,(x,y,load) in enumerate(arm["frames"][tick]):
                    d.ellipse(box(x,y,2),fill=COLORS[i],outline="white" if load else "#173a42",width=3)
                    d.text((left+x*c+c/2,top+y*c+c/2-1),str(i+1),anchor="mm",font=small,fill="#0b2025")
                jobs=[j for j in arm["jobs"] if 0<=j["completion"]<=tick]
                on=sum(j["completion"]<=j["due"]<=500 for j in jobs)
                for offset,number,label in [(0,on,"on time"),(77,len(jobs),"delivered")]:
                    d.text((left+245,top+offset),str(number),font=big,fill="#86ddc4")
                    d.text((left+245,top+offset+36),label,font=small,fill="#c4d6d4")
                latest=sum(s["read"] for s in arm["slots"] if s["t"]<=tick)
                d.text((left+245,top+175),f"{latest} reports read",font=small,fill="#dcece7")
            d.text((32,604),"Numbered circles: robots    /    White rim: carrying a shelf    /    Gold square: delivery station",font=small,fill="#d9e6de")
            if tick==100: im.save(MEDIA/"replay-poster.jpg",quality=93)
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait(): raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    MEDIA.mkdir(parents=True,exist_ok=True)
    frames=replay()
    figures()
    movie(frames)
