"""Generate the manuscript figure from the recorded native RWARE trajectories."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def make(folder, destination):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
                         "axes.edgecolor":"#66787b","axes.labelcolor":"#183940","text.color":"#183940",
                         "xtick.color":"#344c50","ytick.color":"#344c50"})
    with (folder/"episodes.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    fig=plt.figure(figsize=(7.2,4.5),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=(1,1.65))
    top=fig.add_subplot(grid[0,:])
    top.set_title("A   One scout sees the order before the carrier can",loc="left",weight="bold",fontsize=11)
    top.axis("off")
    top.set_xlim(-1,15)
    top.set_ylim(-0.9,2.8)
    for x in range(15):
        top.add_patch(Rectangle((x-.46,.05),.92,.78,fc="#edf2f1",ec="#c7d0ce",lw=.6))
    for x in (1,13):
        top.add_patch(Rectangle((x-.4,.10),.8,.68,fc="#e6c878",ec="#5f502a",lw=1.1))
    top.plot(7,.45,marker="o",ms=12,color="#087e80")
    top.plot(1,1.48,marker="^",ms=11,color="#645491")
    top.text(1.6,1.49,"Scout",va="center")
    top.plot([1,1],[1.1,.82],color="#645491",ls=":")
    top.text(1,-.19,"West shelf",ha="center",va="top")
    top.text(7,-.19,"Carrier at delivery station",ha="center",va="top")
    top.text(13,-.19,"East shelf",ha="center",va="top")
    top.text(7.6,1.55,"Exactly one shelf is requested",va="center",size=9,color="#465d61")
    ax=fig.add_subplot(grid[1,0])
    ax.set_title("B   Time cost of losing the message",loc="left",weight="bold",fontsize=10)
    distances=sorted({int(r["distance"]) for r in rows})
    for v,col,m,ls in [("hidden","#087e80","o","-"),("order_board","#796196","s","--")]:
        effects=[]
        for d in distances:
            subset=[r for r in rows if r["visibility"]==v and int(r["distance"])==d]
            means={c:np.mean([float(r["restricted_time"]) for r in subset if r["channel"]==c]) for c in ("live","masked")}
            effects.append(means["masked"]-means["live"])
        ax.plot(distances,effects,color=col,marker=m,ls=ls,lw=2,ms=5,
                label="Hidden request" if v=="hidden" else "Order board available")
    ax.set_xticks(distances);ax.set_xlabel("Carrier-to-shelf distance (cells)")
    ax.set_ylabel("Extra steps to delivery");ax.set_ylim(-.6,9);ax.set_yticks([0,2,4,6,8])
    ax.grid(axis="y",color="#dfe6e4");ax.legend(loc="upper left",fontsize=7.7,frameon=False)
    ax=fig.add_subplot(grid[1,1]);ax.set_title("C   On-time deliveries",loc="left",weight="bold",fontsize=10)
    for i,(c,color) in enumerate([("live","#087e80"),("masked","#6c7d85"),("independent","#b5a476")]):
        values=[100*np.mean([int(r["on_time"]) for r in rows if r["visibility"]==v and r["channel"]==c])
                for v in ("hidden","order_board")]
        x=np.arange(2)+(i-1)*.23
        ax.bar(x,values,width=.205,color=color,label={"live":"Live","masked":"Masked","independent":"Unrelated"}[c])
    ax.set_xlim(-.51,1.51);ax.set_ylim(0,127);ax.set_yticks([0,25,50,75,100])
    ax.set_xticks([0,1],["Hidden request","Order board"])
    ax.set_ylabel("Share by deadline (%)");ax.grid(axis="y",color="#dfe6e4")
    ax.legend(ncols=3,loc="upper center",frameon=False,handlelength=.9,columnspacing=.8,fontsize=7.1)
    fig.savefig(destination,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("two_bay",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();make(a.two_bay,a.output)
