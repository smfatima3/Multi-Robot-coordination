"""Plot paired delivery effects within the two held-out warehouse cohorts."""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"rss-diagnosis-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def plot():
    primary=json.loads((HERE/"diagnosis_results.json").read_bytes())["paired_effects"]
    fresh=json.loads((HERE/"clock_content/results.json").read_bytes())["effects"]
    groups=[
        ("Private channels and clean reference",primary,[
            ("clean_dense minus masked","Clean, every step"),
            ("native minus masked","Original private radio"),
            ("rr minus masked","Categorical, five releases"),
            ("gaussian minus masked","Gaussian, five releases"),
            ("same_clock_rr minus masked","Categorical, every step")]),
        ("Clean reports on 32 fresh starts",fresh,[
            ("all_500 minus masked","All candidates, every step"),
            ("one_500 minus masked","One candidate, every step"),
            ("all_5 minus masked","All candidates, five releases"),
            ("one_5 minus masked","One candidate, five releases")])]
    fig,axs=plt.subplots(2,1,figsize=(8.4,5.4),sharex=True,gridspec_kw={"height_ratios":[5,4]})
    for ax,(title,data,series),color in zip(axs,groups,["#26517b","#187363"]):
        for y,(key,label) in enumerate(series):
            row=data[key]
            mean=row["mean"]
            lo,hi=row["ci95"]
            ax.plot([lo,hi],[y,y],lw=2.4,color=color)
            ax.scatter(mean,y,s=37,color=color,zorder=3)
        ax.set_yticks(range(len(series)),[label for _,label in series])
        ax.set_ylim(len(series)-.45,-.55)
        ax.axvline(0,color="#52575e",linewidth=.9,linestyle="--")
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
        ax.set_title(title,loc="left",fontsize=12,fontweight="bold",pad=8)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=6)
    axs[-1].set_xlabel("Additional deliveries per 500 steps relative to masked reports")
    bounds=np.array([data[key]["ci95"] for _,data,items in groups for key,_ in items])
    axs[-1].set_xlim(np.floor(bounds.min())-.3,np.ceil(bounds.max())+.3)
    fig.subplots_adjust(left=.33,right=.97,top=.93,bottom=.15,hspace=.46)
    fig.text(.33,.03,"Points are paired means. Lines are 95% intervals over 32 resets per cohort.",fontsize=8)
    dest=HERE.parents[1]/"outputs/RSS_privacy_diagnosis_effects.png"
    fig.savefig(dest,dpi=170,facecolor="white")
    plt.close(fig)
    return dest


if __name__=="__main__":
    print(plot())
