"""Create a vector figure from the two separate E13 primary analyses."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent
r=json.loads((H/'results.json').read_bytes())
g=json.loads((H/'graph/results.json').read_bytes())
keys=['peer','local','interaction']
labels=['Peer opportunity\nwithout a local read','Successful\nlocal read','Difference between\nthe two effects']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#153337',
                    'svg.fonttype':'none','svg.hashsalt':'warehouse-e13','pdf.fonttype':42})
fig=plt.figure(figsize=(9.1,4.65),facecolor='white')
ax=fig.add_axes([.244,.215,.457,.57])
colors=['#056c60','#934317']
lo,hi=-4,12
ax.set(xlim=(lo,hi),ylim=(-.5,2.5))
ax.set_axisbelow(True)
ax.set_xticks(range(lo,hi+1,2))
ax.grid(axis='x',color='#d8e4e2',lw=.7)
ax.axvspan(-2,2,ymin=1/3,ymax=2/3,color='#dbeee7',alpha=.8,zorder=-2)
ax.axvline(0,color='#405156',lw=1.2)
ax.set_yticks([2,1,0],labels)
ax.tick_params(length=0,pad=9,colors='#294449')
for line in ax.spines.values():line.set_visible(False)
for y in [.5,1.5]:
    ax.axhline(y,color='#e2eae7',lw=.8)
for i,k in enumerate(keys):
    v=r['effects'][k]
    for j,(m,a,b) in enumerate([(v['estimate'],v['lo'],v['hi']),g['P-M_simultaneous'][k]]):
        assert lo<a<=m<=b<hi
        y=2-i+(.157 if j==0 else -.157)
        ax.errorbar(m,y,xerr=[[m-a],[b-m]],color=colors[j],marker=['o','s'][j],
                    markersize=6.4,capsize=4,lw=2,capthick=1.6)
        ax.text(hi+.85,y,f'{m:+.2f}   [{a:+.2f}, {b:+.2f}]'.replace('-','−'),
                color=colors[j],fontsize=10.3,va='center',fontvariant='normal')
fig.text(.025,.907,'How much did private reports change on-time service?',weight='bold',fontsize=15.4)
legend=[Line2D([0],[0],marker=m,ls='',color=c,markersize=7) for m,c in zip('os',colors)]
fig.legend(legend,['RAWSim-O · station pick by 120 s','Adapted graphs · arrival by 55 s'],
           loc='center left',bbox_to_anchor=(.006,.842),ncol=2,frameon=False,fontsize=10.1,handletextpad=.25)
fig.text(.025,.087,'Local-priority receiver minus masking in percentage points. The shaded band marks the ±2-point local margin.',fontsize=9.3)
fig.text(.025,.038,'Intervals are simultaneous at 95% within each study. The two clocks start at release. The estimates are separate.',fontsize=9.3)
fig.savefig(H/'effects.svg',metadata={'Date':None})
fig.savefig(H/'effects.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
