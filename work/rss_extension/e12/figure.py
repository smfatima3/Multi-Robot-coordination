"""Create a vector figure from the saved primary intervals without plotting dependencies."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for k,folder in enumerate((root,root/'graph')):
    d=json.loads((folder/'results.json').read_bytes())['simultaneous']
    for label in ('peer','local','interaction'):
        rows.append((label,k,d[label]))
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 495" width="1080" height="495" role="img" aria-labelledby="title desc">',
     '<title id="title">Deadline effects of private reports by information state</title>',
     '<desc id="desc">Peer opportunity benefits were positive on both simulators. Neither local interval fit within the two-point margin.</desc>',
     '<rect width="1080" height="495" fill="white"/>']
def label(x,y,t,size=18,color='#19353d',weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
def line(x,y,v,w,color,width):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{v}" y2="{w}" stroke="{color}" stroke-width="{width}"/>')
def pos(d):return round(442+d*31,2)
label(24,36,'On-time service with private reports versus masking',26,weight=700)
label(24,67,'Percentage-point effects with simultaneous 95% intervals within each study',19)
label(24,106,'Information at release',16,weight=700)
label(815,106,'Estimate [95% interval]',16,weight=700)
svg.append(f'<rect x="{pos(-2)}" y="217" width="124" height="79" fill="#e4f3ee"/>')
for q in range(-6,13,2):
    color='#53686c' if q==0 else '#dbe3e5'
    line(pos(q),121,pos(q),399,color,2 if q==0 else 1)
    label(pos(q),422,str(q).replace('-','−'),16,anchor='middle')
for i,name in enumerate(['Peer opportunity only','Local read available','Peer minus local']):
    y=149+97*i
    label(24,y+16,name,18,weight=700)
    line(22,y-29,1052,y-29,'#d6e2e3',1)
    for k,col in enumerate(('#126c61','#865123')):
        a,b,c=rows[k*3+i][2]
        yy=y+30*k
        line(pos(b),yy,pos(c),yy,col,3)
        for end in (b,c):line(pos(end),yy-6,pos(end),yy+6,col,2)
        if k==0:svg.append(f'<circle cx="{pos(a)}" cy="{yy}" r="6.5" fill="{col}"/>')
        else:svg.append(f'<rect x="{pos(a)-6}" y="{yy-6}" width="12" height="12" fill="{col}"/>')
        label(815,yy+6,f'{a:+.2f} [{b:+.2f}, {c:+.2f}]'.replace('-','−'),18,col)
label(24,454,'●  RAWSim-O station service',17,'#126c61',700)
label(322,454,'■  Adapted Lay2Graph-MAPD sink arrival',17,'#865123',700)
label(24,481,'Shading marks the ±2 point equivalence region for the local-read group. Each study weights its layouts equally.',16)
(root/'effects.svg').write_bytes(('\n'.join(svg+['</svg>'])+'\n').encode())
