"""Build a two-layout extension of the frozen E12 native adapter inside scratch."""
from pathlib import Path
import sys,runpy,hashlib,json
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'e12'
def trial():
    text=(OLD/'Trial.cs').read_text(encoding='utf8')
    assert text.count('} else Check(map==0,"unknown map");')==1
    return text.replace('} else Check(map==0,"unknown map");','''} else if(map==3){
            layout.NrHorizontalAisles=12;
            layout.NrVerticalAisles=6;
        } else if(map==4){
            layout.NrHorizontalAisles=10;
            layout.NrVerticalAisles=8;
            layout.NPickStationWest=4; layout.NPickStationEast=0;
            layout.NReplenishmentStationEast=4; layout.NReplenishmentStationWest=0;
        } else Check(map==0,"unknown map");''').encode()
if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    tmp=d/'e13'
    tmp.mkdir(parents=True,exist_ok=True)
    (tmp/'Trial.cs').write_bytes(trial())
    for name,p in [('upstream.sha256',OLD/'upstream.sha256'),('build.py',ROOT/'build.py')]:
        (tmp/name).write_bytes(p.read_bytes())
    fn=runpy.run_path(str(ROOT.parent/'raw/build.py'))['build']
    fn.__globals__['HERE']=tmp
    fn(d)
    print('Adapter SHA256',hashlib.sha256(trial()).hexdigest())
