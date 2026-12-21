"""Run both technical pilots with assigned treatments, stock allocation and a repeat."""
from pathlib import Path
import sys
import run as r

def main():
    b=Path(sys.argv[1]).resolve()
    results={}
    for n in r.SIZES:
        controls=[('stock',('stock',50,100))]+list(r.arms())+[('repeat',('masked',50,100))]
        rows=r.simulate(b,9981000+n,n,controls)
        assert rows.pop('repeat')==rows['l50_masked']
        stock=rows.pop('stock')
        r.check_rows(rows,n,9981000+n)
        summary=r.counts(stock)
        for k in ('repeat','dispatch','correct'):summary.pop(k)
        results[n]={'stock':summary,'paired':{k:r.counts(v) for k,v in rows.items()},'seed':9981000+n,'masked_repeat_equal':True}
        print(n,'pilot passed',summary,flush=True)
    data=r.encode(results)
    p=r.HERE/'pilots.json'
    if p.exists():assert p.read_bytes()==data
    else:p.write_bytes(data)
if __name__=='__main__':main()
