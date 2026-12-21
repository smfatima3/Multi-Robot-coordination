"""Create a disposable .NET 10 build from the exact upstream revision.
Run python build.py <new-or-previous-build-directory>. Requires the .NET 10 SDK,
or an isolated Windows dotnet runtime in rt/ and Roslyn in csc/.
"""
import hashlib,io,json,os,shutil,subprocess,sys,tarfile,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent
PIN='3f056ba7ea418c119afcc315cd5d476a66a7a396'
TAG='v1.0.14'
LIBS=('RAWSimO.Core','RAWSimO.MultiAgentPathFinding','RAWSimO.Toolbox')
def patch(raw,old,new):
    if raw.count(old)!=1: raise ValueError('Upstream code changed')
    return raw.replace(old,new)

def build(d):
    d=d.resolve()
    d.mkdir(parents=True,exist_ok=True)
    if not (d/'RAWSimO.Core/InstanceCore.cs').exists():
        url='https://codeload.github.com/merschformann/RAWSim-O/tar.gz/'+PIN
        with urllib.request.urlopen(url,timeout=200) as resp:
            archive=resp.read()
        with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as f:
            for m in f:
                if not m.isfile(): continue
                path=m.name.partition('/')[2]
                if (path.partition('/')[0] in LIBS and path.endswith('.cs')) or path.startswith("LICENSE"):
                    dest=d/path
                    assert dest.resolve().is_relative_to(d)
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_bytes(f.extractfile(m).read())
    files=sorted(p for k in LIBS for p in (d/k).rglob('*.cs') if not set(('obj','bin')).intersection(p.relative_to(d).parts))
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    upstream={p.relative_to(d).as_posix():sha(p) for p in files}
    upstream_digest=hashlib.sha256(json.dumps(upstream,sort_keys=True).encode()).hexdigest()
    print('Upstream',len(files),upstream_digest)
    known=HERE/'upstream.sha256'
    if known.exists(): assert known.read_text().strip()==upstream_digest
    else:known.write_text(upstream_digest+'\n')
    srcs=[]
    for p in files:
        if p.name not in ('Controller.cs','BotNormal.cs'):
            srcs.append(p)
            continue
        txt=p.read_text(encoding="utf-8-sig")
        if p.name=='Controller.cs':
            txt=patch(txt,'BotManager = new BalancedBotManager(instance);',
                'BotManager = global::Trial.Stock ? new BalancedBotManager(instance) : new global::Assignments(instance);')
        else:
            # Insert a native unladen move only when the first selected address differs.
            pos='var podWaypoint = extractTask.ReservedPod.Waypoint;'
            left,right=txt.split(pos)
            needle='_appendMoveStates(CurrentWaypoint, podWaypoint);'
            right=right.replace(needle,'''var first = global::Trial.Visit(this, extractTask, podWaypoint);
                            if (first != CurrentWaypoint) _appendMoveStates(CurrentWaypoint, first);
                            if (first != podWaypoint) _appendMoveStates(first, podWaypoint);''',1)
            assert 'Trial.Visit' in right
            txt=left+pos+right
            txt=patch(txt,'bot.CurrentWaypoint.StatReachedDestination(bot);',
                '{ bot.CurrentWaypoint.StatReachedDestination(bot); global::Trial.Reached(bot); }')
        q=d/p.name
        q.write_text(txt,encoding='utf-8')
        srcs.append(q)
    srcs.append(HERE/'Trial.cs')
    local=d/'rt/dotnet.exe'
    exe=str(local) if local.exists() else shutil.which('dotnet')
    if not exe: raise SystemExit("Install the .NET 10 SDK")
    if local.exists():
        compiler=d/'csc/csc.dll'
        lib=next((d/'rt/shared/Microsoft.NETCore.App').glob("10.*"))
    else:
        options=subprocess.check_output([exe,'--list-sdks'],text=True).splitlines()
        v,loc=[s.split(' [',1) for s in options if s.startswith('10.')][-1]
        sdk=Path(loc.rstrip(']'))
        compiler=sdk/v/'Roslyn/bincore/csc.dll'
        lib=sorted((sdk.parent/'shared/Microsoft.NETCore.App').glob('10.*'))[-1]
    config={'runtimeOptions':dict(tfm='net10.0',framework=dict(name='Microsoft.NETCore.App',version='10.0.0'))}
    (d/'Trial.runtimeconfig.json').write_text(json.dumps(config))
    refs=[p for p in sorted(lib.glob('*.dll')) if p.name.startswith(('System.','Microsoft.')) and '.Native' not in p.name or p.name in ('netstandard.dll','mscorlib.dll','System.dll')]
    args=['-nologo','-target:exe','-out:Trial.dll','-optimize+','-main:Trial','-warn:0','-nostdlib+']
    args+=['-r:"'+str(p)+'"' for p in refs]+['"'+str(p)+'"' for p in srcs]
    (d/'files.rsp').write_text('\n'.join(args),encoding="utf-8")
    subprocess.run([exe,str(compiler),'@files.rsp'],cwd=d,check=True)
    (d/'build.json').write_text(json.dumps(dict(source=sha(HERE/'Trial.cs'),builder=sha(HERE/'build.py'),upstream=upstream_digest,
           runtime=lib.name,compiler=subprocess.check_output([exe,str(compiler),'-version'],text=True).strip())))
    print('Built',d/'Trial.dll')
if __name__=='__main__':
    build(Path(sys.argv[1]))
