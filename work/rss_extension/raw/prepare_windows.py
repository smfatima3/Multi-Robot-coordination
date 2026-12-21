"""Optional Windows x64 alternative to a system .NET SDK. Run only on a new directory."""
from pathlib import Path
import sys,io,urllib.request,zipfile,hashlib

RT='https://builds.dotnet.microsoft.com/dotnet/Runtime/10.0.16/dotnet-runtime-10.0.16-win-x64.zip'
CSC='https://api.nuget.org/v3-flatcontainer/microsoft.net.compilers.toolset/5.0.0/microsoft.net.compilers.toolset.5.0.0.nupkg'
RT_SHA512='49d59abed15d08c1369a9b8b4441dc472ef95a915d38c0c1090d0b2d6b5fa9e430cf4e6a410629afeab54dac4b3b0d102ebcdc07ae3930f5954dcf8fe0c30858'
CSC_SHA256='e3f0207e7a8caf2cf79ad8f276eb20b2b880b3a7bb0e8ad27b4d3183d0a81627'

def unpack(url,checksum,folder,prefix=''):
    with urllib.request.urlopen(url,timeout=180) as req:
        data=req.read()
    digest=hashlib.sha512 if len(checksum)==128 else hashlib.sha256
    if digest(data).hexdigest()!=checksum:raise ValueError('archive mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.infolist():
            if m.is_dir() or not m.filename.startswith(prefix):continue
            name=m.filename[len(prefix):]
            if prefix and '/' in name:continue
            p=folder/name
            if not p.resolve().is_relative_to(folder):raise ValueError(name)
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(z.read(m))
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=False,parents=True)
    unpack(RT,RT_SHA512,out/'rt')
    unpack(CSC,CSC_SHA256,out/'csc','tasks/netcore/bincore/')
