"""Build a portable CPU pilot from the previously verified RWARE controller."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
native = (ROOT / "work/followup/native/run_native.py").read_text().split("def action_vector(",1)[0]
old = '''            if candidates:
                target=min(candidates,key=lambda p:(manhattan(pos,p),p))
            else:'''
new = '''            target=self.dispatch.choose(self,candidates,pos,t) if candidates else None
            if target is None:'''
assert native.count(old) == 1
native = native.replace(old,new)
before = 'HERE = Path(__file__).resolve().parent\nPROTOCOL = json.loads((HERE / "protocol.json").read_text())'
assert native.count(before) == 1
native = native.replace(before,"PROTOCOL = " + repr(json.loads((HERE/"protocol.json").read_text())))
source = native + "\n" + (HERE/"pilot_logic.py").read_text()
ast.parse(source)
bootstrap = '''import importlib.metadata as md
import sys, subprocess, tempfile
from pathlib import Path
pins = {"rware":"2.0.0","gymnasium":"1.4.0","networkx":"3.5"}
for package, required in pins.items():
    try:
        installed=md.version(package)
    except md.PackageNotFoundError:
        installed=None
    if installed != required:
        subprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check",
                               *(f"{k}=={v}" for k,v in pins.items())])
        break
assert all(md.version(k)==v for k,v in pins.items())
'''
entry = '''
import os
parent=Path(os.environ.get("RSS_PILOT_PARENT","/content" if Path("/content").is_dir() else ".")).resolve()
parent.mkdir(parents=True,exist_ok=True)
folder=Path(tempfile.mkdtemp(prefix="rss-four-robot-",dir=parent))
bundle=pilot(folder)
print("Evidence archive:",bundle)
'''
def cell(kind,source):
    item=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=="code":
        item.update(execution_count=None,outputs=[])
    return item
notebook=dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3"),
              language_info=dict(name="python")),cells=[
    cell("markdown","# RSS four-robot dispatch pilot\n\nCPU. Eight development resets fit a shelf-validity scorer, then 20 new matched scenarios compare six conditions. Navigation and rack responsibilities are scripted. The private arm uses five categorical releases per sender. The last output gives the evidence archive path.\n"),
    cell("code",bootstrap+"\n"+source+"\n"+entry)])
out=ROOT/"outputs/RSS_four_robot_dispatch_pilot.ipynb"
out.write_text(json.dumps(notebook,indent=1),encoding="utf-8")
print(out)
