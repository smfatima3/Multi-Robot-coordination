"""Build the E12 adapter against the same verified source and runtime as E10."""
from pathlib import Path
import runpy, sys
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    upstream=HERE.parent/'raw'/'build.py'
    fn=runpy.run_path(str(upstream))['build']
    fn.__globals__['HERE']=HERE
    fn(Path(sys.argv[1]))
