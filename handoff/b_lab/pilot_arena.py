"""Use same scene and action protocol. Only the manager factory is replaced."""
from pathlib import Path
import os,sys,runpy
sys.path.insert(0,os.environ['B_ROOT'])
from pilot_gate import Pilot
import threat
weights=Path(__file__).resolve().with_name('wolf_blend.npz')
threat.Manager=lambda v,**kw:Pilot(v,weights,**kw)
runpy.run_path(str(Path(__file__).with_name("arena.py")),run_name="__main__")
