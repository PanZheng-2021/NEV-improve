"""Portable paths and compatibility constants for the frozen runtime."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data'
V=[f'v{i:03}' for i in range(1,106)]
OBJECTIVES=['gini','invar','outvar','prc','outsent','insent','prcsent']
OBJECTIVE_WEIGHTS=[0,0,0,40,100,20,100]
def load_inputs(*args,**kwargs):
    raise RuntimeError('Use pipeline.load_training_inputs or python run.py train; legacy database export is not included.')
