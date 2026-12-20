from pathlib import Path
import os, subprocess, sys, time
root = Path(__file__).resolve().parents[1]
os.chdir(root)
for h,lr,seeds in [(128,"0.003","2"),(256,"0.001","0,1,2"),(256,"0.003","0,1,2")]:
    print(time.ctime(),h,lr,seeds,flush=True)
    subprocess.run([sys.executable,"-u","experiments/exp56_scania_gru_grid.py"],env=dict(os.environ,HIDDEN=str(h),LR=lr,SEEDS=seeds,NJOBS="4"),check=True)
subprocess.run([sys.executable,"-u","experiments/exp56_compare.py"],check=True)
