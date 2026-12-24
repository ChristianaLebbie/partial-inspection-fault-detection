"""Run the 20 development comparisons serially on Windows."""
import ctypes,sys,subprocess,time,msvcrt,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
logs=Path('results/logs')
logs.mkdir(exist_ok=True)
lock=(logs/'exp63_controls.lock').open('a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def memory():
    m=(ctypes.c_ulonglong*8)()
    m[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    return m[2]//1048576,m[4]//1048576
for seed in range(6300,6310):
    for schedule in ['random','rotating']:
        stem=f'exp63_{schedule}_{seed}_controls'
        dest=Path('results')/(stem+'.csv')
        if dest.exists():continue
        while not Path(str(dest).replace('_controls.csv','.csv')).exists():time.sleep(10)
        while min(memory())<2048:
            print('Waiting',stem,memory(),flush=True)
            time.sleep(20)
        print('Starting',stem,memory(),flush=True)
        with (logs/(stem+'.log')).open('w') as log:
            job=subprocess.Popen([sys.executable,'experiments/exp63_controls.py',schedule,str(seed)],
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.IDLE_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
            while job.poll() is None:
                if min(memory())<1024:
                    job.kill()
                    job.wait()
                    raise RuntimeError('Memory reserve reached')
                time.sleep(1)
            if job.returncode or not dest.exists():raise RuntimeError('Check '+stem+'.log')
        print('Completed',stem,memory(),flush=True)
