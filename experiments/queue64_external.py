"""Serial low-priority external checks under a memory reserve."""
import ctypes,sys,subprocess,time,msvcrt,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
logs=Path('results/logs')
logs.mkdir(exist_ok=True)
lock=(logs/'exp64_external.lock').open('a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def memory():
    m=(ctypes.c_ulonglong*8)()
    m[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    return min(m[2],m[4])//1048576
for fd in ['FD001','FD002','FD003','FD004']:
    while memory()<2048:
        print('Waiting',memory(),flush=True)
        time.sleep(15)
    print(fd,memory(),flush=True)
    job=subprocess.Popen([sys.executable,'experiments/exp64_external.py',fd],
       creationflags=subprocess.IDLE_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    while job.poll() is None:
        if memory()<1024:
            job.kill()
            job.wait()
            raise RuntimeError('Stopped only engine worker at reserve')
        time.sleep(1)
    if job.returncode:raise RuntimeError(fd)
