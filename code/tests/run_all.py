import subprocess, sys, glob, os
here = os.path.dirname(os.path.abspath(__file__)); ok = True
for t in sorted(glob.glob(os.path.join(here, "test_*.py"))):
    r = subprocess.run([sys.executable, t], capture_output=True, text=True)
    print(("PASS " if r.returncode == 0 else "FAIL ") + os.path.basename(t)); 
    if r.returncode != 0: ok = False; print(r.stdout[-2000:], r.stderr[-2000:])
sys.exit(0 if ok else 1)

