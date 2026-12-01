"""AGSol (ACM TOMS Alg. 966) label driver: exact point-guard optima with per-instance timeout.

AGSol writes <stem>.sol next to the input in the cwd, so each run gets its own temp dir. Log row (last line of the
log file): idFile polSize guards iterations initWitn finalWitn initCand finalCand ... totalTime.
"""
import os, shutil, subprocess, tempfile, time, numpy as np
from pathlib import Path
from ..config import CACHE
from ..geometry.polygon import read_pol, read_agsol_sol

AGSOL = Path(os.environ.get("AGSOL_ROOT", "/mnt/hdd/projekti/archive/AGSol/final"))
_LD = ":".join(str(AGSOL / d) for d in ("grid", "scp-solver", "polygon", "pre-solver")) + ":/usr/local/lib"
# AGSOL_BACKEND=gurobi selects the drop-in Gurobi SCP library (same class/ABI as SolverPLIGlpk) via LD_LIBRARY_PATH order
def _env(backend: str, threads: int) -> dict:
    ld = (str(AGSOL / "scp-solver-gurobi") + ":" + _LD) if backend == "gurobi" else _LD
    return dict(os.environ, LD_LIBRARY_PATH=ld, AGSOL_GRB_THREADS=str(threads))

def solve(pol_path: str, timeout_s: float = 600.0, keep_sol: Path = None, mode: str = "CHWA_POINTS", backend: str = None, threads: int = 2) -> dict:
    """Run AGSol on one polygon. Returns dict(status='ok'|'timeout'|'error', k, secs, guards (k,2) or None, log=str)."""
    pol_path = Path(pol_path); stem = pol_path.stem.replace(":", "_")
    with tempfile.TemporaryDirectory(prefix="agsol_", dir="/mnt/hdd/research/MLAG/pgagp/tmp") as td:
        td = Path(td); shutil.copy(pol_path, td / f"{stem}.pol"); log = td / "log.txt"; t0 = time.time()
        env = _env(backend or os.environ.get("AGSOL_BACKEND", "glpk"), threads)
        try:
            p = subprocess.run([str(AGSOL / "art-gallery-pg" / "artGallerySolver"), f"{stem}.pol", "log.txt", mode, "1"],
                               cwd=td, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)
            secs = time.time() - t0
        except subprocess.TimeoutExpired:
            return dict(status="timeout", k=-1, secs=timeout_s, guards=None, log="")
        sol = td / f"{stem}.sol"
        if p.returncode != 0 or not sol.exists():
            return dict(status="error", k=-1, secs=secs, guards=None, log=(p.stderr or b"")[-300:].decode(errors="replace"))
        G = read_agsol_sol(str(sol)); last = log.read_text().strip().splitlines()[-1].split() if log.exists() else []
        k_log = int(last[2]) if len(last) > 2 else len(G); t_log = float(last[-1]) if last else secs
        if keep_sol is not None:
            keep_sol.parent.mkdir(parents=True, exist_ok=True); shutil.copy(sol, keep_sol)
        return dict(status="ok", k=len(G), k_log=k_log, secs=secs, solver_secs=t_log, guards=G, log=" ".join(last))
