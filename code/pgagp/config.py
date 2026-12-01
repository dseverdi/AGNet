import os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
def _load_env():
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
_load_env()
DATASET_PATH = Path(os.environ.get("DATASET_PATH", ""))
CACHE = Path(os.environ.get("PGAGP_CACHE", str(REPO / "cache")))
CACHE.mkdir(parents=True, exist_ok=True)

