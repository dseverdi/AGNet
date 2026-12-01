import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pgagp, pgagp.config as cfg
import triangle, skgeom, shapely, scipy, torch
assert cfg.DATASET_PATH.exists(), cfg.DATASET_PATH
assert (cfg.DATASET_PATH / "train").exists()
print("imports ok; torch", torch.__version__, "cuda", torch.cuda.is_available(), "dataset", cfg.DATASET_PATH, "cache", cfg.CACHE)

