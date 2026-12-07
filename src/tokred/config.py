"""Central settings. Every path can be moved with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TOKRED_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("TOKRED_RESULTS", ROOT / "results"))
RAW = RESULTS / "raw"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
PAPER_GEN = ROOT / "paper" / "generated"

SEED = 42
MODEL_NAME = "deit_small_patch16_224.fb_in1k"   # timm, ImageNet-1k weights, 12 blocks, d=384
IMAGE_SIZE = 224
GRID = 14                                        # 224 / 16 patches per side

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
# Imagenette folder name (WordNet id) -> ImageNet-1k class index
IMAGENETTE_CLASSES = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888605": 701,  # parachute
}

# 15 standard ImageNet-C corruptions, grouped as in Hendrycks & Dietterich (2019)
GROUPS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog"],
    "digital": ["brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
CORRUPTIONS = [c for g in GROUPS.values() for c in g]
# 4 held-out corruptions, used ONLY to pick the insertion depth (never for the test results)
TUNING_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
SEVERITIES = [1, 2, 3, 4, 5]

# Reducers compared at exactly the same number of kept tokens (= same FLOPs)
REDUCERS = ["tome", "prune", "avgpool", "haar", "db2"]
REDUCER_LABELS = {
    "none": "No reduction (upper bound)",
    "tome": "ToMe merging",
    "prune": "[CLS]-attention pruning",
    "avgpool": "2x2 average pooling",
    "haar": "Haar DWT (LL band)",
    "db2": "Daubechies-2 DWT (LL band)",
}
KEEP = [98, 49]          # patch tokens kept: 50% and 75% reduction of 196
DEPTHS = [4, 7]          # reducer inserted before block k (0-based), out of 12

FULL = dict(n_images=1000, severities=SEVERITIES, batch_size=64, workers=8, boot=2000)
QUICK = dict(n_images=100, severities=[3], batch_size=32, workers=4, boot=200)
