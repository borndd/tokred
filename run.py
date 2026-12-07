"""One entry point for everything.

    python run.py test               # unit tests (no GPU or data needed)
    python run.py prepare            # download Imagenette (~340 MB) and the DeiT-S weights
    python run.py all                # tuning + main experiment + speed + mechanism + analysis
    python run.py all --quick        # 2-5 minute smoke test, NOT for the paper
    python run.py analyze            # rebuild tables/figures/numbers from results/raw
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["test", "prepare", "tune", "main", "speed", "mechanism", "analyze", "all"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--images", type=int, help="override number of test images")
    p.add_argument("--workers", type=int, help="override data-loader workers")
    a = p.parse_args()

    if a.command == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"]))

    from tokred import config
    settings = dict(config.QUICK if a.quick else config.FULL)
    if a.images:
        settings["n_images"] = a.images
    if a.workers is not None:
        settings["workers"] = a.workers
    config.RAW.mkdir(parents=True, exist_ok=True)

    if a.command == "prepare":
        from tokred.data import download_imagenette
        from tokred.evaluate import device
        from tokred.model import load_model
        print("data:", download_imagenette())
        load_model(device())
        print("model weights cached. Device:", device())
        return

    from tokred import evaluate, analyze
    t0 = time.time()
    if a.command in ("tune", "all"):
        evaluate.run_tuning(settings)
    if a.command in ("main", "all"):
        evaluate.run_main(settings)
    if a.command in ("speed", "all"):
        evaluate.run_speed(iters=10 if a.quick else 30)
    if a.command in ("mechanism", "all"):
        evaluate.run_mechanism(settings)
    if a.command in ("analyze", "all"):
        analyze.analyze(n_boot=settings["boot"], quick=a.quick)
    print(f"done in {(time.time()-t0)/60:.1f} min. Raw data: {config.RAW}  Paper inputs: {config.PAPER_GEN}")


if __name__ == "__main__":
    main()
