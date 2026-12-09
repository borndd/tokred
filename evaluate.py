"""Experiments. Every result is written to results/raw/ so the paper is built from files."""
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .data import CorruptedImages, build_subset
from .flops import model_gmacs
from .model import forward_reduced, load_model

SUBSET_IDX = torch.tensor(sorted(config.IMAGENETTE_CLASSES.values()))
LABEL_TO_SUB = {v: i for i, v in enumerate(SUBSET_IDX.tolist())}


def all_configs(depths=config.DEPTHS):
    cfgs = [("none", 196, -1)]
    for depth in depths:
        for keep in config.KEEP:
            for r in config.REDUCERS:
                cfgs.append((r, keep, depth))
    return cfgs


def cfg_id(c):
    r, keep, depth = c
    return "none" if r == "none" else f"{r}_k{keep}_d{depth}"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment():
    dev = device()
    env = {
        "python": platform.python_version(), "os": platform.platform(),
        "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU only",
        "cuda": torch.version.cuda if dev.type == "cuda" else "-",
    }
    import timm
    env["timm"] = timm.__version__
    return env


def _run_condition(model, items, corruption, severity, cfgs, bs, workers, clean_feat=None):
    """Evaluate every configuration on the SAME corrupted images. Returns dict of arrays."""
    dev = device()
    loader = DataLoader(CorruptedImages(items, corruption, severity), batch_size=bs,
                        num_workers=workers, pin_memory=dev.type == "cuda")
    n = len(items)
    out = {cfg_id(c): {"c10": np.zeros(n, bool), "c1k": np.zeros(n, bool),
                       "cos": np.zeros(n, np.float32)} for c in cfgs}
    feats = {cfg_id(c): torch.zeros(n, 384) for c in cfgs} if clean_feat is None else None
    for x, y, idx in tqdm(loader, desc=f"{corruption}-{severity}", leave=False):
        x = x.to(dev, non_blocking=True)
        ni = idx.numpy()
        y_sub = torch.tensor([LABEL_TO_SUB[int(v)] for v in y])
        for c in cfgs:
            k = cfg_id(c)
            logits, feat, _ = forward_reduced(model, x, *c)
            logits, feat = logits.float().cpu(), feat.float().cpu()
            out[k]["c10"][ni] = (logits[:, SUBSET_IDX].argmax(1) == y_sub).numpy()
            out[k]["c1k"][ni] = (logits.argmax(1) == y).numpy()
            if clean_feat is None:
                feats[k][idx] = feat
            else:
                out[k]["cos"][ni] = torch.nn.functional.cosine_similarity(feat, clean_feat[k][idx], dim=1).numpy()
    return out, feats


def run_main(settings, log=print):
    """Clean + 15 corruptions x severities, all 21 configurations."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.SEED)
    dev = device()
    model = load_model(dev)
    items = build_subset(settings["n_images"])
    cfgs = all_configs()
    bs, wk = settings["batch_size"], settings["workers"]
    (config.RAW / "environment.json").write_text(json.dumps({**environment(), **settings}, indent=2))

    rows, per_image = [], {}
    done = set()
    pz, pc = config.RAW / "per_image_partial.npz", config.RAW / "accuracy.csv"
    if pz.exists() and pc.exists():
        per_image = dict(np.load(pz))
        rows = [r for r in pd.read_csv(pc).to_dict("records") if r["corruption"] != "clean"]
        done = {(r["corruption"], int(r["severity"])) for r in rows}
        print(f"resuming: {len(done)} conditions already done")
    clean, clean_feat = _run_condition(model, items, "clean", 0, cfgs, bs, wk)
    for k, v in clean.items():
        per_image[f"clean|0|{k}"] = v["c10"]
        rows.append(dict(corruption="clean", group="clean", severity=0, config=k,
                         acc10=v["c10"].mean(), acc1k=v["c1k"].mean(), cos=1.0))
    conds = [(g, c, s) for g, cs in config.GROUPS.items() for c in cs for s in settings["severities"]]
    t0 = time.time()
    for j, (g, c, s) in enumerate(conds, 1):
        if (c, s) in done:
            continue
        res, _ = _run_condition(model, items, c, s, cfgs, bs, wk, clean_feat)
        for k, v in res.items():
            per_image[f"{c}|{s}|{k}"] = v["c10"]
            rows.append(dict(corruption=c, group=g, severity=s, config=k,
                             acc10=v["c10"].mean(), acc1k=v["c1k"].mean(), cos=float(v["cos"].mean())))
        log(f"[{j}/{len(conds)}] {c} s{s} done ({(time.time()-t0)/60:.1f} min)")
        np.savez_compressed(pz, **per_image)
        pd.DataFrame(rows).to_csv(config.RAW / "accuracy.csv", index=False)   # save as we go
    np.savez_compressed(config.RAW / "per_image_correct.npz", **per_image)
    json.dump(items, open(config.RAW / "subset.json", "w"))
    return pd.DataFrame(rows)


def run_tuning(settings, log=print):
    """Pick the insertion depth on the 4 held-out ImageNet-C corruptions (severity 3).
    The same depth is used for every reducer, so the choice cannot favour one method."""
    dev = device()
    model = load_model(dev)
    items = build_subset(min(settings["n_images"], 300), seed=config.SEED + 1)
    cfgs = [c for c in all_configs() if c[0] != "none"]
    rows = []
    for c in config.TUNING_CORRUPTIONS:
        res, _ = _run_condition(model, items, c, 3, cfgs, settings["batch_size"], settings["workers"], clean_feat={cfg_id(x): torch.zeros(len(items), 384) for x in cfgs})
        for k, v in res.items():
            r, keep, depth = k.split("_")
            rows.append(dict(corruption=c, config=k, reducer=r, keep=int(keep[1:]), depth=int(depth[1:]), acc10=v["c10"].mean()))
        log(f"tuning: {c} done")
    df = pd.DataFrame(rows)
    df.to_csv(config.RAW / "tuning.csv", index=False)
    best = df.groupby("depth")["acc10"].mean().idxmax()
    json.dump({"primary_depth": int(best)}, open(config.RAW / "tuning_choice.json", "w"))
    log(f"primary insertion depth chosen on held-out corruptions: {best}")
    return int(best)


def run_speed(log=print, iters=30, bs=64):
    """Measured throughput (images/s) of every configuration on this machine."""
    dev = device()
    model = load_model(dev)
    x = torch.randn(bs, 3, 224, 224, device=dev)
    rows = []
    for c in all_configs():
        for _ in range(5):
            forward_reduced(model, x, *c)
        times = []
        for _ in range(iters):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            forward_reduced(model, x, *c)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        t = np.array(times)
        rows.append(dict(config=cfg_id(c), reducer=c[0], keep=c[1], depth=c[2],
                         gmacs=model_gmacs(*c), img_per_s=bs / t.mean(), img_per_s_sd=float(np.std(bs / t))))
        log(f"speed {cfg_id(c)}: {bs / t.mean():.0f} img/s")
    df = pd.DataFrame(rows)
    df.to_csv(config.RAW / "speed.csv", index=False)
    return df


def run_mechanism(settings, log=print):
    """Diagnostic: high-frequency energy of the token grid at each insertion depth, for
    clean images, a noise corruption and a low-frequency corruption (fog)."""
    dev = device()
    model = load_model(dev)
    items = build_subset(min(settings["n_images"], 200), seed=config.SEED + 2)
    rows = []
    for corr, sev in [("clean", 0), ("gaussian_noise", 3), ("gaussian_noise", 5), ("fog", 3), ("fog", 5)]:
        loader = DataLoader(CorruptedImages(items, corr, sev), batch_size=settings["batch_size"], num_workers=settings["workers"])
        for depth in config.DEPTHS:
            vals = []
            for x, _, _ in loader:
                _, _, hf = forward_reduced(model, x.to(dev), "none", 196, depth, want_hf=True)
                vals.append(hf.cpu())
            v = torch.cat(vals).numpy()
            rows.append(dict(corruption=corr, severity=sev, depth=depth, hf_mean=v.mean(), hf_sd=v.std()))
        log(f"mechanism: {corr} s{sev} done")
    df = pd.DataFrame(rows)
    df.to_csv(config.RAW / "mechanism.csv", index=False)
    return df
