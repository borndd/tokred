"""Turns results/raw/*.csv into tables, figures and paper/generated/numbers.tex."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

COLORS = {"none": "#7f7f7f", "tome": "#d62728", "prune": "#ff7f0e", "avgpool": "#8c8c8c",
          "haar": "#9467bd", "db2": "#1f77b4"}
NUM = {}


def macro(name, value, fmt="{}"):
    assert name.isalpha(), name
    NUM[name] = fmt.format(value).replace("%", r"\%").replace("_", r"\_")


def tex_table(path, caption, label, header, rows, align, wide=False):
    env = "table*" if wide else "table"   # wide tables span both IEEE columns
    lines = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", rf"\begin{{tabular}}{{{align}}}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += ["{}" + " & ".join(map(str, r)) + r" \\" for r in rows]   # {} stops \\ reading a leading [ as an option
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    for d in (config.TAB, config.PAPER_GEN):
        d.mkdir(parents=True, exist_ok=True)
        (d / path).write_text("\n".join(lines) + "\n")


def save(fig, name):
    for d in (config.FIG, config.PAPER_GEN):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(config.FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def split(cfg):
    if cfg == "none":
        return "none", 196, -1
    r, k, d = cfg.split("_")
    return r, int(k[1:]), int(d[1:])


def boot_ci(diff, n_boot, seed=config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyze(n_boot=2000, quick=False):
    acc = pd.read_csv(config.RAW / "accuracy.csv")
    acc[["reducer", "keep", "depth"]] = acc["config"].apply(lambda c: pd.Series(split(c)))
    try:
        depth = json.load(open(config.RAW / "tuning_choice.json"))["primary_depth"]
    except FileNotFoundError:
        depth = config.DEPTHS[0]
    env = json.load(open(config.RAW / "environment.json"))
    pi = np.load(config.RAW / "per_image_correct.npz")
    macro("BenchMode", "quick" if quick else "full")
    macro("PrimaryDepth", depth)
    macro("NImages", env["n_images"])
    macro("NSeverities", len(env["severities"]))
    macro("NConditions", len(config.CORRUPTIONS) * len(env["severities"]))
    macro("NBoot", n_boot)

    clean = acc[acc.corruption == "clean"].set_index("config")
    corr = acc[acc.corruption != "clean"]
    mca = corr.groupby("config")["acc10"].mean()
    grp = corr.groupby(["config", "group"])["acc10"].mean().unstack()
    macro("CleanFull", 100 * clean.loc["none", "acc10"], "{:.1f}")
    macro("McaFull", 100 * mca["none"], "{:.1f}")

    # ---- Table: main results at the primary depth ----
    from .flops import model_gmacs
    rows = [["No reduction", "--", f"{model_gmacs():.2f}", f"{100*clean.loc['none','acc10']:.1f}",
             f"{100*mca['none']:.1f}", f"{100*mca['none']/clean.loc['none','acc10']:.1f}"] +
            [f"{100*grp.loc['none', g]:.1f}" for g in config.GROUPS]]
    for keep in config.KEEP:
        for r in config.REDUCERS:
            k = f"{r}_k{keep}_d{depth}"
            best = {g: grp.loc[[f"{x}_k{keep}_d{depth}" for x in config.REDUCERS], g].max() for g in config.GROUPS}
            cells = []
            for g in config.GROUPS:
                v = f"{100*grp.loc[k, g]:.1f}"
                cells.append(rf"\textbf{{{v}}}" if np.isclose(grp.loc[k, g], best[g]) else v)
            rows.append([config.REDUCER_LABELS[r].split(" (")[0], str(keep), f"{model_gmacs(r, keep, depth):.2f}",
                         f"{100*clean.loc[k,'acc10']:.1f}", f"{100*mca[k]:.1f}",
                         f"{100*mca[k]/clean.loc[k,'acc10']:.1f}"] + cells)
    tex_table("tab_main.tex",
              f"Top-1 accuracy (\\%, 10-class) at insertion depth {depth}. mCA: mean over "
              f"{len(config.CORRUPTIONS)} corruptions $\\times$ {len(env['severities'])} severities; "
              "Ret.: mCA / clean. Bold: best reducer per budget and group.",
              "tab:main", ["Method", "Kept", "GMACs", "Clean", "mCA", "Ret.", "Noise", "Blur", "Weath.", "Digital"],
              rows, "lrrrrrrrrr", wide=True)

    # ---- paired bootstrap: db2 - tome and db2 - avgpool, per group and budget ----
    def per_image_group(cfg, group):
        mats = [pi[f"{c}|{s}|{cfg}"] for c in config.GROUPS[group] for s in env["severities"]]
        return np.mean(mats, axis=0)
    drows, deltas = [], {}
    for keep in config.KEEP:
        for other in ["tome", "prune", "avgpool"]:
            for g in config.GROUPS:
                a = per_image_group(f"db2_k{keep}_d{depth}", g)
                b = per_image_group(f"{other}_k{keep}_d{depth}", g)
                m, lo, hi = boot_ci(100 * (a - b), n_boot)
                deltas[(keep, other, g)] = (m, lo, hi)
            drows.append([f"db2 $-$ {other}", str(keep)] +
                         [f"{deltas[(keep, other, g)][0]:+.1f} [{deltas[(keep, other, g)][1]:+.1f}, {deltas[(keep, other, g)][2]:+.1f}]"
                          for g in config.GROUPS])
    tex_table("tab_delta.tex",
              f"Accuracy difference (percentage points) with 95\\% paired bootstrap CI over images "
              f"({n_boot} resamples); positive = Daubechies-2 better. Depth {depth}.",
              "tab:delta", ["Comparison", "Kept", "Noise", "Blur", "Weather", "Digital"], drows, "llcccc", wide=True)
    for keep, tag in [(49, "Seventyfive"), (98, "Fifty")]:
        for g in config.GROUPS:
            m, lo, hi = deltas[(keep, "tome", g)]
            G = g.capitalize()
            macro(f"DeltaTome{G}{tag}", m, "{:+.1f}")
            macro(f"DeltaTome{G}{tag}Lo", lo, "{:+.1f}")
            macro(f"DeltaTome{G}{tag}Hi", hi, "{:+.1f}")
            m2, lo2, hi2 = deltas[(keep, "avgpool", g)]
            macro(f"DeltaPool{G}{tag}", m2, "{:+.1f}")
            macro(f"DeltaPool{G}{tag}Lo", lo2, "{:+.1f}")
            macro(f"DeltaPool{G}{tag}Hi", hi2, "{:+.1f}")
        for r in config.REDUCERS:
            k = f"{r}_k{keep}_d{depth}"
            R = {"tome": "Tome", "prune": "Prune", "avgpool": "Pool", "haar": "Haar", "db2": "Dbtwo"}[r]
            macro(f"Mca{R}{tag}", 100 * mca[k], "{:.1f}")
            macro(f"Clean{R}{tag}", 100 * clean.loc[k, "acc10"], "{:.1f}")
            macro(f"Noise{R}{tag}", 100 * grp.loc[k, "noise"], "{:.1f}")
    # Haar vs avgpool: identical by construction (sanity check)
    hp = np.mean([np.mean(pi[f"{c}|{s}|haar_k49_d{depth}"] == pi[f"{c}|{s}|avgpool_k49_d{depth}"])
                  for c in config.CORRUPTIONS for s in env["severities"]])
    macro("HaarPoolAgree", 100 * hp, "{:.1f}")

    # ---- Fig 1: group accuracy, 75 % reduction ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, keep in zip(axes, config.KEEP[::-1]):
        groups = list(config.GROUPS)
        w = 0.15
        for j, r in enumerate(config.REDUCERS):
            vals = [100 * grp.loc[f"{r}_k{keep}_d{depth}", g] for g in groups]
            ax.bar(np.arange(len(groups)) + (j - 2) * w, vals, w, label=config.REDUCER_LABELS[r], color=COLORS[r])
        ax.plot(np.arange(len(groups)), [100 * grp.loc["none", g] for g in groups], "k_", ms=18, mew=2, label="No reduction")
        ax.set_xticks(range(len(groups)), [g.capitalize() for g in groups])
        ax.set_title(f"{196-keep} of 196 tokens removed ({100*(196-keep)//196}%)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[1].legend(fontsize=6.5, loc="lower right", ncol=2)
    save(fig, "fig_groups")

    # ---- Fig 2: accuracy vs severity (noise, fog/contrast) ----
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    for ax, (title, cs) in zip(axes, [("Noise", config.GROUPS["noise"]), ("Blur", config.GROUPS["blur"]), ("Fog + contrast", ["fog", "contrast"])]):
        for r in ["none"] + config.REDUCERS:
            k = "none" if r == "none" else f"{r}_k49_d{depth}"
            sub = corr[(corr.config == k) & corr.corruption.isin(cs)].groupby("severity")["acc10"].mean()
            ax.plot(sub.index, 100 * sub.values, "o-", ms=3, color=COLORS[r], label=config.REDUCER_LABELS[r], lw=1.2,
                    ls="--" if r == "none" else "-")
        ax.set_title(title, fontsize=9); ax.set_xlabel("Severity"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Top-1 (%)"); axes[2].legend(fontsize=6, loc="lower left")
    save(fig, "fig_severity")

    # ---- Fig 3: per-corruption difference db2 - ToMe (75 %) with CI ----
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    vals, los, his = [], [], []
    for c in config.CORRUPTIONS:
        a = np.mean([pi[f"{c}|{s}|db2_k49_d{depth}"] for s in env["severities"]], axis=0)
        b = np.mean([pi[f"{c}|{s}|tome_k49_d{depth}"] for s in env["severities"]], axis=0)
        m, lo, hi = boot_ci(100 * (a - b), n_boot)
        vals.append(m); los.append(m - lo); his.append(hi - m)
    cols = [COLORS["db2"] if v > 0 else COLORS["tome"] for v in vals]
    ax.bar(range(len(vals)), vals, yerr=[los, his], color=cols, capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(vals)), [c.replace("_", " ") for c in config.CORRUPTIONS], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("db2 $-$ ToMe (pp)"); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_delta")

    # ---- Fig 4: feature stability (cosine to clean [CLS]) ----
    cos = corr.groupby(["config", "group"])["cos"].mean().unstack()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    groups = list(config.GROUPS)
    for j, r in enumerate(config.REDUCERS):
        ax.bar(np.arange(len(groups)) + (j - 2) * 0.15, [cos.loc[f"{r}_k49_d{depth}", g] for g in groups], 0.15,
               color=COLORS[r], label=config.REDUCER_LABELS[r])
    ax.set_xticks(range(len(groups)), [g.capitalize() for g in groups]); ax.set_ylabel("cos(clean, corrupted)")
    lo_ = np.nanmin(cos.values); ax.set_ylim(max(0, lo_ - 0.05), 1); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig_stability")
    macro("CosNoiseDbtwo", cos.loc[f"db2_k49_d{depth}", "noise"], "{:.3f}")
    macro("CosNoiseTome", cos.loc[f"tome_k49_d{depth}", "noise"], "{:.3f}")

    # ---- speed / efficiency ----
    sp_path = config.RAW / "speed.csv"
    if sp_path.exists():
        sp = pd.read_csv(sp_path).set_index("config")
        base = sp.loc["none", "img_per_s"]
        srows = [[config.REDUCER_LABELS[split(k)[0]].split(" (")[0], split(k)[1] if k != "none" else 196,
                  split(k)[2] if k != "none" else "--", f"{sp.loc[k,'gmacs']:.2f}", f"{sp.loc[k,'img_per_s']:.0f}",
                  f"{sp.loc[k,'img_per_s']/base:.2f}$\\times$"] for k in sp.index if k == "none" or split(k)[2] == depth]
        tex_table("tab_speed.tex", f"Cost and measured throughput (batch 64) on {env['device']}.", "tab:speed",
                  ["Method", "Kept", "Depth", "GMACs", "img/s", "Speed-up"], srows, "lrrrrr")
        macro("SpeedupDbtwoSeventyfive", sp.loc[f"db2_k49_d{depth}", "img_per_s"] / base, "{:.2f}")
        macro("SpeedupTomeSeventyfive", sp.loc[f"tome_k49_d{depth}", "img_per_s"] / base, "{:.2f}")
        macro("GmacsSeventyfive", sp.loc[f"db2_k49_d{depth}", "gmacs"], "{:.2f}")
        macro("GmacsFull", sp.loc["none", "gmacs"], "{:.2f}")

    # ---- mechanism ----
    mp = config.RAW / "mechanism.csv"
    if mp.exists():
        mech = pd.read_csv(mp)
        m = mech[mech.depth == depth].set_index(["corruption", "severity"])["hf_mean"]
        macro("HfClean", m[("clean", 0)], "{:.2f}")
        macro("HfNoise", m[("gaussian_noise", 5)], "{:.2f}")
        macro("HfFog", m[("fog", 5)], "{:.2f}")
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        labels = [f"{c.replace('gaussian_noise','noise')} {s}" if c != "clean" else "clean" for c, s in m.index]
        ax.bar(range(len(m)), m.values, color=["#7f7f7f", "#1f77b4", "#1f77b4", "#2ca02c", "#2ca02c"][:len(m)])
        ax.set_xticks(range(len(m)), labels, fontsize=7); ax.set_ylabel("High-freq. energy share")
        ax.grid(axis="y", alpha=0.3)
        save(fig, "fig_mechanism")

    # ---- environment table ----
    erows = [["GPU / device", env["device"]], ["CPU", env["cpu"]], ["OS", env["os"]],
             ["Python / PyTorch / timm", f"{env['python']} / {env['torch']} / {env['timm']}"],
             ["CUDA", env["cuda"]], ["Model", config.MODEL_NAME],
             ["Test images", f"{env['n_images']} (Imagenette val, class-balanced)"],
             ["Severities", ", ".join(map(str, env["severities"]))], ["Seed", str(config.SEED)]]
    erows = [[a, str(b).replace("_", r"\_")] for a, b in erows]
    tex_table("tab_env.tex", "Test environment.", "tab:env", ["Item", "Value"], erows, "lp{0.62\\linewidth}")

    try:
        counts = failure_examples()
        macro("DwtOnlyCorrect", counts["a"]); macro("TomeOnlyCorrect", counts["b"])
    except Exception as e:                       # figure is optional
        print("failure examples skipped:", e)

    lines = ["% AUTO-GENERATED by run.py analyze -- do not edit"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    config.PAPER_GEN.mkdir(parents=True, exist_ok=True)
    (config.PAPER_GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    (config.TAB / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"analysis written to {config.PAPER_GEN}")


def failure_examples(n=6):
    """Images (gaussian noise, severity 5, 75 % reduction) that one method gets right and
    the other wrong: input for the failure-case discussion."""
    from .data import center_crop, import_corrupt, _seed
    corrupt = import_corrupt()
    depth = json.load(open(config.RAW / "tuning_choice.json"))["primary_depth"] if (config.RAW / "tuning_choice.json").exists() else config.DEPTHS[0]
    pi = np.load(config.RAW / "per_image_correct.npz")
    items = json.load(open(config.RAW / "subset.json"))
    env = json.load(open(config.RAW / "environment.json"))
    s = max(env["severities"])
    a, b = pi[f"gaussian_noise|{s}|db2_k49_d{depth}"], pi[f"gaussian_noise|{s}|tome_k49_d{depth}"]
    sets = {"DWT right, ToMe wrong": np.where(a & ~b)[0][:n], "ToMe right, DWT wrong": np.where(~a & b)[0][:n]}
    fig, axes = plt.subplots(2, n, figsize=(1.2 * n, 2.8))
    for row, (title, idx) in enumerate(sets.items()):
        for j in range(n):
            ax = axes[row, j]; ax.axis("off")
            if j < len(idx):
                path = items[idx[j]][0]
                img = center_crop(path)
                np.random.seed(_seed(path, "gaussian_noise", s))
                ax.imshow(np.clip(corrupt(img, corruption_name="gaussian_noise", severity=s), 0, 255).astype(np.uint8))
        axes[row, 0].set_title(title, fontsize=7, loc="left")
    save(fig, "fig_failures")
    macro_counts = {k: len(np.where(v)[0]) for k, v in {"a": a & ~b, "b": ~a & b}.items()}
    return macro_counts
