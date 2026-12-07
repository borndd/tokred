# Wavelet token reduction vs. token merging under image corruption

Computer Vision (4-COV-10-413) final project. Author: Diyorbek Ismoilov (ID 250487), group CS3-23, team **www**.

**Research question:** at the same computational cost, does wavelet low-pass token reduction keep more accuracy than token merging (ToMe) on corrupted images, and does the answer depend on the corruption type?

All five reducers (ToMe, [CLS] pruning, 2×2 average pooling, Haar LL, Daubechies-2 LL) are inserted once into the same pretrained DeiT-S, at the same block and with the same number of kept tokens, so they have identical MACs. No training.

## 1. Install (Windows or Linux, NVIDIA GPU)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

## 2. Run

| Step | Command | Time (laptop GPU, approx.) |
|---|---|---|
| Unit tests | `python run.py test` | < 1 min |
| Download Imagenette (~1.5 GB) | `python run.py prepare` | 2–10 min |
| Smoke test (100 images, severity 3) | `python run.py all --quick` | 5–15 min |
| **Full run** (1000 images, 5 severities) | `python run.py all` | 2–5 h, run overnight |

`all` = `tune → main → speed → mechanism → analyze`. Each step can be run alone. If you run out of memory, lower the batch size in `src/tokred/config.py`; on Windows use `--workers 0` if the data loader hangs.

Quick results are marked QUICK in the paper and are **not** valid for submission.

## 3. Outputs

- `results/raw/` — accuracy per configuration and condition (`accuracy.csv`), per-image correctness (`per_image_correct.npz`), tuning, speed, mechanism, environment and the image list.
- `results/tables`, `results/figures` — tables and figures.
- `paper/generated/` — `numbers.tex` (every number in the paper), tables and figure PDFs.

## 4. Build the paper and poster

```bash
cd paper  && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd ../poster && pdflatex poster.tex
```
(or upload `paper/` with `generated/` to Overleaf). Then write the Discussion, Conclusion and poster Takeaway from the real numbers, and put your GitHub link in both.

## 5. Layout

```
run.py                 command line entry
src/tokred/config.py   all settings (seed, corruptions, reducers, budgets)
src/tokred/reducers.py ToMe, pruning, avg-pool, Haar/db2 LL, HF-energy diagnostic
src/tokred/model.py    DeiT-S forward pass with a reducer before block k
src/tokred/flops.py    analytic MAC count
src/tokred/data.py     Imagenette subset + deterministic ImageNet-C corruptions
src/tokred/evaluate.py experiments
src/tokred/analyze.py  tables, figures, bootstrap CIs, numbers.tex
tests/                 unit tests for the reducers and cost model
paper/, poster/        LaTeX sources
docs/AI_declaration.md
```

## 6. Protocol (for reproducibility)

- Model `deit_small_patch16_224.fb_in1k` (timm). Images: class-balanced subset of the Imagenette validation set, seed 42; 10-class top-1 on the matching ImageNet logits (1000-class also saved).
- Corruptions: 15 ImageNet-C types (`imagecorruptions`) on the 224×224 centre crop, severities 1–5, seed fixed per (image, corruption, severity).
- Insertion depth chosen from {4, 7} on 4 held-out corruptions (speckle noise, Gaussian blur, spatter, saturate) using the mean over all reducers. Test corruptions are never used for any choice.
- Budgets: keep 98 (50%) or 49 (75%) of 196 patch tokens.
- Statistics: paired bootstrap over images, 2000 resamples, 95% CI.

## Credits

DeiT (Touvron et al.), timm (R. Wightman), Imagenette (fast.ai), `imagecorruptions` (Michaelis et al.), ToMe matching re-implemented from Bolya et al. (ICLR 2023). AI assistance is described in `docs/AI_declaration.md`. Licence: MIT.
