# Looking Wider and Learning from Better Patches

**A training-free recipe for open-vocabulary multi-label recognition, built on PIAA (ICML 2026).**

CVPDL 2026 final project (National Taiwan University). We reproduce *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation* ([paper](https://arxiv.org/abs/2605.25821), [code](https://github.com/akang-wang/PIAA)), fix two reproducibility problems, and improve it in three training-free ways, at about 1.4–3.3× PIAA's cost.

- **Results:** [`results/versions.json`](results/versions.json) (ours, each improvement alone) and [`results/final_report.json`](results/final_report.json) (the optional extension with test-time crops).
- **Report:** [`report/main.pdf`](report/main.pdf), 8 pages, IEEE format. *It still presents the version with test-time crops as the main result; it is being revised to match this README.*

![Where PIAA fails and our pipeline succeeds](docs/gallery.png)
*Where PIAA fails and our pipeline succeeds. Rows: image, CLIP's [CLS] attention, PIAA's patch scores (single centre view; hatched = never seen) and ours with the optional test-time crops (below), for the class named above each column. Below: top-k predictions (green = correct).*

## Results

Test mAP (%). Every choice is made on **training labels only**, and each test set is evaluated once. Differences come with 95% paired-bootstrap confidence intervals.

| Method | VOC2007 | VOC2012 | COCO | NUS-WIDE | Cost |
|---|---|---|---|---|---|
| TagCLIP (448 px, as reported by LoCo) | 92.5 | – | 72.3 | 41.7 | – |
| LoCo | 93.0 | – | 76.6 | 45.3 | – |
| PIAA (paper) | 92.5 | 92.2 | 73.2 | 50.6 | 1× |
| PIAA + EVA02-L/14 (paper rebuttal) | 93.6 | 93.7 | 80.1 | 49.8 | – |
| PIAA, batch-fixed, temperatures on train (our baseline B0) | 92.73 | 92.35 | 73.54 | 50.65 | 1× |
| **Ours, SigLIP2 only** | **94.96** | **94.71** | **80.17** | 55.56 | **1.4×** |
| Δ vs. B0 [95% CI] | +2.23 [1.92, 2.53] | +2.36 [2.10, 2.64] | +6.63 [6.43, 6.80] | +4.91 [4.30, 5.38] | |
| **Ours, all encoders** | 94.68 | 94.38 | 79.84 | **56.26** | **3.3×** |
| Δ vs. B0 [95% CI] | +1.95 [1.68, 2.21] | +2.04 [1.81, 2.28] | +6.30 [6.12, 6.45] | +5.61 [5.09, 6.02] | |

The two rows differ only in the whole-image ([CLS]) encoders: SigLIP2 alone, or B/16, CLIP-L/14, EVA02-L/14 and SigLIP2 with equal weights; everything else is chosen on training labels as usual ([`results/versions.json`](results/versions.json), `light_sig` and `light_all3`). The cheaper one is better on VOC and COCO; all encoders help only on NUS-WIDE, whose labels are mostly scenes and concepts (+0.7 mAP). When the encoders are also chosen on training labels, which is what "ours" means in the rest of this README, the choice is SigLIP2 alone on VOC and COCO and all encoders on NUS-WIDE, where the search ends slightly higher (56.38, +5.73 [5.17, 6.10]; with the weights free from the start, its coordinate ascent reaches a better training optimum).

Cost: time per image relative to PIAA, end to end (JPEG to scores, 2000 COCO test images) on one RTX 4090: PIAA 471 img/s; ours 335 img/s with SigLIP2 only (1.4×) and 142 img/s with all encoders (3.3×); with the 60 crops 15.8 img/s (30×) (`tools/bench_e2e.py`, [`results/bench_e2e.json`](results/bench_e2e.json)). PIAA alone is bound by JPEG decoding and its speed varies between runs; an earlier run measured it at 712 img/s, which would make the ratios 2.1×, 5.5× and 45× ([`results/bench_e2e_run1.json`](results/bench_e2e_run1.json)).

**Each improvement on its own** (each selected on training labels from B0, like ours):

![Gain of each improvement](docs/gains.png)

| Δ test mAP vs. B0 | VOC2007 | VOC2012 | COCO | NUS-WIDE |
|---|---|---|---|---|
| 1. Better patches (alone) | +0.52 | +0.56 | +0.90 | +0.71 |
| 2. Whole-image score (alone) | +1.55 | +1.63 | +4.53 | +3.62 |
| 3. Other images (alone) | +1.02 | +1.04 | +2.86 | +3.33 |
| **Ours: 1, 2 and 3 together** | +2.23 | +2.36 | +6.63 | +5.73 |

The improvements overlap, so together they give less than the sum.

**PIAA's blind spot.** PIAA resizes every image and keeps only its centre square, at one scale. On COCO, 9.3% of the positives lie entirely outside that square:

| COCO test AP | Small objects | Outside the centre square | All (mAP) |
|---|---|---|---|
| PIAA (B0) | 21.3 | 14.8 | 73.5 |
| Ours | 27.6 | 26.6 | 80.2 |
| Ours + 60 test-time crops | 36.3 | 34.7 | 85.7 |

Our whole-image score uses SigLIP2, which sees the whole image (squashed, not centre-cropped), so objects outside the centre already improve. Small objects improve less: nothing in our method looks closer. The optional test-time crops do (below).

## What we changed

**Reproducing PIAA** (report Sec. III):
- The paper's numbers depend on four per-dataset temperatures that are set in the code but not reported. We choose all of them on training labels.
- SC-CLIP's outlier repair reuses the first image's outliers for the whole batch, so features depend on the batch composition. Our fix processes each image on its own (+0.24 mAP on VOC2007); a patch for the original repository is in [`reproduce/`](reproduce/).

**Our method:** PIAA in blue, our changes in orange.

![Pipeline](docs/pipeline_light.png)

All improvements are training-free. Each one has an "off" setting, and whether it is used is decided on training labels.

| Improvement | What it does | Code |
|---|---|---|
| 1. Which patches to learn from | Diverse patch bank: at most one confident patch per unlabeled image and class; context subtraction | `piaa_ext/bank.py` |
| 2. How to score the whole image | Ensemble with CLIP-L/14, EVA02-L/14 and SigLIP2; self-trained [CLS] head; prompt sets and LLM-written class descriptions | `piaa_ext/cls_branch.py`, `piaa_ext/text.py` |
| 3. Use the other images | k-NN score propagation and global prototypes over the unlabeled training pool; evidence scaling: score × (total patch evidence)^γ | `piaa_ext/cross_image.py`, `piaa_ext/evaluate.py` |

## Optional extension: test-time crops

With much more compute, PIAA's classifier can also look closer and wider: 30 grid crops (1×1 to 4×4) of the centre square and 30 of the full frame, plus the [CLS] of every crop (`piaa_ext/crops.py`).

| Test mAP | VOC2007 | VOC2012 | COCO | NUS-WIDE | Cost |
|---|---|---|---|---|---|
| Ours | 94.96 | 94.71 | 80.17 | 56.38 | ≈1.4–3.3× |
| Ours + 60 test-time crops | 96.32 | 96.31 | 85.68 | 57.08 | ≈30× |
| Δ from the crops [95% CI] | +1.36 [1.10, 1.62] | +1.60 [1.38, 1.81] | +5.50 [5.36, 5.63] | +0.65 [0.45, 0.86] | |

It is not just more pixels: at equal compute, one high-resolution pass makes PIAA worse, while crops help (PIAA's classifier alone, temperatures on train, SC-CLIP throughput only; [`results/compute_matched_voc07.json`](results/compute_matched_voc07.json) and [`_coco`](results/compute_matched_coco.json), from an exploratory script not included in this package; the crop rows are from an earlier 14-crop version):

| PIAA, same classifier | VOC2007 mAP | img/s | COCO mAP | img/s |
|---|---|---|---|---|
| 224 px, one view (PIAA) | 92.75 | 1106 | 73.57 | 642 |
| 672 px, one pass | 91.51 | 54 | 71.12 | 53 |
| 14 crops of 224 px | 94.21 | 52 | 76.92 | 52 |

The crops matter most on COCO, with its small objects and objects near the borders, and least on NUS-WIDE, whose labels are mostly scenes. The activation maps at the top are from this version. Its step-by-step ladder and pipeline:

![Ladder of the version with crops](docs/ladder.png)

![Pipeline with crops](docs/pipeline.png)

## Repository layout

```
piaa_ext/      the pipeline (python -m piaa_ext ...)
  extract.py     feature caches: SC-CLIP patches, B/16 [CLS], CLIP-L/14, EVA02-L/14, SigLIP2 embeddings
  crops.py       the 60-crop pass with every patch classifier
  evaluate.py    train-label selection; ladder / alone / leave-one-out of the version with crops; bootstrap CIs
  versions.py    ours (no crops) and each improvement alone, with the same search
  pvcl.py        PIAA's patch-bank classifier (port of its learn.py)
  bank.py, cls_branch.py, cross_image.py, text.py, descriptions.py, encoders/ (vendored CLIP, SC-CLIP)
tools/         analyses, cost benchmark, figures and LaTeX tables of the report
reproduce/     PIAA's original code (path fixes only), the SC-CLIP batch-fix patch and its test
scripts/       dataset download and check
report/        the report (LaTeX source + PDF)
results/       versions.json, versions_analysis.json, bench_e2e.json, final_report.json, final_analysis.json,
               compute_matched_*.json, gallery.json
imageset/      image lists and labels (from PIAA)
```

## Reproducing

**Environment.** One GPU with 24 GB; we used an RTX 4090.
```bash
conda env create -f environment.yml && conda activate piaa
```

**Data.** Images go under `data/` (or set `PIAA_DATA`), with the layout of PIAA's image lists:
```
data/pascal/VOCdevkit/VOC2007/JPEGImages   data/pascal/VOCdevkit/VOC2012/JPEGImages
data/coco/train2014  data/coco/val2014  data/coco/annotations
data/nuswide/Flickr/<concept>/<image>.jpg
```
- VOC and COCO: `bash scripts/download_voc_coco.sh voc` and `... coco`.
- NUS-WIDE has no official image download. We used the unofficial Hugging Face mirror `moneyzz432/nus_wide`, which contains the `Flickr/` folder.
- `python scripts/check_dataset.py voc07 voc12 coco nus` checks that every listed image is present.

**Run.** Caches go to `cache/` (or `PIAA_CACHE`). About 140 GB for all four datasets: 67 GB of single-scale patch features and 66 GB of crop scores.
```bash
python -m piaa_ext extract  --dataset voc07   # single-scale features and [CLS] embeddings of all encoders
python -m piaa_ext crops    --dataset voc07   # the 60-crop pass
python -m piaa_ext evaluate --dataset voc07   # full version (with crops): ladder / alone / leave-one-out -> results/final_report.json
python -m piaa_ext versions --dataset voc07   # ours (no crops) and each improvement alone -> results/versions.json
python -m piaa_ext versions --dataset voc07 --variants light_sig light_all3   # ours with the encoders fixed
# or: python -m piaa_ext all --dataset voc07 voc12 coco nus
```
Crop pass time on an RTX 4090: about 10 minutes per VOC dataset, 2 hours on COCO and 3 hours on NUS-WIDE. The evaluation takes between 6 and 30 minutes per dataset, `versions` a few minutes.

The evaluation reads every configuration from the crop cache, including ours: our method only uses its view 0, which is PIAA's single 224 px centre view, so at test time it needs no crops. A crop-free extraction path (`extract` alone) is not wired to `versions` yet.

**Report figures and tables:**
```bash
python tools/analysis.py           # COCO object size, centre-crop blind spot, per-class gains -> results/final_analysis.json
python tools/versions_analysis.py  # the same COCO breakdown for B0, ours and ours + crops -> results/versions_analysis.json
python tools/bench_e2e.py          # end-to-end cost of PIAA, ours and ours + crops -> results/bench_e2e.json
python tools/report_tables.py    # report/tables/*.tex
python tools/fig_ladder.py       # report/figs/ladder.pdf
python tools/fig_candidates.py   # candidate sheets used to choose the qualitative examples
python tools/fig_gallery.py      # report/figs/gallery.pdf (examples listed in results/gallery.json)
cd report && latexmk -pdf main.tex
```

**The original PIAA**, with and without the batch fix: see [`reproduce/README.md`](reproduce/README.md).

## Citation

This project builds on:
```bibtex
@inproceedings{wang2026piaa,
  title     = {[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation},
  author    = {Wang, Akang and Deng, Xili and Hu, Zhanxuan and Zhao, Yi and Tai, Yonghang and Li, Huafeng},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

## Authors

*Team members to be added.*

## Acknowledgements

- [PIAA](https://github.com/akang-wang/PIAA), [SC-CLIP](https://github.com/SuleBai/SC-CLIP) and [CLIP](https://github.com/openai/CLIP), whose code is included under the MIT License.
- [open_clip](https://github.com/mlfoundations/open_clip), [EVA-CLIP](https://github.com/baaivision/EVA) and SigLIP 2, for the pretrained encoders.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Our code is released under the [MIT License](LICENSE).
