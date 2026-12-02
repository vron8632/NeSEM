# NeSEM: Neighborhood-Redundant Semantic Watermarking for Quadruple Attribution of Image Tampering

<p align="center">
  <img src="figs/framework.png" width="100%" alt="NeSEM framework">
</p>

<p align="center">
<b>Where was the image edited, how, what was there before, and what is there now?</b><br>
NeSEM answers all four questions with a deterministic, training-free pipeline.
</p>

---

## What is quadruple attribution?

Given a suspect image (and the publisher's watermark key), recover the tuple

```
⟨ Mask, Operation, Source entity, Target entity ⟩
```

Existing tamper-localization methods — passive forensics and active watermarking alike —
answer only the first field. **Removal-type edits erase every pixel of the source object**,
so "what was there before" is information-theoretically unrecoverable from the suspect
image alone. NeSEM solves this by writing the source semantics *before* publication into
a place editing never touches: the neighborhood ring around the protected region.

## Highlights

| Property | Result |
|---|---|
| Neighborhood vs. in-region survival (same 18-bit ID) | **99.9% vs 4.3%** (chance 3.1%) |
| Strict attribution accuracy (all four fields) vs. strongest baseline with the *identical* judging head | **37.4% vs 6.2%** |
| Source-entity accuracy (from neighborhood votes) | **99.0%** |
| Trainable parameters | **0** (embedding / extraction / adjudication are deterministic) |
| Throughput | **3.6 ms per 512×512 image, CPU** (278 img/s) |
| Localization hit rate | **99.8%** (block-level), mIoU 0.916 with optional 1.3M-param head |

## Method at a glance

Two watermark channels are embedded at publication time (one pass per protected region `R`):

1. **Location channel (inside `R`)** — a fixed pseudo-random check pattern is embedded
   block-wise by quantization index modulation (QIM, δ = 25). At detection, blocks whose
   check bits no longer decode form the failure map → tamper mask.
2. **Semantic channel (neighborhood ring `N(R)`)** — an 18-bit semantic identifier
   (class 7 b + dominant color 3 b + phrase hash 8 b) is written as **16 redundant copies**
   into the ring that editing never touches. Majority voting recovers the source entity.

At detection, three evidence streams are fused by deterministic rules:
failure map → mask; neighborhood votes → source; vision–language reading of the current
content → target and operation. See `figs/framework.png` above and `code/` for the
reference implementation.

## Repository layout

```
code/
  stab_lexicon.py            # vocabulary: 128 classes, 8 color buckets, stable phrase hash
  r9_lexicon_capacity.py     # QIM embedding / extraction, block grouping, attacks
  r21_fusion_attribution.py  # core NeSEM: three-evidence extraction + rule-based adjudication
  r23_predict_baselines.py   # TruFor / EditGuard inference adapters
  r24_baselines2.py          # OmniGuard / WAM inference adapters
  r26_multimethod_semantic.py# unified judging protocol across methods
  r27_reaudit_remove.py      # visual re-audit of removal samples (dual-judge QC)
  r28_apply_revision.py      # apply audited label revisions
  r30_split.py               # stratified dev/test split
  r32_maskrefine.py          # optional lightweight segmentation head (1.3M params)
  r33_benign_fp.py           # benign-processing false-positive measurement
  r34_tradeoff_attack.py     # capacity–robustness trade-off + targeted neighborhood attacks
  r12_build_stab.py          # benchmark construction pipeline (instruction → edit → dual-judge QC)
  local_vl.py                # local vision-language backend (llama.cpp server client)
data/
  stab_meta.jsonl            # per-sample metadata (id, operation, entities, bbox, generator)
  split/{dev,test}.txt       # stratified split (1,282 / 2,562; no overlap)
figs/
  framework.png              # method overview
```

## Sample subset

A **50-sample stratified subset** (17 removal / 17 replacement / 17 attribute, each with
`orig_*`, `att_*`, `mask_*` and a metadata row) ships inside the benchmark archive so the
annotation quality can be inspected without unpacking everything. The archive itself is
released upon acceptance of the accompanying paper.

## Installation

```bash
conda create -n nesem python=3.10
conda activate nesem
pip install -r requirements.txt
```

The optional lightweight segmentation head needs PyTorch only; the watermarking core
requires just NumPy / OpenCV / Pillow.

## Dataset

The STAB benchmark contains 3,844 images (original / tampered / ground-truth mask,
512×512 PNG) with quadruple ground truth generated fully automatically under dual-judge
quality control. Ground truth is released in **two labels**: as-instructed and
as-observed (visual result). Per-sample metadata and the dev/test split are included in
this repository; **the image files are distributed separately** (approximately 4.3 GB):

> **Download** (Baidu Netdisk): <https://pan.baidu.com/s/1mf5aJSUJHMQkmDonGN7CUw?pwd=6s93>
> Extraction code: `6s93`
> Layout: `stab_v2/images/{orig,att,mask}_{id}.png`, `stab_v3/images/...`
> Checksums: `data/checksums.md5` (to be added with the archive)

Expected directory layout on your machine:

```
$STAB_ROOT/
├── data/stab_v2/images/{orig,att,mask}_XXXX.png
├── data/stab_v3/images/{orig,att,mask}_XXXX.png
├── data/split/{dev,test}.txt
└── release/code/*.py          # this repository
```

## Quick start

```bash
export STAB_ROOT=/path/to/stab
export DUETGUARD_ROOT=/path/to/DuetGuard      # optional: baseline adapters only

# 1) embed a semantic ID into the neighborhood ring and read it back
python code/r9_lexicon_capacity.py --n 64

# 2) three-evidence attribution on the test split
python code/r21_fusion_attribution.py \
    --ids-file data/split/test.txt \
    --pred-out results/pred_test.jsonl

# 3) capacity–robustness trade-off and targeted attacks
python code/r34_tradeoff_attack.py

# 4) benign-processing false-positive rate
python code/r33_benign_fp.py
```

The vision-language judging head expects a local OpenAI-compatible endpoint
(see `code/local_vl.py`, default `http://127.0.0.1:8080`). Any strong
vision-language model can be substituted; the judging prompt and thresholds are
kept identical across all compared methods.

## Reproducing the main numbers

```bash
# unified judging protocol across six methods (needs baseline checkpoints)
python code/r26_multimethod_semantic.py --ids-file data/split/test.txt
# ablation (three evidence streams)
python code/r21_fusion_attribution.py --ablate A
python code/r21_fusion_attribution.py --ablate B
python code/r21_fusion_attribution.py --ablate C
```

## Optional: lightweight localization head

```bash
python code/r32_maskrefine.py --train --epochs 16   # trains on dev only
python code/r32_maskrefine.py --eval                # reports bbox-mIoU / real-mIoU
```

## Notes

- Only `dev.txt` may be used for any hyper-parameter selection (dilation radius,
  judging prompt). `test.txt` is for one-time evaluation.
- The benchmark contains an open-vocabulary tail (16.3% of source entities fall
  outside the 128-class vocabulary); these carry a phrase hash that verifies
  consistency but cannot independently recover semantics.
- Geometric desynchronization (crop / rotation) is intentionally answered with
  abstention rather than a guess; synchronization recovery is future work.

## Cross-distribution and cross-method checks

Two additional checks are included under `code/` and their summaries under `data/`:

| Check | Script | Result |
|---|---|---|
| **Cross-distribution** — watermark behavior on Kodak24 (standard image-processing test set, unlike COCO) | `r36_cross_distribution.py` | PSNR 44.5 dB and per-attack recovery within **1.2 points** of the STAB numbers (`data/cross_distribution.json`) |
| **Newest active-IML baseline** — MaskWM (NeurIPS 2025, `ED_32bits`) under the same paste protocol | `r37_maskwm_eval.py` | payload accuracy **99.4% clean → 49.7% after a real generative edit**; localization IoU **0.963 → 0.0001** (`data/maskwm_eval.json`) |

The MaskWM row is the direct empirical counterpart of this repository's central claim:
a payload written *inside* the protected region is destroyed together with the region,
whereas the neighborhood channel keeps the source semantics readable.

## License

MIT — see `LICENSE`.

## Contact

Issues and pull requests are welcome.
