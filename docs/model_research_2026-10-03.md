# Restoration research refresh — 2026-10-03

Review date: **2026-10-03** (Europe/Moscow). Scope: new approaches outside
`benchmarks/model_candidates.json`, plus the requested availability audit of already tracked
DocRes, MMDIR, ArbDR, AADD and ForCenNet. Read `docs/model_evaluation.md` and the catalog
(`reviewedAt: 2026-08-17`) before researching. Existing engines are references, not new entries.
Only this new document is written; no catalog or production selection changes are proposed as
completed work.

**Evidence boundary:** official repositories, author-submitted arXiv papers and CVF proceedings
were browsed on the review date. “Code/weights published” means files or author download links
were observed, not that downloads, checkpoint loading or inference succeeded locally. No models
were installed, weights downloaded, images restored or local benchmark scores produced in this
review. Links to mutable branches are discovery evidence; experimental runs must pin commits and
compute artifact hashes. An unsuccessful search is not proof that an artifact does not exist.

## New candidates and approaches (absent from the current catalog)

| Candidate and primary sources | Publication / release evidence | Observed inference availability | Experimental decision |
| --- | --- | --- | --- |
| **DocDiff** — [official repository](https://github.com/Royalvice/DocDiff), [paper](https://arxiv.org/abs/2305.03892), [English instructions](https://github.com/Royalvice/DocDiff/blob/main/README.EN.md) | ACM Multimedia 2023; README dates inference notebook and pretrained release to **2023-06-13**. Older publication, newly identified catalog gap. | Inference through `main.py`, `conf.yml` with `MODE=0`, and `demo/inference.ipynb`. [Checkpoint directory](https://github.com/Royalvice/DocDiff/tree/main/checksave) visibly contains `init.pth`, `denoiser.pth`, `seal_init.pth`, `seal_denoiser.pth`. [MIT code license](https://raw.githubusercontent.com/Royalvice/DocDiff/main/LICENSE). | **P1 new runnable lead:** paired text deblurring first. A residual diffusion restoration model, not a geometry engine or established universal mixed-degradation checkpoint. Test preservation before removal tasks. |
| **DATPRL-IR** — [official repository](https://github.com/GuangluDong0728/DATPRL-IR), [paper](https://arxiv.org/abs/2603.01725), [official ICLR listing](https://iclr.cc/virtual/2026/poster/10010810) | ICLR 2026; README dates code/weight releases and added natural-image mixed-degradation experiments to **2026-05**. | BasicSR inference is documented, including `python basicsr/test.py -opt options/test/test_cdd11.yml` under `MD_All_in_One`. [Author-linked combined-degradation checkpoint](https://drive.google.com/file/d/1JxSthoQ-96VcUOTkXu9F9XEQus0v7xol/view?usp=drive_link) and [5-task checkpoint](https://drive.google.com/file/d/1ZUjahXyRJAsYdO5DruWx97FuVJjXzrkD/view?usp=drive_link) are published links; cloud payloads unverified. | **P2 exploratory runnable lead:** mixed lighting/blur transfer control. Domains are natural, medical and remote sensing; document training, dewarping and glyph safety are not established. Verify code/weight terms at acquisition; do not infer terms from the paper license. |
| **Uni-DocDiff** — [author paper record](https://arxiv.org/abs/2508.04055), [full text v1](https://arxiv.org/html/2508.04055v1) | Submitted **2025-08-06**. | No official implementation or weight link located in the inspected paper and targeted repository search. **Paper-confirmed, executable inference unverified.** | **P1 when artifacts exist:** most directly relevant new generalist lead. Six task settings include dewarping, deshadowing, illumination, deblurring, binarization and handwriting removal. Learned prompts/prior fusion share restoration features; coordinate and pixel branches differ. Multi-task capability does not establish one-pass correction of arbitrary mixed degradations. |
| **ENet-GP / GutenDoc** — [author paper record](https://arxiv.org/abs/2609.33758), [full text v1](https://arxiv.org/html/2609.33758v1) | Newly submitted **2026-09-27**, six days before this review; treat as a preprint, not a verified conference acceptance. | No official repository, checkpoint or downloadable GutenDoc release located in the inspected paper and targeted search. **Paper-confirmed, not currently reproducible here.** | **P1 when artifacts exist:** strongest scope match for joint geometry plus photometry. Paper proposes shared encoding, geometric/photometric decoders and combined output in one network; GutenDoc uses physically composed warping, lighting and blur on dense English text. Synthetic English pages do not establish real Russian-book robustness. |
| **DocWaveDiff** — [official repository](https://github.com/miccunifi/DocWaveDiff), [CVF paper](https://openaccess.thecvf.com/content/WACV2026/papers/Marulli_DocWaveDiff_A_Predict-and-Refine_approach_for_Document_Image_Enhancement_with_Wavelet_WACV_2026_paper.pdf), [official accepted-paper list](https://wacv.thecvf.com/Conferences/2026/AcceptedPapers) | **WACV 2026** according to CVF proceedings. Repository citation says 2025: retain the discrepancy, use proceedings for venue year. | Source, task configs and inference `MODE=0` instructions exist. No pretrained download link or checkpoint directory observed in the browsed root/README; the README's `checksave/` diagram describes saved training outputs, not a verified weight release. [Actual LICENSE is MIT](https://raw.githubusercontent.com/miccunifi/DocWaveDiff/main/LICENSE), despite README saying license forthcoming. | **P2 pending checkpoint acquisition:** wavelet predictor plus diffusion residual refinement for deblurring/inpainting. Separate task configs do not prove one jointly trained universal checkpoint. Handwriting removal is a destructive task for archival pages. |

DocDiff inputs must be padded to multiples of eight; its instructions advise against resizing
merely to satisfy that constraint. Preserve the original dimensions and crop padding back after
inference. Its reported training-memory example is not a measured full-page inference requirement.

DATPRL-IR's published benchmark results are on other image domains. Its availability makes it a
useful transfer experiment, not evidence that it outranks document-specific models. Do not spend
the first experiment budget retraining unavailable models while a published checkpoint can be
evaluated. No new publication or repository has been inferred from a model name alone.

## Requested audit of existing tracked entries

### DocRes: code is runnable in principle; end-to-end is sequential

[Official CVPR 2024 repository](https://github.com/ZZZHANG-jx/DocRes) publishes training/evaluation
and [inference source](https://github.com/ZZZHANG-jx/DocRes/blob/master/inference.py).
The [README](https://raw.githubusercontent.com/ZZZHANG-jx/DocRes/master/README.md) links both
`docres.pkl` and geometry's `mbd.pkl` to the same
[OneDrive folder](https://1drv.ms/f/s!Ak15mSdV3Wy4iahoKckhDPVP5e2Czw?e=iClwdK).
The cloud link failed to render in this browser review; payload availability, sizes and hashes
remain unverified. This is a download-verification limitation, not evidence of withdrawn weights.

Published task choices are dewarping, deshadowing, appearance, deblurring, binarization and
`end2end`. Source inspection shows `end2end` calls dewarping, then deshadowing, then appearance,
writing fixed `restorted/step1.jpg` and `step2.jpg`. It is **three task passes through a shared
model**, not one forward pass jointly solving everything. Fixed paths also require separate
working directories for concurrent jobs. Source includes CPU/CUDA device selection; complete CPU
operation, especially geometry dependencies, was not tested.

[Requirements](https://raw.githubusercontent.com/ZZZHANG-jx/DocRes/master/requirements.txt) pin
PyTorch 1.11.0/CUDA 11.3, torchvision 0.12.0 and NumPy 1.21.6. Use an isolated environment; any
dependency modernization or lossless-intermediate adaptation must be a separate named variant.
Keep the existing catalog identity and MIT metadata. **P1:** acquire/hash both files and compare
task modes and the original sequential pipeline on identical cases.

### Still missing executable inference

| Existing identity | Primary evidence checked on 2026-10-03 | Decision / metadata caveat |
| --- | --- | --- |
| **MMDIR** | [Official repository](https://github.com/xiaomore/MMDIR) root contains README only, with Baidu links to MixedDoc and author predictions; no inference code or model weights observed. [CVPR June 2026 paper record](https://openaccess.thecvf.com/content/CVPR2026/html/Li_MMDIR_Multimodal_Instruction-Driven_Framework_for_Mixed-Degradation_Document_Image_Restoration_CVPR_2026_paper.html) confirms the work and mixed blur/shadow/watermark/seal scope. | Retain results/benchmark-only status. Instruction-conditioned restoration claims cannot be tested on new UniScan pages yet. Repository states CC BY-NC-ND 4.0. Published outputs can support only matched dataset cases and protocols, not arbitrary local input. |
| **ArbDR** | [Official repository](https://github.com/chaoyunwang/ArbDR) contains README only; it dates acceptance to **2026-01-01**, prediction release to **2026-02-27**, and still says code is being organized. [Author paper](https://arxiv.org/abs/2511.23150) is linked by its citation. | Remain tracked-results-only. Coarse-to-fine geometry and layout-aligned OCR evaluation are useful research leads, not available restoration backends. No weight release observed. |
| **AADD** | [Official repository](https://github.com/chaoyunwang/AADD), [README source](https://raw.githubusercontent.com/chaoyunwang/AADD/main/README.md): root README only; author predictions linked; full code/models still promised after camera-ready. [Author paper](https://arxiv.org/abs/2507.15000); README identifies AAAI 2026 oral. | Remain tracked-results-only. README has an Apache-2.0 badge pointing at `LICENSE`, but a license file was not visible in the inspected root; a badge is insufficient to verify released artifact terms. No inference/weights observed. |
| **ForCenNet** | [Official repository](https://github.com/caipeng328/ForCenNet), [README source](https://raw.githubusercontent.com/caipeng328/ForCenNet/main/README.md): root contains assets and README; result release, callable demo and evaluation release are all unchecked TODOs. | No inference code or weights observed. Keep tracked-no-code-or-weights; foreground-aware geometry claims do not establish a runnable joint restoration model. No publication date is invented from this undated README. |

The catalog's existing geometry/lighting engines remain comparison controls. This report adds no
second identity for DocRes, MMDIR, ArbDR, AADD or ForCenNet. Missing executable artifacts, rather
than license family or runtime size, prevent their new-input evaluation.

## Content preservation and harmful generative alterations

[OCRGenBench v4](https://arxiv.org/abs/2507.15085v4), originally submitted **2025-07-20** and
revised **2026-03-20**, evaluates text generation/editing and OCR-related image translation,
including dewarping and handwriting removal. Authors report unintended content modifications
and difficulty with dense/small text. This is published evidence about the tested generative
systems, **not a local failure result for DocDiff, DocRes, DATPRL-IR, ENet-GP or Uni-DocDiff**.
The older title linked in DocRes's news now resolves to OCRGenBench; it is not another new paper.

Experimental implications for UniScan (our recommendations):

- A sharper-looking glyph can be a different digit, punctuation mark or letter. Evaluate OCR CER
  against independent ground truth, inspect small strokes, formulas and fine table rules, and
  record insertions/deletions separately. OCR agreement alone cannot certify faithful pixels.
- Watermarks, seals and handwriting can be wanted content. MMDIR's degradation taxonomy and
  DocDiff/DocWaveDiff removal modes must not define what should disappear from an archival page.
  Use explicit removal experiments and protected-region masks; preserve originals and signed notes.
- Severely occluded or clipped text has no uniquely recoverable image evidence. Report guessed
  detail as reconstruction, not recovery. Include difficult overlap and glare cases in human review.
- Coordinate diffusion and pixel-generating diffusion have different risks: geometry may move or
  crop original content, while pixel restoration may create/erase strokes. Evaluate both failure
  classes; the presence of diffusion alone does not establish hallucination.
- Run clean-input controls, color/stamp/photograph preservation cases and repeated fixed-seed
  restoration where applicable. Pair overall image metrics with protected-region differences,
  text correctness and visual review; no aggregate perceptual score overrides content damage.

## Practical experiment order and admission evidence

1. **P1 now — existing DocRes identity:** verify author checkpoint download, pin commit and hashes,
   smoke-test deshadowing/appearance/deblurring, then geometry and original `end2end`. Compare its
   sequential result to the current geometry-plus-lighting pipeline and unchanged input. Record
   individual stages so geometry and photometry gains are distinguishable.
2. **P1 now — new DocDiff:** hash the visible predictor/denoiser files and establish paired blur
   inference with correct padding. Measure OCR and preservation on printed text, Cyrillic,
   formulas, ruled tables and annotated pages. Keep seal-removal weights out of the default run.
3. **P2 now — new DATPRL-IR transfer control:** verify the CDD11 checkpoint and exact config,
   dependencies and terms; run the same mixed blur/lighting cases. Make no document-generalization
   claim until outputs are reviewed. Report download or runtime failure as such.
4. **P1 on artifact release — Uni-DocDiff and ENet-GP; existing MMDIR:** require identifiable
   author code, checkpoint, task config and executable new-input inference. For ENet-GP also
   verify GutenDoc availability/splits before using its benchmark. For MMDIR explicitly test
   preservation instructions and avoid treating seal removal as ordinary shadow correction.
5. **P2 on checkpoint availability — DocWaveDiff:** use published configs for a blur comparison;
   audit task masks before any handwriting-removal test. Track ArbDR/AADD/ForCenNet release gaps
   without manufacturing adapters from figures or calling author predictions local inference.

Use the existing precomputed-output tournament contract: identical input/reference manifests and
case weights; output hashes; source commit; model hashes; exact preprocessing, task instruction,
seed/sampler where relevant, runtime/device versions, per-case latency and peak memory. Report
quality and runtime separately. Include paired real lighting cases and compound geometry-plus-
shadow/blur cases, clean pages and the unchanged-input control; reserve held-out camera/book pages
for final review. These are proposed experiments, not newly completed local tests.

**Review outcome:** two new code-and-checkpoint leads (DocDiff and the domain-transfer DATPRL-IR),
three relevant artifact-gated leads (Uni-DocDiff, ENet-GP, DocWaveDiff), and refreshed evidence for
five existing entries. No production winner or catalog status has been changed.
