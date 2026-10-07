# Model and approach experiments

On 2026-10-03, UniScan gained an executable experiment workflow and a local GPU pilot of
DocDiff. DocDiff improved the measured blurred cases but changed clean pages. Production
defaults remain unchanged. The pilots below use small synthetic pairs and cannot establish
accuracy on camera captures, Russian books or full-resolution pages.

## Implemented work and executors

| Work | Complexity | Executor | Delivered |
|---|---|---|---|
| Primary-source literature and artifact availability | L3 | Newton | [Research refresh](model_research_2026-10-03.md), five new catalog leads |
| Reproducible paired lighting controls | L2 | Descartes | Twelve cases, pinned inputs and references, reversibility limits |
| Blind review and validated human ratings | L3 | Pascal | Anonymous HTML viewer, separate answer key, strict exported-rating validation |
| External DocRes adapter | L3 | Godel | Checkpoint/code pins, subprocess isolation, complete-output metadata and logs |
| Experiment orchestration and pipeline ablations | L3 | Main Codex agent | CLI runner, failure records, provenance, tournament and preservation evidence |
| DocDiff GPU adapter and actual inference | L4 | Main Codex agent | Pinned author code/weights, native-size sampling, fixed seeds and repeat run |

L2 covers isolated deterministic logic; L3 crosses inference, evaluation and persistent
artifacts; L4 includes foreign runtime/device behavior and reproducibility. No new model
was silently installed in the desktop environment or enabled in the main GUI.

## Lighting pilot

The twelve-case corpus includes text, shadows, colored paper, colored marks, a seal,
fine table lines, a photograph-like synthetic panel, sparse content and blank controls.
One blackout case deliberately loses information; it diagnoses an irreversible limitation.
It is included in these reported macro scores, so the score is not a recovery certificate.

The fixed composite uses luminance SSIM 0.45, edge F1 0.30 and normalized PSNR 0.25.
Category means contribute equally, as in the existing tournament. The source manifest
and every image are hashed. These local scores are not comparable with paper tables.

| Approach | Macro score | Mean processing ms |
|---|---:|---:|
| Unchanged input | 0.8208 | 0.3 |
| Classical illumination correction | 0.8248 | 200.6 |
| DocShadow scalar gain transfer | 0.8397 | 689.7 |
| DocShadow scalar gain at half strength | 0.8300 | 362.9 |
| Current automatic lighting gate | 0.8208 | 328.7 |
| Direct DocShadow RGB prediction resized to the input | 0.7551 | 294.8 |

CPU latency includes lazy initialization on the first case and is processing-only; it
excludes disk I/O and evaluation. Sessions were reused between profiles. Cold/warm differences
mean these numbers are not a controlled runtime ranking. CPU model memory was not measured.

On the two clean controls containing dark content, direct RGB output retained only about
15.5–16.6% of reference pixels classified as dark by our thresholds, while scalar gain
transfer retained 100%. This is a same-canvas darkness proxy, not an OCR deletion rate.
It supports retaining gain transfer rather than substituting small model-generated RGB
pixels. Human glyph inspection remains necessary.

The automatic gate left all pilot inputs unchanged, including the distorted cases. That
preserved the clean controls but also rejected useful corrections in this distribution.
This is a measured limitation of the current gate on this pilot; it does not justify
loosening thresholds on the same cases and declaring a general improvement.

## DocDiff blur pilot

The [author repository](https://github.com/Royalvice/DocDiff) was downloaded at commit
`f422a3af10657eeabeca90f2e862d88c72725845`. The adapter uses the author's predictor,
denoiser, linear schedule and 100-step sampler; it uses float32 evaluation mode and
replicate padding to multiples of eight, then removes padding. Inputs are not resized.
Only restoration weights were used, not the separate seal-removal weights.

Six 192 × 256 pairs cover clean text/table/colored marking, three blur strengths,
blur plus noise and a blank control. Text is English; this is not Cyrillic validation.
Gaussian blur and noise lose information, so even a readable result cannot prove that
every restored glyph is correct.

| Approach | Macro score | Clean page | Mild blur | Blur | Strong blur | Blur and noise | Blank |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged input | 0.8374 | 1.0000 | 0.8403 | 0.7613 | 0.6692 | 0.7538 | 1.0000 |
| Classical unsharp mask | 0.8331 | 0.8563 | 0.8887 | 0.7881 | 0.7014 | 0.7643 | 1.0000 |
| DocDiff | 0.8549 | 0.8617 | 0.8525 | 0.8306 | 0.8016 | 0.8315 | 0.9513 |

The unsharp control fixes Gaussian sigma and amount at one, without tuning against references.
DocDiff wins this aggregate and the stronger blur cases; the classical control wins mild blur.
Both alter the clean text page. DocDiff also changes the blank control. This supports an
explicit restoration tool or a separately validated routing rule rather than unconditional use.

![Reference input unsharp and DocDiff comparison](images/model_blur_pilot_2026-10-03.png)

Rows show clean, blur sigma 1.1 and blur sigma 1.8. Columns show the independent reference,
input, unsharp control and DocDiff. Our unblinded inspection found changed stroke shapes,
background texture and degradation of the colored KEEP marking. We did not label this
inspection as a completed blind review or a measured OCR error rate.

Inference ran on NVIDIA GeForce GTX 1070 with PyTorch 2.11.0+cu126 and CUDA 12.6, in a
separate environment using the already installed system runtime. First-run sampling took
2.25–2.69 seconds per small case, with about 185 MiB peak CUDA allocated memory including
the resident model. Timing excludes startup, decode, upload and output write; memory
excludes driver/reserved/system allocations. These are not full-page performance estimates.

Seeds were fixed to 20261003 plus case index. A second complete run produced identical
output SHA256 values for all six cases. This proves reproducibility on this software/device
combination, not across different devices or library releases.

Pins used in the local runs:

```text
init.pth     2a1a68010683e9b692034bafb572ec1c476e47c6bd1753d0a086f95e01790fbc
denoiser.pth a97ef81372b20e733a5b52fdb6ec3a338ec045e372846c01798e77736581d983
Python tree  1c9542b96e10492562152ccf7b7a63fde1c0ea4baaa5a7d22c5ba5d52d7680ce
```

## Reproduce the workflow

Use an empty output directory for every run. The standard environment executes built-in
profiles and evaluation; the external environment executes experimental PyTorch models.

```powershell
.\.venv\Scripts\python.exe -m uniscan experiment-corpus --task lighting --output outputs\lighting-corpus
.\.venv\Scripts\python.exe -m uniscan experiment --input outputs\lighting-corpus --output outputs\lighting-run `
  --profile identity --profile lighting-classical --profile lighting-docshadow `
  --profile lighting-docshadow-half --profile lighting-auto --profile lighting-direct-rgb

.\.venv\Scripts\python.exe -m uniscan experiment-corpus --task restoration --output outputs\blur-corpus
# Provision an external CUDA Python and the pinned author checkout first.
# Replace the Python and checkout paths with the provisioned locations.
<EXTERNAL_PYTHON> scripts\run_docdiff_candidate.py --corpus outputs\blur-corpus --output outputs\docdiff `
  --repo <DOCDIFF_CHECKOUT> `
  --init-sha256 2a1a68010683e9b692034bafb572ec1c476e47c6bd1753d0a086f95e01790fbc `
  --denoiser-sha256 a97ef81372b20e733a5b52fdb6ec3a338ec045e372846c01798e77736581d983 `
  --code-sha256 1c9542b96e10492562152ccf7b7a63fde1c0ea4baaa5a7d22c5ba5d52d7680ce
.\.venv\Scripts\python.exe -m uniscan experiment --input outputs\blur-corpus --output outputs\blur-run `
  --profile identity --profile restoration-unsharp --candidate docdiff=outputs\docdiff
```

Each run writes `experiment.json`, `tournament.json`, `preservation.json`, complete candidate
metadata and `review/index.html`. The review embeds its images and has a separate private
answer key. Reviewers export `review.json`, rating missing/changed text, crops and artifacts.
Correction counts and measured time may be recorded; neither was collected in these pilots.

```powershell
.\.venv\Scripts\python.exe -m uniscan experiment-review --input review.json --key outputs\blur-run\review\answer-key.json
```

Validation rejects missing/duplicate votes, altered bindings and invalid rating values.
It records human evidence and does not change the production model. Geometry/pipeline
profiles include explicit UVDoc, classical textlines, conservative auto, geometry before
lighting and lighting before geometry. They are implemented, but were not executed in
these lighting/blur pilots; earlier geometry evidence remains separate.

The DocRes wrapper accepts an external Python/checkout/checkpoint and requires a checkpoint
SHA256 before execution. It supports individual tasks and rejects the upstream `end2end`
mode because that code writes shared intermediate files. Real DocRes inference was not
performed: its checkout/checkpoint were not provisioned. Its adapter was verified using
controlled subprocess fixtures, not substituted model outputs.

## Evidence and admission to the product

Compact reports, corpus manifests and candidate metadata are archived in
[the experiment evidence directory](experiments/2026-10-03/). Generated outputs and blind
viewers remain under `.tmp/experiments-20261003` in this checkout; commands regenerate them.
No votes, OCR results or official benchmark metrics were fabricated.

Before promoting a candidate, require independent paired camera/book cases, Cyrillic and
small-text OCR with recorded ground truth/runtime, content preservation, representative
holdout review, measured manual correction time and full-page runtime/memory. The synthetic
pilot can detect defects and justify the next experiment; it cannot satisfy those gates.

Verification: all 921 repository tests passed, including the new corpus, runner, review,
DocRes subprocess and DocDiff preflight tests. Ruff and whitespace checks passed. The GPU
pilot and identical repeated output hashes are separate evidence from those unit tests.
