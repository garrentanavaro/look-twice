# GEMINI.md

This file provides guidance to Gemini (Antigravity) when working with code in this repository.

## Project

LookTwice is a final project for COMP6826001 Deep Learning (BINUS). A Chrome extension samples frames from videos the user is watching, a local FastAPI server crops the face and runs a CNN deepfake classifier (ONNX), and the extension overlays a badge: likely authentic / uncertain / likely deepfake. Three ImageNet-pretrained backbones are compared on the DFD (Deepfake Detection, FaceForensics++) dataset: ResNet-50 (baseline), Xception, EfficientNet-B4. Team: Marco Oden Leo, Garren Tannavaro, Jason Hermawan.

Grading (brief "Form Submit Final Project COMP6826001", AY 2026/2027): data prep & experimental workflow 20%, model construction 20%, behavior/performance analysis 20%, real-world suitability 15%, working application 15%, AI usage & verification 10%. The report must not contain fabricated metrics, runs or user feedback; every number must come from an actual run.

## Commands

Run everything from the repo root using Python >= 3.10 (`.venv` uses Python 3.12). `pyproject.toml` declares no dependencies; install from requirements.

```bash
uv venv --python 3.12 .venv
.venv\Scripts\python -m pip install -r requirements.txt -r backend/requirements.txt   # torch CPU wheel is enough locally
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest -q                           # 50 tests, ~31 s, no dataset/GPU needed
.venv\Scripts\python -m pytest tests/test_training.py::test_metrics -q   # single test
```

Pipeline CLIs (all `python -m looktwice.<module>`):

```bash
python -m looktwice.preprocess [--config FILE] inspect --root <dfd> --out data/meta
python -m looktwice.preprocess [--config FILE] split --out data/meta [--seed N] [--policy strict|target] [--search-seeds N]
python -m looktwice.preprocess [--config FILE] extract --root <dfd> --meta data/meta --out data/faces [--limit N] [--workers 4]
python -m looktwice.train --config configs/train/base.yaml --config configs/train/recipe_B.yaml --set model.name=xception --set data.index=<crops_index.csv>
python -m looktwice.run_experiments --stage stage1|stage2|stage3 --set data.index=<crops_index.csv> [--only <substr>] [--dry-run]
python -m looktwice.run_experiments --collect                 # -> results/runs_summary.csv
python -m looktwice.cv --index <crops_index.csv> --out runs/cv --results results/cv [--folds 6 --seed 105]
python -m looktwice.evaluate --run runs/<name> [--run ...] --index <crops_index.csv> [--calibrate --balanced-calib --target-acc 0.92 --val-preds FILE --robustness --errors --gradcam 6]
python -m looktwice.export_onnx --run runs/<name> [--val-preds FILE --balanced-calib --target-acc 0.92] --out weights/looktwice.onnx --bench
uvicorn backend.app:create_app --factory --port 8000          # needs weights/looktwice.onnx + .json
```

The extension is loaded unpacked from `extension/` in `chrome://extensions`; the demo page is served by the backend at `/demo/`.

## Architecture

The stages communicate through files, and each file format is a contract the next stage relies on:

1. **Preprocessing** (`src/looktwice/data/`, `preprocess.py`). `metadata.py` parses DFD file names: originals `01__scene.mp4`, fakes `TARGET_DONOR__scene__ID.mp4` (verified on the real dataset). `split.py` assigns whole actors to train/val/test. Policy `strict` drops a fake whose donor actor is in a different split than its target (prevents face leakage); `target` keeps all fakes. `extract.py` samples evenly spaced frames, detects the largest face with YuNet (`faces.py`), saves a square crop enlarged by `bbox_scale` and zero-padded at frame edges. Output: `data/faces/crops/<split>/<real|fake>/*.jpg` + `crops_index.csv` (path relative to the CSV's folder, label 0=real/1=fake, split, video_id, target, donor, scene, frame, face_score, face_w, frame_w).
2. **Training** (`train.py`, `run_experiments.py`, `config.py`). Configs are merged in order (`base.yaml` + a recipe) and then `--set key.sub=value` overrides. `configs/train/experiments.yaml` defines stage1 (3 models × recipes A/B/C), stage2 (single-variable ablations on the best model, `model`/`recipe` must be filled in first) and stage3 (extra seeds). The runner skips runs whose `runs/<name>/summary.json` exists, so interrupted Kaggle sessions can resume. Each run writes `config.yaml`, `history.csv`, `best.pt`, `val_preds.csv`, `summary.json`. `best.pt` stores the state dict plus `model_name`, `input_size`, `mean`, `std`; `models.load_checkpoint` rebuilds the model from it without downloading weights.
3. **Evaluation** (`evaluate.py`, `thresholds.py`, `gradcam.py`, `plotting.py`, `cv.py`). Thresholds come only from validation / 24-actor OOF predictions (`val_preds.csv` or `--val-preds`): optional Platt scaling (`calib_a * logit + calib_b`), `t` = best-F1 threshold, and asymmetric per-side Uncertain band `[lo, hi)` (`0.05 <= lo <= t <= hi <= 0.95`) where each confident side reaches `--target-acc` (preventing `hi=1.0` clipping). The 4-actor test split is used only here. Metrics are reported per frame and per video (mean of frame probabilities).
4. **Export** (`export_onnx.py`). ONNX contract: input `image` float32 `[N,3,S,S]` RGB in [0,1], normalization and Platt calibration (`calib_a`, `calib_b`) baked into the graph; output `prob` `[N]` = P(fake). A sidecar `<name>.json` holds input size, calibration, thresholds, and source run. `weights/*.onnx` is tracked via Git LFS (`.gitattributes`).
5. **Serving** (`backend/app.py`). `Predictor` decodes the JPEG, runs YuNet, crops up to `max_faces` (default 4, `LOOKTWICE_MAX_FACES`) largest faces with `bbox_scale`/`save_size` from `configs/preprocess.yaml`, resizes with INTER_AREA, runs a single batched ONNX inference, and returns the highest-risk face (`prob`, `badge`, `box`) plus `n_faces` and `faces[]`. Frames are never written to disk. `/stats` reports end-to-end server latency.
6. **Extension** (`extension/`). `content.js` captures playing, visible videos at 2 FPS (canvas → JPEG data URL), sends them via `background.js` (the service worker can reach `http://localhost` thanks to `host_permissions`), and decides the badge from the mean of the last 6 frames with a face, using `lo`/`hi` returned by the backend. Cross-origin/DRM videos taint the canvas and show "Can't analyze".

## Gotchas

- Normalization mean/std must follow each pretrained checkpoint (`timm.data.resolve_model_data_config`); Xception uses 0.5/0.5, not ImageNet stats. Never hard-code ImageNet stats.
- PyYAML reads `1e-4` as a string; `config.py` coerces it, but write floats as `1.0e-4` in YAML anyway.
- OpenCV 5 has no Haar cascades; YuNet (`cv2.FaceDetectorYN`, OpenCV ≥ 4.8) is the only built-in detector. `ensure_yunet` downloads the model into `weights/` on first use.
- `build_detector` accepts `"module:Class"`; tests use `test_data_pipeline:DummyDetector` (also usable as `LOOKTWICE_DETECTOR` for the backend) to run without the YuNet model.
- `run_extract` builds the detector in the main process before starting the `Pool`: a failing Pool initializer makes Windows respawn workers forever and the run hangs silently.
- On Kaggle, attached datasets live under `/kaggle/input/datasets/<owner>/<slug>`; notebooks locate the DFD folder with a recursive glob.
- Kaggle CLI (`kaggle>=1.8.0`, `.venv` uses `2.2.5`) reads `~/.kaggle/access_token.txt` (generated via "Generate New Token") as well as legacy `kaggle.json`; `kaggle 2.2.5` also needs `six` installed. Phone verification on the Kaggle account is required for GPU + outbound Internet/DNS (`git clone`, `huggingface.co`).
- Line endings are mixed: Python, YAML and requirements files are CRLF, while JS/HTML/CSS, READMEs and some notebooks are LF. Keep each file's existing endings when editing so diffs stay small (`sed -i` in Git Bash silently converts to LF).

## Current state (2026-12-05)

- All **50 unit tests** pass locally (`.\.venv\Scripts\python.exe -m pytest -q`, Python `3.12.10`, `torch 2.14.1+cu126`), including fixed `test_expand_stages`, Platt/balanced-Platt calibration & downscale augmentation tests, 24-actor CV leakage tests, and multi-face backend tests.
- Real DFD preprocessing finished on Kaggle (`looktwice-01-preprocess`): 3,431 videos, 28 actors. Chosen split: `strict`, seed 185 (val actors 03, 06, 11, 14; test actors 02, 04, 07, 09; fake videos train 1,148 / val 143 / test 137, 1,640 dropped). `frames_fake` = 4, `frames_real` = 18; `12,239` crops (`5` failures): train `4,604` real / `4,590` fake (`9,194`), val `1,026` / `572` (`1,598`), test `899` / `548` (`1,447`). Dataset `garrentanavaro/looktwice-faces` is extracted locally under `data/`.
- Training Stages 1–3 (16/16 runs) completed on Kaggle `Tesla T4` (`marcoodenleo/looktwice-02-stage1`, `-stage2`, `-stage3`); Stage 4 initial evaluation merged in PR #2 (`results/stage4/`). Stage 4 revealed that 4-actor validation ranking diverged from test (`EfficientNet-B4 A` `0.9639` > `ResNet-50 B` `0.9595` > `Xception B` `0.9490`) and `s1_xception_B`'s symmetric band `[0.34, 1.00)` prevented `"Likely deepfake"` from triggering.
- **24-Actor 6-Fold CV (`marcoodenleo/looktwice-04-cv`, `18` runs, `7,329` OOF crops, zero test leakage, `results/cv/cv_summary.csv`):**
  - **`efficientnet_b4:A` (Winner):** 6-fold `val_auc = 0.9556 ± 0.0182`, `video_auc = 0.9801 ± 0.0082`, OOF `video_auc = 0.9757`, Platt-calibrated band `[0.26, 0.56)` (`a=1.1932, b=-0.6551`, `t=0.5530`, OOF uncertain `9.9%`, confident acc `95.05%`, `reached=True`).
  - `resnet50:B`: `val_auc = 0.9515 ± 0.0200`, `video_auc = 0.9765 ± 0.0114`, OOF band `[0.33, 0.66)`.
  - `xception:B`: `val_auc = 0.9456 ± 0.0199`, `video_auc = 0.9716 ± 0.0143`, OOF band `[0.30, 0.70)`.
- **DFD-Only Calibrated Benchmark (`cv_efficientnet_b4_A_f0`, `results/eval_final_cv/`):**
  - Test `frame_auc = 0.9656`, `frame_precision = 0.9923` (`3` FPs / `899` real frames), `frame_f1 = 0.8252`, `video_auc = 0.9780`, `video_precision = 1.0000` (`0` FPs / `50` real videos), `video_f1 = 0.8439`, badges `70.6%` authentic / `26.7%` manipulated / `2.7%` uncertain.
- **Multi-Dataset Generalization & Sensitivity Upgrade (`marco/multidataset-upgrade`, `multidata_efficientnet_b4`, RTX 4060 Laptop GPU, `configs/train/recipe_multidata.yaml`, `results/multidataset/`):**
  - Motivation: live YouTube testing showed the 2019 DFD-only model missed unseen generators; zero-shot evaluation (`results/multidataset/before_dfd_only_cross_dataset.csv`) confirmed fake recall dropped to `24.4%` on Celeb-DF v2, `11.5%` on WildDeepfake, and `5.9%` on FakeAVCeleb (`32.7%` overall across `4,641` test frames).
  - Leak-free, 50/50-balanced multi-generator index (`28,186` train / `3,944` val / `4,641` test across DFD + video-disjoint Celeb-DF v2 + WildDeepfake + FakeAVCeleb `faces_aligned`; DFD test actors `02, 04, 07, 09` strictly held out), trained with YouTube-like `downscale_p=0.25` + `jpeg_quality=[30,90]` augmentation (best epoch `5`, early stop `9`, `val_auc = 0.9632`, `val_video_auc = 0.9774`).
  - **Before vs. After (`results/multidataset/before_vs_after.csv`, balanced Platt `a=0.972, b=-0.352`, band `[0.48, 0.59)` @ `target_acc=0.92`):**
    - `WildDeepfake`: frame AUC `0.6983 → 0.9569 (+0.2586)`, fake recall `11.5% → 88.2%`, video AUC `0.7813 → 0.9967`.
    - `Celeb-DF v2`: frame AUC `0.8027 → 0.9771 (+0.1744)`, fake recall `24.4% → 94.8%`, video AUC `0.8231 → 0.9881`.
    - `FakeAVCeleb`: frame AUC `0.6479 → 0.8356 (+0.1877)`, fake recall `5.9% → 61.8%`.
    - `DFD` (held-out 4 actors): frame AUC `0.9400`, frame recall `71.0% → 79.0%`, video AUC `0.9626`, video F1 `0.8439 → 0.8835` (`98.2%` video precision); extreme `0.25x` downscale robustness jumped `0.5850 → 0.8707` AUC (`results/multidataset/dfd_robustness/`).
    - `ALL` (`4,641` frames): frame AUC `0.8243 → 0.9618 (+0.1375)`, fake recall `32.7% → 88.5%`, precision `91.7%`, video AUC `0.8726 → 0.9802`.
  - **Deployed ONNX (`weights/looktwice.onnx` + `.json`, `66.83 MB`, `max |onnx - torch| = 3.0e-07`):** local CPU latency (`results/latency_multidataset.csv`) `mean 11.9 ms` / `p95 12.9 ms`; live YuNet + ONNX backend smoke test on all 10 downloaded held-out `/demo/` clips (`demo/clips/A` & `B`, `data/demo_answer_key.csv`, `results/app_verification/backend_multidata_smoke.json`) scored **`10/10` correct** (`5/5` real `p=0.030–0.211` → `authentic`, `5/5` fake `p=0.935–0.976` → `manipulated`), end-to-end 1080p server latency `mean 30.3 ms` / `p95 41.0 ms`.
- Next steps:
  - Marco: test reloaded Chrome extension on `/demo/` + YouTube, commit & push `marco/multidataset-upgrade` → PR to `main`.
  - Garren: live Chrome extension verification on `/demo/` + YouTube and save Chrome screenshots/logs.
  - Jason: Stage 6 user study (`demo/clips/A` & `B` already populated from test actors `02, 04, 07, 09`; answer key in `data/demo_answer_key.csv`) + SUS survey.
  - All three: complete `AI_USAGE_LOG.md` and write the final 10-chapter technical report.

## Repository conventions

- No comments or docstrings in code; explanations belong in READMEs and the report.
- Do not add AI attribution (Co-Authored-By lines or similar) to commits; commits are made under the team members' own git identities.
- Datasets, crops, `runs/`, `*.pt`, `*.onnx` and video files are git-ignored; only small result tables and figures in `results/` are committed.
