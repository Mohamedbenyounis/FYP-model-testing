# FYP-model-testing

This repository compares face detection and face recognition pipelines for a Smart CCTV scenario on fixed hardware.

## Reproducibility (Run Everything From Zero)

Use this exact order to reproduce the full experiment set.

### 0) Environment setup

```bash
python -m venv venv
# Windows PowerShell
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy opencv-python insightface onnxruntime mtcnn keras-facenet matplotlib scikit-image kagglehub scipy pandas
```

### 1) Detection experiments (WIDER FACE subset)

```bash
python scripts/make_splits.py
python main.py --detector scrfd --sweep-thresholds
python scripts/sweep_scrfd_preprocessing.py --split val
python scripts/sweep_scrfd_nms.py --split val
python scripts/sweep_scrfd_multiscale.py --split val
python scripts/sweep_scrfd_sizeaware_filters.py --split val
python scripts/eval_final_config.py --split test
python scripts/error_analysis_scrfd.py
```

### 2) Recognition benchmark (VGGFace2 subset)

```bash
python scripts/index_vggface2_subset.py --dataset_root <PATH_TO_VGGFACE2> --max_ids 50 --max_imgs_per_id 15 --seed 42
python scripts/make_vggface2_subset_splits.py --seed 42 --val_ratio 0.8 --gallery_per_id 3

python scripts/extract_embeddings_recog.py --model arcface --split val --device cpu
python scripts/extract_embeddings_recog.py --model arcface --split test --device cpu
python scripts/extract_embeddings_recog.py --model facenet --split val --device cpu
python scripts/extract_embeddings_recog.py --model facenet --split test --device cpu

python scripts/benchmark_recognition_models.py
python scripts/sweep_arcface_refinements.py --split val
python scripts/eval_arcface_final.py --split test
python scripts/audit_recognition_pipeline.py
```

### 3) External verification benchmarks

```bash
python scripts/download_benchmark_pack.py

python scripts/extract_pair_embeddings.py --model arcface --benchmark cplfw
python scripts/extract_pair_embeddings.py --model arcface --benchmark calfw
python scripts/extract_pair_embeddings.py --model arcface --benchmark agedb30
python scripts/extract_pair_embeddings.py --model arcface --benchmark lfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark cplfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark calfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark agedb30
python scripts/extract_pair_embeddings.py --model facenet --benchmark lfw

python scripts/eval_benchmark_verification.py --model arcface --benchmark cplfw
python scripts/eval_benchmark_verification.py --model arcface --benchmark calfw
python scripts/eval_benchmark_verification.py --model arcface --benchmark agedb30
python scripts/eval_benchmark_verification.py --model arcface --benchmark lfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark cplfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark calfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark agedb30
python scripts/eval_benchmark_verification.py --model facenet --benchmark lfw

python scripts/summarize_benchmarks.py
```

### 4) ChokePoint end-to-end CCTV pipeline

```bash
python scripts/chokepoint_prepare.py --data_root "<PATH_TO_ZENODO_ARCHIVES>" --out_root data/chokepoint --extract
python scripts/chokepoint_index.py --data_root data/chokepoint/raw --out data/chokepoint/index.csv
python scripts/chokepoint_split.py --index data/chokepoint/index.csv --seed 42 --val_ratio 0.8 --max_ids 30 --max_frames_per_id 100
python scripts/chokepoint_watchlist.py --split_dir data/chokepoint/splits --seed 42 --watchlist_ids 10 --gallery_frames_per_id 5

# Detector pipeline
python scripts/eval_chokepoint_pipeline.py --mode val --input_mode detector --selection_mode largest
python scripts/chokepoint_tune_threshold.py --val_decisions results/chokepoint/detector_val_decisions.csv --far_target 0.01
python scripts/eval_chokepoint_pipeline.py --mode test --input_mode detector --selection_mode largest --thresholds results/chokepoint/thresholds.json

# GT-aligned pipeline (comparison)
python scripts/eval_chokepoint_pipeline.py --mode val --input_mode gt
python scripts/eval_chokepoint_pipeline.py --mode test --input_mode gt --thresholds results/chokepoint/thresholds.json

# Metrics + comparison
python scripts/chokepoint_metrics.py --detector_val results/chokepoint/detector_val_decisions.csv --detector_test results/chokepoint/detector_test_decisions.csv --gt_val results/chokepoint/gt_val_decisions.csv --gt_test results/chokepoint/gt_test_decisions.csv --thresholds results/chokepoint/thresholds.json
python scripts/compare_experiments.py
```

### Important note (clean reproducibility commits)

To keep commits reproducible and lightweight, commit code and docs only.
Do not commit generated outputs under `results/`, cached arrays under `embeddings/`, or `__pycache__/` folders.

## SCRFD Threshold Sweep
To optimize the SCRFD confidence threshold for high precision, run the sweep script:

```bash
python main.py --detector scrfd --sweep-thresholds
```

This will:
1. Evaluate thresholds from 0.20 to 0.60.
2. Save detailed metrics to `results/scrfd_threshold_sweep.csv`.
3. Save the best threshold (Max Recall with Precision ≥ 0.98) to `results/scrfd_threshold_best.json`.

## SCRFD Preprocessing Sweep
To find the best preprocessing method (None, CLAHE, Gamma Correction) combined with the optimal threshold:

```bash
python scripts/sweep_scrfd_preprocessing.py
```

This will:
1. Iterate through preprocessing modes: `none`, `clahe`, `gamma_0.7`, `gamma_1.3`.
2. For each, run the threshold sweep (0.20 - 0.60).
3. Save all results to `results/scrfd_preprocess_sweep.csv`.
4. Output the overall best configuration to `results/scrfd_preprocess_best.json`.

## SCRFD NMS & Multiscale Sweeps ("Under the Bonnet")
To optimize NMS matching and multi-scale inference:

**Part A: NMS IoU Sweep**
Evaluate NMS IoU thresholds (0.30, 0.40, 0.50) combined with confidence threshold sweep.
```bash
python scripts/sweep_scrfd_nms.py
```
Output: `results/scrfd_nms_sweep.csv`, `results/scrfd_nms_best.json`

**Part B: Multi-scale Sweep**
Evaluate image pyramid modes (Single Scale, Pyramid 1.0+0.75, Pyramid 1.0+0.50).
```bash
python scripts/sweep_scrfd_multiscale.py
```
Output: `results/scrfd_multiscale_sweep.csv`, `results/scrfd_multiscale_best.json`

## SCRFD Error Analysis (Andrew Ng Style)
To perform a deep error analysis comparing the **Baseline** (Single Scale 1.0) vs **Best** (Pyramid 1.0+0.50):

```bash
python scripts/error_analysis_scrfd.py
```

This will:
1. Run both configurations on the test set.
2. Automatically categorize errors (FP/FN) into slices:
   - **small_face**: Area < 30x30 px
   - **crowd**: 10+ faces in image
   - **occlusion_or_partial**: Touching image boundary
   - **blur**: High Laplacian variance
   - **low_contrast**: Low grayscale stddev
3. Save annotated example images for FPs and FNs in `results/error_analysis/`.
4. Generate a comparative report `results/error_analysis/comparison.md`.

## SCRFD Size-Aware Thresholding + Sanity Filters Sweep
To evaluate "Bonnet" refinements (Size-Aware Thresholds + Sanity Filters) using Multi-scale (1.0 + 0.50):

```bash
python scripts/sweep_scrfd_sizeaware_filters.py
```

This will:
1. Sweep thresholds (0.20-0.60) across 4 variants: Baseline, SizeAware, Filters, SizeAware+Filters.
2. Output results to `results/scrfd_sizeaware_filters_sweep.csv`.
3. Save best config (Precision ≥ 0.98) to `results/scrfd_sizeaware_filters_best.json`.

---

## Validation vs Test Evaluation (Proper Academic Methodology)

To avoid **selection bias** when tuning hyperparameters, we use an **80/20 validation/test split**:
- **Validation (80%)**: Used for all hyperparameter sweeps (threshold, preprocessing, NMS, multiscale, size-aware).
- **Test (20%)**: Held-out for final, unbiased evaluation after selecting the best configuration.

### Step 1: Generate Deterministic Splits
```bash
python scripts/make_splits.py
```
This creates:
- `splits/val.txt` - 80% of images for tuning
- `splits/test.txt` - 20% of images for final evaluation

The split is **deterministic** (seed=42) ensuring reproducibility.

### Step 2: Run Sweeps on Validation Set
All sweep scripts support the `--split` argument:
```bash
python scripts/sweep_scrfd_preprocessing.py --split val
python scripts/sweep_scrfd_nms.py --split val
python scripts/sweep_scrfd_multiscale.py --split val
python scripts/sweep_scrfd_sizeaware_filters.py --split val
```
Use `--split val` during hyperparameter tuning to avoid peeking at the test set.

Each sweep now saves results to split-specific files, for example:
- `results/scrfd_nms_sweep_val.csv`
- `results/scrfd_nms_sweep_test.csv`
- `results/scrfd_nms_best_val.json`
- `results/scrfd_nms_best_test.json`

### Step 3: Final Evaluation on Test Set
After selecting the best configuration from validation sweeps, evaluate once on the held-out test set:
```bash
python scripts/eval_final_config.py --split test
```
This gives an unbiased estimate of real-world performance.

### Split Options
| Option | Description |
|--------|-------------|
| `--split val` | Evaluate on 80% validation images only |
| `--split test` | Evaluate on 20% held-out test images only |
| `--split all` | Evaluate on all images (default, for backwards compatibility) |

---

## Recognition Model Benchmark (Stage 1)

Baseline comparison of **ArcFace** (InsightFace buffalo_s) vs **FaceNet** (keras_facenet) on a small VGGFace2 subset. No tuning -- pure off-the-shelf model comparison.

### Step 1: Index a VGGFace2 Subset
```bash
python scripts/index_vggface2_subset.py --dataset_root <PATH_TO_VGGFACE2> --max_ids 50 --max_imgs_per_id 15 --seed 42
```
Creates `data/vggface2_subset_index.csv` (50 identities, up to 15 images each).

### Step 2: Create Identity-Level Val/Test + Gallery/Probe Splits
```bash
python scripts/make_vggface2_subset_splits.py --seed 42 --val_ratio 0.8 --gallery_per_id 3
```
Creates identity-disjoint splits with 3 gallery images per identity and the rest as probes.

### Step 3: Extract Embeddings (Both Models)
```bash
python scripts/extract_embeddings_recog.py --model arcface --split val --device cpu
python scripts/extract_embeddings_recog.py --model arcface --split test --device cpu
python scripts/extract_embeddings_recog.py --model facenet --split val --device cpu
python scripts/extract_embeddings_recog.py --model facenet --split test --device cpu
```
Cached in `embeddings/` as `.npz` files. Use `--force` to re-extract.

### Step 4: Run Benchmark
```bash
python scripts/benchmark_recognition_models.py
```
Reports per model:
- **1:N Identification**: Rank-1 and Rank-5 accuracy
- **1:1 Verification**: TAR @ FAR=1% (threshold selected on val, frozen for test)
- Face detection failure counts

Results saved to `results/recog_benchmark_val.json` and `results/recog_benchmark_test.json`.

---

## Recognition Refinements (ArcFace Stage 2)

ArcFace was selected as the best recognition model in Stage 1. Stage 2 explores inference-time refinements **without any retraining**:

| Experiment | Description |
|---|---|
| **A – Gallery aggregation** | mean (baseline), median, topk_mean |
| **B – Alignment toggle** | aligned vs unaligned (if InsightFace supports) |
| **C – Multi-FAR verification** | TAR at FAR = 0.1 %, 1 %, 5 % |
| **D – Preprocessing** | CLAHE, gamma 0.7 / 1.3 (optional, default OFF) |

### Step 1: Run Refinement Sweep on VAL
```bash
python scripts/sweep_arcface_refinements.py --split val
```
Optional flags: `--run_preprocessing` to also sweep CLAHE / gamma, `--topk_k 2`.

Outputs:
- `results/arcface_refinements_val.csv`  — all variant metrics
- `results/arcface_best_variant.json`    — best variant + frozen thresholds

### Step 2: Evaluate Best Variant on TEST
```bash
python scripts/eval_arcface_final.py --split test
```
Loads the frozen best variant from `results/arcface_best_variant.json` and evaluates once on TEST.

Outputs:
- `results/arcface_final_test.json`  — full result
- `results/arcface_final_test.csv`   — single-row for reporting

---

## External Verification Benchmarks (AgeDB-30 / CALFW / CPLFW)

Evaluate ArcFace and FaceNet on **harder** external benchmarks with predefined verification pairs (6 000 pairs each):

| Benchmark | Challenge | Pairs |
|---|---|---|
| **CPLFW** | Cross-pose | 6 000 |
| **CALFW** | Cross-age | 6 000 |
| **AgeDB-30** | Age variation | 6 000 |
| **LFW** | Sanity check | 6 000 |

Images are pre-aligned 112×112 from Kaggle: `yakhyokhuja/agedb-30-calfw-cplfw-lfw-aligned-112x112`.

### Step 1: Download & Index
```bash
python scripts/download_benchmark_pack.py
```
Downloads via `kagglehub` and creates `data/benchmarks/<benchmark>_index.csv` with columns: `pair_id, img1_path, img2_path, label`.

### Step 2: Extract Pair Embeddings
```bash
python scripts/extract_pair_embeddings.py --model arcface --benchmark cplfw
python scripts/extract_pair_embeddings.py --model arcface --benchmark calfw
python scripts/extract_pair_embeddings.py --model arcface --benchmark agedb30
python scripts/extract_pair_embeddings.py --model arcface --benchmark lfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark cplfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark calfw
python scripts/extract_pair_embeddings.py --model facenet --benchmark agedb30
python scripts/extract_pair_embeddings.py --model facenet --benchmark lfw
```
Saves to `embeddings/benchmarks/<benchmark>/<model>_pairs.npz`.

### Step 3: Evaluate Verification
```bash
python scripts/eval_benchmark_verification.py --model arcface --benchmark cplfw
python scripts/eval_benchmark_verification.py --model arcface --benchmark calfw
python scripts/eval_benchmark_verification.py --model arcface --benchmark agedb30
python scripts/eval_benchmark_verification.py --model arcface --benchmark lfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark cplfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark calfw
python scripts/eval_benchmark_verification.py --model facenet --benchmark agedb30
python scripts/eval_benchmark_verification.py --model facenet --benchmark lfw
```
Outputs per benchmark/model: `results/benchmarks/<benchmark>/<model>_metrics.json`, `<model>_roc.csv`, `<model>_roc.png`.

### Step 4: Summary Table
```bash
python scripts/summarize_benchmarks.py
```
Produces `results/benchmarks/summary.csv` and `results/benchmarks/summary.md` with TAR@FAR, EER, AUC for all combinations.

---

## ChokePoint End-to-End CCTV Evaluation

Full pipeline evaluation: Frame → SCRFD detection → alignment → ArcFace embedding → watchlist match → alert decision.
Uses the [ChokePoint dataset](https://zenodo.org/records/2545233) (Portal 1, Sessions 1–2).

**Config:** SCRFD (buffalo_s, det_size=640, conf=0.45) · ArcFace (buffalo_s, align on) · Cosine similarity · Mean gallery template.

### Step 0: Extract Archives

```bash
python scripts/chokepoint_prepare.py --data_root "C:\Users\Mohamed\zenodo" --out_root data/chokepoint --extract
```

### Step 1: Build Frame-Level Index

```bash
python scripts/chokepoint_index.py --data_root data/chokepoint/raw --out data/chokepoint/index.csv
```

### Step 2: Create Val/Test Splits (Identity-Level)

```bash
python scripts/chokepoint_split.py --index data/chokepoint/index.csv --seed 42 --val_ratio 0.8 --max_ids 30 --max_frames_per_id 100
```

Adjust `--max_ids` and `--max_frames_per_id` to speed up runs.

### Step 3: Build Watchlists

```bash
python scripts/chokepoint_watchlist.py --split_dir data/chokepoint/splits --seed 42 --watchlist_ids 10 --gallery_frames_per_id 5
```

### Step 4: Run Pipeline on VAL (Raw Scores)

```bash
python scripts/eval_chokepoint_pipeline.py --mode val --input_mode detector --selection_mode largest
```

### Step 5: Tune Threshold on VAL

```bash
python scripts/chokepoint_tune_threshold.py --val_decisions results/chokepoint/detector_val_decisions.csv --far_target 0.01
```

### Step 6: Run Pipeline on TEST (Frozen Threshold)

```bash
python scripts/eval_chokepoint_pipeline.py --mode test --input_mode detector --selection_mode largest --thresholds results/chokepoint/thresholds.json
```

### Step 7: Compute Metrics & Plot

```bash
python scripts/chokepoint_metrics.py --detector_val results/chokepoint/detector_val_decisions.csv --detector_test results/chokepoint/detector_test_decisions.csv --gt_val results/chokepoint/gt_val_decisions.csv --gt_test results/chokepoint/gt_test_decisions.csv --thresholds results/chokepoint/thresholds.json
```

Produces `results/chokepoint/metrics_detector_val.json`, `metrics_detector_test.json`, `metrics_gt_val.json`, `metrics_gt_test.json`, and `threshold_curve.png`.
