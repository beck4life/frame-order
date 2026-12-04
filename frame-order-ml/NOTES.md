# Notes (Frame Order v2 — Hybrid CPU ML + Second-Order Solver + Arrow-of-Time)

## Approach & Architecture

This solution runs **100% offline (`--network none`)** and **CPU-only (no GPU)** inside a multi-stage `python:3.11-slim` Docker image. Build-time PyTorch/Transformers tooling is discarded in Stage 1; the runtime image ships only `onnxruntime` (CPU), `numpy`, `scipy`, `opencv-python-headless`, `Pillow`, and three compact ONNX models totaling **28.8 MB**:

1. **Hybrid Feature Extraction (`src/features.py`)**:
   - Loads PNGs in parallel threads, normalizing RGB, RGBA (alpha stripped), and 1-channel grayscale images to uniform 3-channel sRGB bounded at `224×224` working resolution to control memory on HD videos.
   - **Multi-scale exposure-invariant perceptual descriptors**: `32×32` fine + `16×16` coarse BT.601 YCbCr with per-frame zero-mean/unit-std luminance normalization, luminance-std-normalized chroma (`Cb/Cr` divided by `max(stdY, 0.05)` to cancel affine exposure flicker), and Gaussian-smoothed Sobel edges.
   - **Semantic ONNX CPU embeddings**: FP32 `MobileNetV3-Small` feature trunk (`3.72 MB`, batch-order invariant) producing L2-normalized 576-d vectors, fused via median-NN scale normalization (`88%` perceptual + `12%` semantic, gated by an SNR check so flat synthetic scenes never amplify noise).
2. **Scalable Second-Order Open TSP Solver (`src/solver.py`)**:
   - Deterministic representative-based static deduplication (`D < eps`) with consecutive reinsertion.
   - Exact Held-Karp bitmask DP for `M <= 15` unique frames.
   - For `M > 15`: dual-candidate construction combining **k-NN Multi-Fragment (Union-Find)** refined by k-NN-pruned open-path **2-opt**, **Or-opt (1, 2, 3)**, and **Iterated Local Search (Double-Bridge)** with **bidirectional momentum-guided chain construction** (`V_pred = 2*V_curr - V_prev`) evaluated under a scene-cut-masked combined 1st-order + 2nd-order acceleration objective.
3. **Offline CPU Arrow-of-Time Ensemble (`src/orientation.py`)**:
   - Strictly decides between keeping the reconstructed sequence `S` or reversing `S` as a whole (`1 → N`), never mutating internal ordering:
     - **Digit/counter monotonicity (`mnist_12.onnx`, `26.1 KB`)**: zero-hardcoding high-contrast glyph classifier with Spearman monotonicity check (reliably orients numbered sequences such as `examples/digits/` to `1 → 5`).
     - **Quantized temporal video classifier (`videomae_ssv2_int8.onnx`, `25.06 MB`, from `MCG-NJU/videomae-small-finetuned-ssv2`)**: scores 2 sampled 16-frame clips inside continuous shots forward vs. reversed via confidence/entropy sharpness and causal Something-Something v2 physical action mass.
     - **Optical-flow physics (OpenCV Farneback)**: strictly time-antisymmetric gravitational power (`v_y * a_y`) and foreground radial divergence/dispersion, plus a weak dark fade-in tie-breaker.
4. **Strict Output Validation (`src/main.py`)**:
   - Enforces exact length and set bijection against input `.png` filenames before emitting one filename per line to `stdout`. All diagnostics and errors go exclusively to `stderr`.

## What I Tried & Tuned

- **Dynamic INT8 Batch Jitter in MobileNetV3**: Dynamically quantizing `MobileNetV3-Small` introduced batch-dependent activation scaling when frames were shuffled, degrading linear-pan adjacency from `99%` to `54%`. Switching `MobileNetV3-Small` to FP32 (`3.72 MB`) eliminated batch-order noise completely and restored `100.0%` adjacency.
- **Time-Antisymmetric Gravity Metric**: Raw vertical acceleration `a_y` is *even* under time reversal (`t -> -t`), so both falling-downward and reversed-rising-upward yielded `+g`. Replacing it with gravitational power `v_y * a_y` made the signal strictly antisymmetric (`+` when falling and speeding up, `-` when rising and slowing down).
- **Bidirectional Momentum Chain & `p75` Cut Threshold**: Growing momentum chains bidirectionally from interior seeds and computing the scene-cut threshold from the 75th percentile of positive edges lifted cyclic back-and-forth adjacency from **25.5% (v1)** to **98.0% (v2)**.

## Benchmark Results (v2 vs. v1 Baseline)

Measured locally with `tests/benchmark.py` (CPU-only, isolated child-process `maxRSS` per scenario):

| Scenario | Frames | v1 Adj (%) | v2 Adj (%) | v2 Signed Tau | v2 \|Tau\| | Forward OK | v2 Time (s) | v2 Peak RAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1. `examples/digits` | 5 | 100.0% | **100.0%** | **+1.000** | 1.000 | **Yes** | 0.041 | 168.9 |
| 2. Smooth linear pan | 200 | 100.0% | **100.0%** | -1.000 | 1.000 | No | 2.651 | 817.2 |
| 3. 3 abrupt scene cuts | 300 | 99.0% | **99.0%** | +0.251 | 0.251 | Yes | 3.875 | 819.4 |
| 4. Cyclic back-and-forth | 150 | 25.5% | **98.0%** | -0.988 | 0.988 | No | 2.640 | 814.0 |
| 5. Static + flicker/noise | 200 | 97.5% | **97.5%** | -0.992 | 0.992 | No | 2.736 | 816.8 |
| 6. Gravity free-fall | 60 | — | **86.4%** | **+0.985** | 0.985 | **Yes** | 1.939 | 738.4 |
| 7. Expanding radial burst | 60 | — | **96.6%** | **+0.999** | 0.999 | **Yes** | 2.020 | 739.3 |
| 8. Real video (`386675_medium`) | 440 | 100.0% | **100.0%** | **+1.000** | 1.000 | **Yes** | 5.907 | 1013.0 |

## Where It Still Goes Wrong (Limitations)

1. **Strictly Time-Reversible Videos**: Synthetic constant-velocity pans (Scenarios 2, 4, 5) and real clips with no asymmetric physics or causal human/object actions have no physical cue distinguishing forward from reverse playback, so orientation remains inherently ~50/50 on reversible scenes.
2. **Ordering Across Disjoint Abrupt Scene Cuts**: Internal shot adjacency reaches `99.0%`, but relative ordering and orientation across visually unrelated shots remain arbitrary (`|Tau| = 0.251`).
3. **Completely Static Blocks**: Identical frames collapsed during deduplication have no visual signal to distinguish their internal chronological order.
4. **Higher Memory Footprint than Pure-Pixel v1**: Loading ONNX Runtime + VideoMAE-Small INT8 raises peak RSS to ~740–1010 MB (vs. ~108 MB in v1), though it remains well within standard CPU container limits.
