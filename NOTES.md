# Notes

## Approach

This solution runs **100% offline (`--network none`)** and **CPU-only** in a multi-stage `python:3.11-slim` Docker image. Heavy build tools (PyTorch/Transformers) are only used at image build time to export three compact ONNX models (~28.8 MB total). The final runtime image only ships `onnxruntime`, `numpy`, `scipy`, `opencv-python-headless`, `Pillow`, and the exported models.

The pipeline has four steps:

1. **Feature Extraction (`src/features.py`)**:
   - Loads PNGs in parallel, normalizes RGB/RGBA/grayscale inputs to 3-channel sRGB (capped at `224x224` to keep memory under control on HD videos).
   - Builds multi-scale perceptual descriptors (`32x32` + `16x16` YCbCr with per-frame luminance normalization, exposure-invariant chroma, and Sobel edges) and blends them with FP32 `MobileNetV3-Small` embeddings (`88%` perceptual / `12%` semantic, gated by an SNR check).
2. **Sequence Reconstruction (`src/solver.py`)**:
   - Collapses near-identical static frames up front and reinserts them consecutively after solving.
   - Uses exact Held-Karp DP for small videos (`<= 15` unique frames).
   - For larger videos, combines k-NN Multi-Fragment + local search (`2-opt`, `Or-opt`, Double-Bridge ILS) with a bidirectional momentum-guided chain (`V_pred = 2*V_curr - V_prev`) so overlapping back-and-forth motion stays coherent.
3. **Start-to-End Orientation (`src/orientation.py`)**:
   - Strictly decides whether to keep the reconstructed order `S` or reverse it as a whole (`1 → N`), without altering internal order:
     - **Digit/counter check (`mnist_12.onnx`)**: detects monotonic numbered frames (e.g., `examples/digits/`).
     - **Temporal action model (`videomae_ssv2_int8.onnx`)**: scores sampled 16-frame clips forward vs. reversed using Something-Something v2 causal motion cues.
     - **Optical-flow physics (Farneback)**: checks time-antisymmetric gravitational power (`v_y * a_y`) and radial dispersion, plus a weak dark fade-in tie-breaker.
4. **Output Validation (`src/main.py`)**:
   - Verifies the final list is an exact 1-to-1 match with the input `.png` files before printing one filename per line to `stdout` (all logs/errors go to `stderr`).

## What I Tried

- **Pure visual/algorithmic baseline first**: I initially built a lightweight version using only exposure-invariant visual similarity and open-path TSP. It was very fast and ordered frames reliably, but because visual distance is symmetric (`D(A, B) == D(B, A)`), it had no way to confirm which end was the beginning and which was the end. That motivated adding the offline ML + physics orientation stage here.
- **Avoiding MobileNetV3 INT8 batch jitter**: Dynamically quantizing `MobileNetV3-Small` caused batch-dependent activation shifts when input frames were shuffled, dropping linear-pan adjacency from `99%` to `54%`. Keeping `MobileNetV3-Small` in FP32 (`3.72 MB`) fixed the issue completely (`100%` adjacency).
- **Making gravity time-antisymmetric**: Plain vertical acceleration `a_y` looks the same forward and reversed. Switching to gravitational power (`v_y * a_y`) made falling vs. rising cleanly distinguishable.
- **Handling back-and-forth motion**: Growing momentum chains bidirectionally from interior seeds raised cyclic back-and-forth adjacency from `25.5%` (pure 1st-order baseline) to `98.0%`.

## Benchmarks

Measured locally with `tests/benchmark.py` (CPU-only, isolated child-process `maxRSS`):

| Scenario | Frames | Adjacency | Signed Tau | \|Tau\| | Forward OK | Time (s) | Peak RAM (MB) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1. `examples/digits` | 5 | 100.0% | +1.000 | 1.000 | Yes | 0.041 | 168.9 |
| 2. Smooth linear pan | 200 | 100.0% | -1.000 | 1.000 | No | 2.651 | 817.2 |
| 3. 3 abrupt scene cuts | 300 | 99.0% | +0.251 | 0.251 | Yes | 3.875 | 819.4 |
| 4. Cyclic back-and-forth | 150 | 98.0% | -0.988 | 0.988 | No | 2.640 | 814.0 |
| 5. Static + flicker/noise | 200 | 97.5% | -0.992 | 0.992 | No | 2.736 | 816.8 |
| 6. Gravity free-fall | 60 | 86.4% | +0.985 | 0.985 | Yes | 1.939 | 738.4 |
| 7. Expanding radial burst | 60 | 96.6% | +0.999 | 0.999 | Yes | 2.020 | 739.3 |
| 8. Real video (`386675_medium`) | 440 | 100.0% | +1.000 | 1.000 | Yes | 5.907 | 1013.0 |

## Where It Still Goes Wrong

- **Time-reversible clips**: Smooth constant-velocity camera pans or simple symmetric motion have no real physical or semantic arrow of time, so forward vs. reverse orientation is still roughly 50/50 on those.
- **Disjoint abrupt scene cuts**: Frames within each continuous shot are grouped cleanly (`99.0%` adjacency on the 4-shot test), but the relative order and direction of completely unrelated shots remain arbitrary (`|Tau| = 0.251`).
- **Completely static segments**: Identical frames collapsed during deduplication have no visual signal to recover their exact internal order.
- **Memory usage**: Loading ONNX Runtime and the quantized VideoMAE model uses ~740–1010 MB peak RAM—heavier than a pure-pixel solver, though still comfortable on standard CPU containers.

## Resume

My resume is included at the top level of this repository as [`RESUME.pdf`](./RESUME.pdf).
