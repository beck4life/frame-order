# Notes

## Approach & Architecture

The solution replaces the placeholder reverse-alphabetical script with a CPU-only, offline **Node.js 22** (ESM) pipeline using `sharp` (`libvips`) as the sole external dependency and typed arrays (`Float32Array`) for all numerical work:

1. **CLI Ingestion & Strict Validation (`src/main.js`)**:
   - Filters strictly for `.png` files, short-circuits trivial inputs (`N <= 2`), orchestrates feature extraction and solving, and verifies that the reconstructed sequence is an exact bijection (no duplicates, no omissions) of the input `.png` files before emitting one filename per line to `stdout`. All diagnostics/errors go exclusively to `stderr`.
2. **Perceptual Feature Extraction (`src/features.js`)**:
   - Decodes and resizes frames in bounded concurrent batches to `64x64` sRGB (alpha removed, `fit: 'fill'`, ensuring grayscale PNGs expand cleanly to 3 RGB channels).
   - Converts RGB to BT.601 **YCbCr**, normalizes luminance `Y` per frame to zero mean and unit standard deviation, normalizes chroma (`Cb`, `Cr`) by the frame's luminance standard deviation to cancel both additive brightness offsets and multiplicative exposure flicker, and computes `3x3` **Sobel** gradient magnitudes over normalized luminance for structural edge cues.
   - Packs all four pre-weighted planes into a contiguous `Float32Array` and computes a flat symmetric `N x N` weighted `L1` distance matrix with a 4x-unrolled inner loop.
3. **Static Deduplication & Open TSP Solver (`src/solver.js`)**:
   - Clusters near-identical static frames (`D(i, j) < epsilon`) against deterministic cluster representatives (avoiding transitive chaining across slow pans) and reinserts clustered duplicates consecutively after solving.
   - Solves small sequences (`M <= 15` unique frames) **exactly** via Held-Karp bitmask dynamic programming.
   - Solves larger sequences (`M > 15`) with **Multi-Fragment (Greedy Edge Insertion)** guarded by Union-Find (forbidding premature cycles and vertices of degree > 2), refined by interleaved open-path **2-opt** (including endpoint reversals) and **Or-opt** (relocating blocks of size 1, 2, and 3 in forward and reversed orientations) under a 2-second time budget.

## What I Tried & Tuned

- **Sobel Kernel Gain Scaling**: Raw Sobel magnitudes over unit-variance luminance were ~4–6x larger than luminance/chroma channels, which caused digit stroke shapes in `examples/digits/` to outweigh the background color gradient. Dividing Sobel magnitudes by the kernel gain (`8`) restored balanced multi-channel weighting and recovered `1→5` cleanly.
- **Exposure-Invariant Chroma Normalization**: Under synthetic multiplicative exposure flicker (`±20%` gain + `±18` brightness offset + pixel noise), normalizing only `Y` left `Cb/Cr` sensitive to gain shifts (74.4% adjacency, `|Tau| = 0.023`). Dividing `Cb` and `Cr` by `max(stdY, 0.05)` cancels affine exposure shifts analytically, lifting accuracy on that scenario to **97.5% adjacency** and **`|Tau| = 0.992`**.

## Benchmark Results

Measured locally with `node tests/benchmark.js` (synthetic `160x90` PNG frames generated via `sharp`, CPU-only, isolated child process `maxRSS` per scenario):

| Scenario | Frames | Adjacency (%) | \|Kendall's Tau\| | Time (s) | Peak RAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. `examples/digits` | 5 | 100.0% | 1.000 | 0.019 | 68.0 |
| 2. Smooth linear pan | 200 | 100.0% | 1.000 | 0.405 | 100.3 |
| 3. 3 abrupt scene cuts | 300 | 99.0% | 0.251 | 0.803 | 107.7 |
| 4. Cyclic back-and-forth | 150 | 25.5% | 0.000 | 0.252 | 88.1 |
| 5. Static + flicker/noise | 200 | 97.5% | 0.992 | 0.404 | 100.3 |

## Where It Still Goes Wrong (Limitations)

1. **Arrow of Time (`1→N` vs `N→1`)**: Because pairwise visual distance is symmetric (`D(i, j) == D(j, i)`), the solver cannot distinguish forward playback from exact reverse playback without physical/semantic priors (e.g., gravity, optical-flow entropy, or pretrained temporal classifiers).
2. **Ordering Across Abrupt Scene Cuts**: Multi-Fragment and local search reconstruct individual continuous shots with near-100% internal adjacency (99.0% on the 300-frame, 4-shot benchmark), but the relative order and orientation between visually disjoint shots remain arbitrary (`|Tau| = 0.251`).
3. **Cyclic / Back-and-Forth Motion**: When an object or camera retraces the exact same visual states in reverse, first-order pairwise similarity pairs matching forward and return frames together, causing interleaving (`25.5%` adjacency). Disambiguating overlapping trajectories would require second-order motion continuity (velocity/optical-flow consistency).
4. **Completely Static Scenes**: Identical frames collapsed during deduplication have no visual signal to distinguish their internal chronological order within a static block.
