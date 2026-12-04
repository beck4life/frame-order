import { cpus } from 'node:os';
import path from 'node:path';
import sharp from 'sharp';

export const GRID_SIZE = 64;
const PIXELS = GRID_SIZE * GRID_SIZE;
const CHANNELS = 4; // Normalized Y, Cb, Cr, Sobel magnitude on normalized Y
export const FEATURE_DIM = PIXELS * CHANNELS;

const DEFAULT_WEIGHTS = {
  y: 0.25,
  cb: 0.25,
  cr: 0.25,
  edge: 0.45,
};

// Maximum 1D Sobel kernel gain is 4 (1+2+1); dividing by 8 brings edge
// magnitude onto a comparable scale with normalized luminance and chroma.
const INV_SOBEL_GAIN = 1 / 8;

/**
 * Computes a packed, pre-weighted perceptual feature descriptor for a single
 * 64x64 RGB buffer: normalized Y (zero mean, unit std), exposure-invariant
 * Cb/Cr (normalized by luminance std), and Sobel edge magnitude over norm Y.
 */
function encodeFrameDescriptor(rgbBuffer, outArray, outOffset, weights) {
  const yPlane = new Float32Array(PIXELS);
  const cbPlane = new Float32Array(PIXELS);
  const crPlane = new Float32Array(PIXELS);
  const cbOffset = outOffset + PIXELS;
  const crOffset = outOffset + PIXELS * 2;
  const edgeOffset = outOffset + PIXELS * 3;

  const inv255 = 1 / 255;
  const scaleY = weights.y / PIXELS;
  const scaleCb = weights.cb / PIXELS;
  const scaleCr = weights.cr / PIXELS;
  const scaleEdge = (weights.edge * INV_SOBEL_GAIN) / PIXELS;

  let sumY = 0;
  for (let p = 0, rgbIdx = 0; p < PIXELS; p += 1, rgbIdx += 3) {
    const r = rgbBuffer[rgbIdx] * inv255;
    const g = rgbBuffer[rgbIdx + 1] * inv255;
    const b = rgbBuffer[rgbIdx + 2] * inv255;

    // BT.601 YCbCr transform
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    const cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 0.5 * r - 0.418688 * g - 0.081312 * b;

    yPlane[p] = y;
    cbPlane[p] = cb;
    crPlane[p] = cr;
    sumY += y;
  }

  // Per-frame luminance normalization (zero mean, unit std) for exposure/flicker resilience
  const meanY = sumY / PIXELS;
  let sumSq = 0;
  for (let p = 0; p < PIXELS; p += 1) {
    const diff = yPlane[p] - meanY;
    yPlane[p] = diff;
    sumSq += diff * diff;
  }

  const stdY = Math.sqrt(sumSq / PIXELS);
  if (stdY > 1e-5) {
    const invStd = 1 / stdY;
    // Dividing chroma by clamped stdY cancels multiplicative exposure gain
    // while keeping solid/low-contrast frames numerically stable.
    const chromaNorm = 1 / Math.max(stdY, 0.05);
    const effScaleCb = scaleCb * chromaNorm;
    const effScaleCr = scaleCr * chromaNorm;

    for (let p = 0; p < PIXELS; p += 1) {
      const normY = yPlane[p] * invStd;
      yPlane[p] = normY;
      outArray[outOffset + p] = normY * scaleY;
      outArray[cbOffset + p] = cbPlane[p] * effScaleCb;
      outArray[crOffset + p] = crPlane[p] * effScaleCr;
    }
  } else {
    yPlane.fill(0);
    outArray.fill(0, outOffset, outOffset + PIXELS);
    for (let p = 0; p < PIXELS; p += 1) {
      outArray[cbOffset + p] = cbPlane[p] * scaleCb;
      outArray[crOffset + p] = crPlane[p] * scaleCr;
    }
  }

  // 3x3 Sobel gradient magnitude on normalized luminance (border remains 0)
  for (let row = 1; row < GRID_SIZE - 1; row += 1) {
    const rowUp = (row - 1) * GRID_SIZE;
    const rowMid = row * GRID_SIZE;
    const rowDn = (row + 1) * GRID_SIZE;

    for (let col = 1; col < GRID_SIZE - 1; col += 1) {
      const tl = yPlane[rowUp + col - 1];
      const tc = yPlane[rowUp + col];
      const tr = yPlane[rowUp + col + 1];
      const ml = yPlane[rowMid + col - 1];
      const mr = yPlane[rowMid + col + 1];
      const bl = yPlane[rowDn + col - 1];
      const bc = yPlane[rowDn + col];
      const br = yPlane[rowDn + col + 1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      outArray[edgeOffset + rowMid + col] = Math.hypot(gx, gy) * scaleEdge;
    }
  }
}

/**
 * Decodes PNG frames in bounded concurrent batches and extracts packed
 * perceptual descriptors into a contiguous Float32Array (N * FEATURE_DIM).
 */
export async function extractFeatures(dirPath, filenames, options = {}) {
  const count = filenames.length;
  const features = new Float32Array(count * FEATURE_DIM);
  if (count === 0) {
    return features;
  }

  const weights = { ...DEFAULT_WEIGHTS, ...options.weights };
  const defaultConcurrency = Math.min(16, Math.max(4, cpus().length));
  const concurrency = Math.min(count, options.concurrency ?? defaultConcurrency);

  let nextIndex = 0;

  async function worker() {
    while (true) {
      const idx = nextIndex;
      nextIndex += 1;
      if (idx >= count) return;

      const filePath = path.join(dirPath, filenames[idx]);
      const rgbBuffer = await sharp(filePath)
        .resize(GRID_SIZE, GRID_SIZE, { fit: 'fill' })
        .toColourspace('srgb')
        .removeAlpha()
        .raw()
        .toBuffer();

      encodeFrameDescriptor(rgbBuffer, features, idx * FEATURE_DIM, weights);
    }
  }

  const workers = Array.from({ length: concurrency }, () => worker());
  await Promise.all(workers);

  return features;
}

/**
 * Computes a flat symmetric N x N Float32Array pairwise weighted L1 distance
 * matrix from packed pre-weighted frame descriptors.
 */
export function computeDistanceMatrix(features, count, featureDim = FEATURE_DIM) {
  const dist = new Float32Array(count * count);

  for (let i = 0; i < count; i += 1) {
    const offI = i * featureDim;
    const rowI = i * count;

    for (let j = i + 1; j < count; j += 1) {
      const offJ = j * featureDim;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;

      for (let k = 0; k < featureDim; k += 4) {
        s0 += Math.abs(features[offI + k] - features[offJ + k]);
        s1 += Math.abs(features[offI + k + 1] - features[offJ + k + 1]);
        s2 += Math.abs(features[offI + k + 2] - features[offJ + k + 2]);
        s3 += Math.abs(features[offI + k + 3] - features[offJ + k + 3]);
      }

      const d = s0 + s1 + s2 + s3;
      dist[rowI + j] = d;
      dist[j * count + i] = d;
    }
  }

  return dist;
}
