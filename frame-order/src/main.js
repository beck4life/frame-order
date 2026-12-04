import { readdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { computeDistanceMatrix, extractFeatures, FEATURE_DIM } from './features.js';
import { solveFrameOrder } from './solver.js';

/**
 * Validates that orderedFilenames is an exact permutation (bijection) of
 * inputFilenames before anything is emitted to stdout.
 */
function assertExactPermutation(inputFilenames, orderedFilenames) {
  if (orderedFilenames.length !== inputFilenames.length) {
    throw new Error(
      `Permutation length mismatch: expected ${inputFilenames.length}, got ${orderedFilenames.length}`,
    );
  }

  const expected = new Set(inputFilenames);
  const seen = new Set();

  for (const name of orderedFilenames) {
    if (!expected.has(name)) {
      throw new Error(`Unexpected frame name in output: ${name}`);
    }
    if (seen.has(name)) {
      throw new Error(`Duplicate frame name in output: ${name}`);
    }
    seen.add(name);
  }
}

/**
 * Lists PNG files in dirPath, estimates their chronological order, validates
 * exact permutation integrity, and returns the ordered base filenames.
 */
export async function orderFrames(dirPath, options = {}) {
  const entries = readdirSync(dirPath, { withFileTypes: true });
  const filenames = entries
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith('.png'))
    .map((entry) => entry.name)
    .sort();

  const count = filenames.length;
  if (count <= 2) {
    return filenames;
  }

  const features = await extractFeatures(dirPath, filenames, options.features);
  const distMatrix = computeDistanceMatrix(features, count, FEATURE_DIM);
  const orderedIndices = solveFrameOrder(distMatrix, count, options.solver);
  const orderedFilenames = orderedIndices.map((idx) => filenames[idx]);

  assertExactPermutation(filenames, orderedFilenames);
  return orderedFilenames;
}

async function runCli() {
  const dirPath = process.argv[2] ?? '/frames';
  const ordered = await orderFrames(dirPath);
  if (ordered.length > 0) {
    process.stdout.write(`${ordered.join('\n')}\n`);
  }
}

const isDirectExecution =
  process.argv[1] &&
  pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isDirectExecution) {
  runCli().catch((err) => {
    process.stderr.write(`frame-order error: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exitCode = 1;
  });
}
