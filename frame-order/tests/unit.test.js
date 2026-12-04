import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

import { solveFrameOrder } from '../src/solver.js';
import { orderFrames } from '../src/main.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');
const MAIN_SCRIPT = path.join(PROJECT_ROOT, 'src', 'main.js');
const DIGITS_DIR = path.join(PROJECT_ROOT, 'examples', 'digits');

const EXPECTED_DIGITS_FORWARD = [
  '27cecfd2.png',
  '4e8585ae.png',
  '79e53b10.png',
  'c93f39e4.png',
  '914dc7bc.png',
];
const EXPECTED_DIGITS_REVERSE = [...EXPECTED_DIGITS_FORWARD].reverse();

function computePathCost(distMatrix, n, order) {
  let cost = 0;
  for (let i = 0; i < order.length - 1; i += 1) {
    cost += distMatrix[order[i] * n + order[i + 1]];
  }
  return cost;
}

function assertValidPermutation(order, n) {
  assert.equal(order.length, n, `Expected length ${n}, got ${order.length}`);
  const seen = new Set(order);
  assert.equal(seen.size, n, 'Order contains duplicate indices');
  for (const idx of order) {
    assert.ok(Number.isInteger(idx) && idx >= 0 && idx < n, `Index out of range: ${idx}`);
  }
}

function bruteForceOptimalCost(distMatrix, n) {
  const used = new Uint8Array(n);
  let best = Infinity;

  function dfs(depth, last, acc) {
    if (acc >= best) return;
    if (depth === n) {
      best = acc;
      return;
    }
    for (let next = 0; next < n; next += 1) {
      if (used[next]) continue;
      used[next] = 1;
      const step = depth === 0 ? 0 : distMatrix[last * n + next];
      dfs(depth + 1, next, acc + step);
      used[next] = 0;
    }
  }

  dfs(0, -1, 0);
  return best;
}

function createMulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeSymmetricMatrix(n, fn) {
  const d = new Float32Array(n * n);
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const val = fn(i, j);
      d[i * n + j] = val;
      d[j * n + i] = val;
    }
  }
  return d;
}

async function createSolidPng(filePath, r, g, b) {
  const buf = Buffer.alloc(16 * 16 * 3);
  for (let i = 0; i < buf.length; i += 3) {
    buf[i] = r;
    buf[i + 1] = g;
    buf[i + 2] = b;
  }
  await sharp(buf, { raw: { width: 16, height: 16, channels: 3 } })
    .png()
    .toFile(filePath);
}

// ---------------------------------------------------------------------------
// Secondary Seam: Pure Solver (Distance Matrix -> Ordered Index Permutation)
// ---------------------------------------------------------------------------

test('solver handles trivial counts N = 0, 1, 2', () => {
  assert.deepEqual(solveFrameOrder(new Float32Array(0), 0), []);
  assert.deepEqual(solveFrameOrder(new Float32Array([0]), 1), [0]);

  const d2 = new Float32Array([0, 3.5, 3.5, 0]);
  const res2 = solveFrameOrder(d2, 2);
  assertValidPermutation(res2, 2);
});

test('solver deduplicates near-identical static frames and reinserts them consecutively', () => {
  // Ground truth positions with 3 static duplicates at position 0, 2 at position 10, 3 at position 20
  const coords = [0, 20, 0.00001, 10, 20.00002, 0.00002, 10.00001, 20.00001];
  const n = coords.length;
  const dist = makeSymmetricMatrix(n, (i, j) => Math.abs(coords[i] - coords[j]));

  const order = solveFrameOrder(dist, n, { dedupEpsilon: 1e-3 });
  assertValidPermutation(order, n);

  const orderedCoords = order.map((idx) => Math.round(coords[idx]));
  const isForward = JSON.stringify(orderedCoords) === JSON.stringify([0, 0, 0, 10, 10, 20, 20, 20]);
  const isReverse = JSON.stringify(orderedCoords) === JSON.stringify([20, 20, 20, 10, 10, 0, 0, 0]);
  assert.ok(
    isForward || isReverse,
    `Expected contiguous static blocks in monotonic order, got ${JSON.stringify(orderedCoords)}`,
  );
});

test('solver Held-Karp finds exact globally optimal open path for N <= 15', () => {
  const rand = createMulberry32(42);
  for (const n of [5, 7, 9]) {
    const dist = makeSymmetricMatrix(n, () => 0.1 + rand() * 10);
    const optimal = bruteForceOptimalCost(dist, n);
    const order = solveFrameOrder(dist, n, { dedupEpsilon: 0 });
    assertValidPermutation(order, n);
    const solvedCost = computePathCost(dist, n, order);
    assert.ok(
      Math.abs(solvedCost - optimal) < 1e-4,
      `Held-Karp cost ${solvedCost} differed from brute-force optimal ${optimal} for N=${n}`,
    );
  }
});

test('solver Multi-Fragment + 2-opt/Or-opt recovers exact open path on shuffled 1D trajectory (N = 40)', () => {
  const n = 40;
  const rand = createMulberry32(1337);
  const perm = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }

  const dist = makeSymmetricMatrix(n, (i, j) => Math.abs(perm[i] - perm[j]));
  const order = solveFrameOrder(dist, n, { dedupEpsilon: 0 });
  assertValidPermutation(order, n);

  const recovered = order.map((idx) => perm[idx]);
  const forward = Array.from({ length: n }, (_, i) => i);
  const reverse = [...forward].reverse();
  assert.ok(
    JSON.stringify(recovered) === JSON.stringify(forward) ||
      JSON.stringify(recovered) === JSON.stringify(reverse),
    'Expected exact chronological recovery on 40-node shuffled trajectory',
  );
});

test('solver 2-opt and Or-opt strictly improve Multi-Fragment initial path on a 20-node trap graph', () => {
  const n = 20;
  // Construct a 2D trajectory with a tight shortcut trap that causes greedy
  // Multi-Fragment to close a suboptimal segment that 2-opt/Or-opt untangles.
  const rand = createMulberry32(99);
  const pts = Array.from({ length: n }, () => [rand() * 100, rand() * 100]);
  const dist = makeSymmetricMatrix(n, (i, j) => Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]));

  const mfOnly = solveFrameOrder(dist, n, { dedupEpsilon: 0, timeBudgetMs: 0 });
  const refined = solveFrameOrder(dist, n, { dedupEpsilon: 0, timeBudgetMs: 1000 });

  assertValidPermutation(mfOnly, n);
  assertValidPermutation(refined, n);

  const mfCost = computePathCost(dist, n, mfOnly);
  const refinedCost = computePathCost(dist, n, refined);

  assert.ok(
    refinedCost < mfCost - 1e-4,
    `Expected 2-opt/Or-opt (${refinedCost.toFixed(4)}) to strictly improve Multi-Fragment (${mfCost.toFixed(4)})`,
  );
});

// ---------------------------------------------------------------------------
// Primary Seam: CLI & Pipeline Contract Boundary
// ---------------------------------------------------------------------------

test('CLI handles N = 0, 1, 2 and ignores non-PNG files and subdirectories', async () => {
  const workDir = mkdtempSync(path.join(tmpdir(), 'frame-order-unit-'));
  try {
    // N = 0 (with decoy non-PNG file and subdirectory)
    writeFileSync(path.join(workDir, 'notes.txt'), 'ignore me');
    mkdirSync(path.join(workDir, 'nested.png'));
    const out0 = execFileSync(process.execPath, [MAIN_SCRIPT, workDir], { encoding: 'utf8' });
    assert.equal(out0, '');

    // N = 1
    await createSolidPng(path.join(workDir, 'a1.png'), 255, 0, 0);
    const out1 = execFileSync(process.execPath, [MAIN_SCRIPT, workDir], { encoding: 'utf8' });
    assert.deepEqual(out1.trim().split('\n'), ['a1.png']);

    // N = 2
    await createSolidPng(path.join(workDir, 'b2.png'), 0, 255, 0);
    const out2 = execFileSync(process.execPath, [MAIN_SCRIPT, workDir], { encoding: 'utf8' });
    const lines2 = out2.trim().split('\n').sort();
    assert.deepEqual(lines2, ['a1.png', 'b2.png']);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('CLI and orderFrames reconstruct examples/digits in exact 1->5 or 5->1 order with clean stdout and empty stderr', async () => {
  const inProcess = await orderFrames(DIGITS_DIR);
  assert.ok(
    JSON.stringify(inProcess) === JSON.stringify(EXPECTED_DIGITS_FORWARD) ||
      JSON.stringify(inProcess) === JSON.stringify(EXPECTED_DIGITS_REVERSE),
    `Unexpected orderFrames result: ${JSON.stringify(inProcess)}`,
  );

  const res = spawnSync(process.execPath, [MAIN_SCRIPT, DIGITS_DIR], { encoding: 'utf8' });
  assert.equal(res.status, 0);
  assert.equal(res.stderr, '', `Expected empty stderr, got: ${res.stderr}`);
  const lines = res.stdout.trim().split('\n');
  assert.equal(lines.length, 5);
  assert.ok(
    JSON.stringify(lines) === JSON.stringify(EXPECTED_DIGITS_FORWARD) ||
      JSON.stringify(lines) === JSON.stringify(EXPECTED_DIGITS_REVERSE),
    `Unexpected CLI stdout: ${JSON.stringify(lines)}`,
  );
});

test('CLI routes errors to stderr with non-zero exit code and zero stdout', () => {
  const missingDir = path.join(tmpdir(), 'frame-order-does-not-exist-999999');
  const res = spawnSync(process.execPath, [MAIN_SCRIPT, missingDir], { encoding: 'utf8' });
  assert.notEqual(res.status, 0);
  assert.equal(res.stdout, '');
  assert.ok(res.stderr.length > 0, 'Expected diagnostic error on stderr');
});

test('orderFrames handles 1-channel grayscale PNG frames without NaN distances', async () => {
  const workDir = mkdtempSync(path.join(tmpdir(), 'frame-order-gray-'));
  try {
    // 4 grayscale frames with a moving white bar from left to right
    const names = ['g0.png', 'g1.png', 'g2.png', 'g3.png'];
    for (let i = 0; i < names.length; i += 1) {
      const gray = Buffer.alloc(32 * 32, 20);
      const barStart = i * 7;
      for (let y = 0; y < 32; y += 1) {
        for (let x = barStart; x < barStart + 8; x += 1) {
          gray[y * 32 + x] = 240;
        }
      }
      await sharp(gray, { raw: { width: 32, height: 32, channels: 1 } })
        .toColourspace('b-w')
        .png()
        .toFile(path.join(workDir, names[i]));
    }

    const ordered = await orderFrames(workDir);
    const reverse = [...names].reverse();
    assert.ok(
      JSON.stringify(ordered) === JSON.stringify(names) ||
        JSON.stringify(ordered) === JSON.stringify(reverse),
      `Unexpected grayscale ordering: ${JSON.stringify(ordered)}`,
    );
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});
