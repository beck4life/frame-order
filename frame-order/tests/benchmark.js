import { execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');
const DIGITS_DIR = path.join(PROJECT_ROOT, 'examples', 'digits');

const WIDTH = 160;
const HEIGHT = 90;

function createMulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampByte(v) {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return v | 0;
}

/**
 * Computes orientation-invariant |Kendall's Tau| over rank positions.
 */
function computeAbsKendallTau(ranks) {
  const n = ranks.length;
  if (n < 2) return 1;
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i += 1) {
    const ri = ranks[i];
    for (let j = i + 1; j < n; j += 1) {
      if (ri < ranks[j]) concordant += 1;
      else if (ri > ranks[j]) discordant += 1;
    }
  }
  const total = (n * (n - 1)) / 2;
  return Math.abs(concordant - discordant) / total;
}

/**
 * Computes neighbor adjacency percentage: percentage of consecutive output
 * frames that are adjacent in ground truth (|rank[i+1] - rank[i]| === 1),
 * or belong to the same static equivalence group if provided.
 */
function computeAdjacencyPct(ranks, groupIds = null) {
  const n = ranks.length;
  if (n < 2) return 100;
  let adjacent = 0;
  for (let i = 0; i < n - 1; i += 1) {
    const a = ranks[i];
    const b = ranks[i + 1];
    if (Math.abs(a - b) === 1) {
      adjacent += 1;
    } else if (groupIds && groupIds[a] === groupIds[b]) {
      adjacent += 1;
    }
  }
  return (adjacent / (n - 1)) * 100;
}

async function writeRgbPng(filePath, rgbBuffer) {
  await sharp(rgbBuffer, { raw: { width: WIDTH, height: HEIGHT, channels: 3 } })
    .png({ compressionLevel: 1 })
    .toFile(filePath);
}

/**
 * Generates a rich textured frame for a given scene id and normalized time t in [0, 1].
 */
function renderSceneFrame(sceneId, t, options = {}) {
  const buf = Buffer.allocUnsafe(WIDTH * HEIGHT * 3);
  const { brightnessScale = 1, brightnessOffset = 0, noiseAmp = 0, rand = null } = options;

  let idx = 0;
  for (let y = 0; y < HEIGHT; y += 1) {
    const ny = y / HEIGHT;
    for (let x = 0; x < WIDTH; x += 1) {
      const nx = x / WIDTH;
      let r = 0;
      let g = 0;
      let b = 0;

      if (sceneId === 0) {
        // Smooth linear horizontal pan + moving disc
        const px = nx + t * 1.4;
        const py = ny + t * 0.25;
        r = 128 + 75 * Math.sin(px * 6.5) + 35 * Math.cos(py * 9.0);
        g = 120 + 70 * Math.cos(px * 4.2 + py * 3.1) + 25 * Math.sin(px * 11.0);
        b = 115 + 80 * Math.sin(py * 5.5 - px * 2.8);

        const cx = 0.15 + 0.7 * t;
        const cy = 0.5 + 0.18 * Math.sin(t * Math.PI * 2);
        const dist = Math.hypot((nx - cx) * (WIDTH / HEIGHT), ny - cy);
        if (dist < 0.16) {
          r = 235;
          g = 70;
          b = 45;
        }
      } else if (sceneId === 1) {
        // Cool ocean diagonal drift
        const u = nx * 8 + t * 5.0;
        const v = ny * 7 - t * 3.5;
        r = 35 + 30 * Math.sin(u + v);
        g = 110 + 75 * Math.sin(u * 0.8) + 30 * Math.cos(v * 1.4);
        b = 175 + 65 * Math.cos(u * 0.6 - v * 0.9);

        const bx = 0.85 - 0.7 * t;
        if (Math.abs(nx - bx) < 0.08 && Math.abs(ny - 0.35) < 0.14) {
          r = 240;
          g = 225;
          b = 90;
        }
      } else if (sceneId === 2) {
        // Emerald stripes with moving square
        const u = nx * 10 - t * 6.0;
        const v = ny * 5 + t * 2.0;
        r = 45 + 40 * Math.cos(v * 1.6);
        g = 140 + 80 * Math.sin(u * 0.9 + v * 0.5);
        b = 70 + 45 * Math.sin(u * 1.2);

        const sx = 0.2 + 0.6 * t;
        const sy = 0.2 + 0.55 * t;
        if (Math.abs(nx - sx) < 0.09 && Math.abs(ny - sy) < 0.15) {
          r = 220;
          g = 50;
          b = 180;
        }
      } else {
        // Magenta/amber radial shift + descending bar
        const dx = nx - (0.3 + 0.4 * t);
        const dy = ny - 0.5;
        const rad = Math.hypot(dx * 5, dy * 5);
        r = 165 + 75 * Math.sin(rad * 2.5 - t * 4.0);
        g = 65 + 55 * Math.cos(nx * 6 + t * 3.0);
        b = 155 + 75 * Math.cos(rad * 2.0 + t * 3.0);

        const barY = 0.1 + 0.75 * t;
        if (Math.abs(ny - barY) < 0.07) {
          r = 245;
          g = 245;
          b = 245;
        }
      }

      if (brightnessScale !== 1 || brightnessOffset !== 0) {
        r = r * brightnessScale + brightnessOffset;
        g = g * brightnessScale + brightnessOffset;
        b = b * brightnessScale + brightnessOffset;
      }

      if (noiseAmp > 0 && rand) {
        const nVal = (rand() * 2 - 1) * noiseAmp;
        r += nVal;
        g += nVal;
        b += nVal;
      }

      buf[idx] = clampByte(r);
      buf[idx + 1] = clampByte(g);
      buf[idx + 2] = clampByte(b);
      idx += 3;
    }
  }

  return buf;
}

async function generateScenario(workDir, name, frameCount, renderFn) {
  const dir = path.join(workDir, name);
  mkdirSync(dir, { recursive: true });

  const groundTruthNames = new Array(frameCount);
  const batchSize = 16;

  for (let start = 0; start < frameCount; start += batchSize) {
    const end = Math.min(frameCount, start + batchSize);
    const batch = [];
    for (let i = start; i < end; i += 1) {
      const filename = `${randomBytes(6).toString('hex')}.png`;
      groundTruthNames[i] = filename;
      const rgb = renderFn(i);
      batch.push(writeRgbPng(path.join(dir, filename), rgb));
    }
    await Promise.all(batch);
  }

  return { dir, groundTruthNames };
}

async function runScenario(label, dir, groundTruthNames, groupIds = null) {
  const rankByName = new Map(groundTruthNames.map((name, idx) => [name, idx]));
  const mainModuleUrl = new URL('../src/main.js', import.meta.url).href;

  // Run each scenario in an isolated child process so maxRSS reflects true
  // per-scenario peak memory without cross-scenario RSS carryover.
  const childCode = `
    import { performance } from 'node:perf_hooks';
    import { orderFrames } from ${JSON.stringify(mainModuleUrl)};
    const t0 = performance.now();
    const ordered = await orderFrames(process.argv[1]);
    const elapsedSec = (performance.now() - t0) / 1000;
    const peakRamMb = process.resourceUsage().maxRSS / 1024;
    process.stdout.write(JSON.stringify({ ordered, elapsedSec, peakRamMb }));
  `;

  const raw = execFileSync(process.execPath, ['--input-type=module', '-e', childCode, dir], {
    encoding: 'utf8',
  });
  const { ordered, elapsedSec, peakRamMb } = JSON.parse(raw);

  const ranks = ordered.map((name) => rankByName.get(name));
  const adjacencyPct = computeAdjacencyPct(ranks, groupIds);
  const absTau = computeAbsKendallTau(ranks);

  return {
    label,
    frames: groundTruthNames.length,
    adjacencyPct,
    absTau,
    elapsedSec,
    peakRamMb,
  };
}

async function main() {
  const workDir = mkdtempSync(path.join(tmpdir(), 'frame-order-bench-'));
  const results = [];

  try {
    // 1. examples/digits/ (5 frames)
    const digitsTruth = [
      '27cecfd2.png',
      '4e8585ae.png',
      '79e53b10.png',
      'c93f39e4.png',
      '914dc7bc.png',
    ];
    results.push(await runScenario('1. examples/digits', DIGITS_DIR, digitsTruth));

    // 2. Smooth linear pan / motion (200 frames)
    {
      const count = 200;
      const { dir, groundTruthNames } = await generateScenario(
        workDir,
        'linear-pan',
        count,
        (i) => renderSceneFrame(0, i / (count - 1)),
      );
      results.push(await runScenario('2. Smooth linear pan', dir, groundTruthNames));
    }

    // 3. 3 abrupt scene cuts (300 frames: 4 scenes x 75 frames)
    {
      const count = 300;
      const shotLen = 75;
      const { dir, groundTruthNames } = await generateScenario(
        workDir,
        'scene-cuts',
        count,
        (i) => {
          const sceneId = Math.floor(i / shotLen);
          const localT = (i % shotLen) / (shotLen - 1);
          return renderSceneFrame(sceneId, localT);
        },
      );
      results.push(await runScenario('3. 3 abrupt scene cuts', dir, groundTruthNames));
    }

    // 4. Cyclic back-and-forth motion (150 frames)
    {
      const count = 150;
      const { dir, groundTruthNames } = await generateScenario(
        workDir,
        'cyclic-motion',
        count,
        (i) => {
          const u = i / (count - 1);
          // Back-and-forth sweep: 0 -> 1 -> 0
          const sweep = 0.5 - 0.5 * Math.cos(u * Math.PI * 2);
          return renderSceneFrame(0, sweep);
        },
      );
      results.push(await runScenario('4. Cyclic back-and-forth', dir, groundTruthNames));
    }

    // 5. Static duplicates + brightness flicker & noise (200 frames)
    {
      const count = 200;
      const rand = createMulberry32(2026);
      // Map each frame index to a piecewise-constant/monotonic motion timestamp
      const motionSteps = new Array(count);
      const groupIds = new Array(count);
      let step = 0;
      let group = 0;
      for (let i = 0; i < count; i += 1) {
        // Insert 10-frame static holds at indices 40..49, 100..109, 150..159
        const isHold =
          (i >= 40 && i < 50) || (i >= 100 && i < 110) || (i >= 150 && i < 160);
        if (!isHold && i > 0) {
          step += 1;
          group += 1;
        }
        motionSteps[i] = step;
        groupIds[i] = group;
      }
      const maxStep = Math.max(1, step);

      const { dir, groundTruthNames } = await generateScenario(
        workDir,
        'static-flicker',
        count,
        (i) => {
          const brightnessScale = 0.8 + rand() * 0.4;
          const brightnessOffset = (rand() * 2 - 1) * 18;
          return renderSceneFrame(0, motionSteps[i] / maxStep, {
            brightnessScale,
            brightnessOffset,
            noiseAmp: 4,
            rand,
          });
        },
      );
      results.push(
        await runScenario('5. Static + flicker/noise', dir, groundTruthNames, groupIds),
      );
    }

    // Print Markdown benchmark table
    console.log('\n| Scenario | Frames | Adjacency (%) | |Kendall\'s Tau| | Time (s) | Peak RAM (MB) |');
    console.log('| :--- | ---: | ---: | ---: | ---: | ---: |');
    for (const r of results) {
      console.log(
        `| ${r.label} | ${r.frames} | ${r.adjacencyPct.toFixed(1)}% | ${r.absTau.toFixed(3)} | ${r.elapsedSec.toFixed(3)} | ${r.peakRamMb.toFixed(1)} |`,
      );
    }
    console.log('');
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
