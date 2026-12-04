import { performance } from 'node:perf_hooks';

const DEFAULT_DEDUP_EPSILON = 1e-4;
const DEFAULT_EXACT_THRESHOLD = 15;
const DEFAULT_TIME_BUDGET_MS = 2000;
const IMPROVE_EPS = 1e-6;

/**
 * Clusters near-identical static frames whose distance to a cluster
 * representative is strictly below epsilon, preventing transitive chaining
 * across slow continuous pans.
 */
function deduplicateFrames(distMatrix, n, epsilon) {
  if (epsilon <= 0) {
    return {
      reps: Array.from({ length: n }, (_, i) => i),
      groups: Array.from({ length: n }, (_, i) => [i]),
      reducedDist: distMatrix,
    };
  }

  const reps = [];
  const groups = [];

  for (let i = 0; i < n; i += 1) {
    const rowOffset = i * n;
    let bestGroup = -1;
    let bestDist = epsilon;

    for (let g = 0; g < reps.length; g += 1) {
      const d = distMatrix[rowOffset + reps[g]];
      if (d < bestDist) {
        bestDist = d;
        bestGroup = g;
      }
    }

    if (bestGroup !== -1) {
      groups[bestGroup].push(i);
    } else {
      reps.push(i);
      groups.push([i]);
    }
  }

  const m = reps.length;
  if (m === n) {
    return { reps, groups, reducedDist: distMatrix };
  }

  const reducedDist = new Float32Array(m * m);
  for (let i = 0; i < m; i += 1) {
    const origRow = reps[i] * n;
    const redRow = i * m;
    for (let j = i + 1; j < m; j += 1) {
      const d = distMatrix[origRow + reps[j]];
      reducedDist[redRow + j] = d;
      reducedDist[j * m + i] = d;
    }
  }

  return { reps, groups, reducedDist };
}

/**
 * Exact Open Traveling Salesman Path solver via Held-Karp bitmask dynamic
 * programming (optimal for m <= 15).
 */
function solveHeldKarp(dist, m) {
  const numMasks = 1 << m;
  const fullMask = numMasks - 1;
  const dp = new Float32Array(numMasks * m);
  dp.fill(Infinity);
  const parent = new Int8Array(numMasks * m);
  parent.fill(-1);

  for (let i = 0; i < m; i += 1) {
    dp[(1 << i) * m + i] = 0;
  }

  for (let mask = 1; mask < numMasks; mask += 1) {
    const maskBase = mask * m;
    const remaining = fullMask ^ mask;
    if (remaining === 0) continue;

    let active = mask;
    while (active !== 0) {
      const lastBit = active & -active;
      const last = 31 - Math.clz32(lastBit);
      active ^= lastBit;

      const baseCost = dp[maskBase + last];
      if (baseCost === Infinity) continue;

      const distRow = last * m;
      let rem = remaining;
      while (rem !== 0) {
        const nextBit = rem & -rem;
        const next = 31 - Math.clz32(nextBit);
        rem ^= nextBit;

        const nextIdx = (mask | nextBit) * m + next;
        const cand = baseCost + dist[distRow + next];
        if (cand < dp[nextIdx]) {
          dp[nextIdx] = cand;
          parent[nextIdx] = last;
        }
      }
    }
  }

  let bestLast = 0;
  let bestCost = Infinity;
  const fullBase = fullMask * m;
  for (let last = 0; last < m; last += 1) {
    const cost = dp[fullBase + last];
    if (cost < bestCost) {
      bestCost = cost;
      bestLast = last;
    }
  }

  const path = new Array(m);
  let mask = fullMask;
  let curr = bestLast;
  for (let pos = m - 1; pos >= 0; pos -= 1) {
    path[pos] = curr;
    const prev = parent[mask * m + curr];
    mask ^= 1 << curr;
    curr = prev;
  }

  return path;
}

/**
 * Multi-Fragment (Greedy Edge Insertion) Open TSP heuristic using Union-Find
 * to forbid premature cycles and vertices of degree > 2.
 */
function solveMultiFragment(dist, m) {
  const edgeCount = (m * (m - 1)) / 2;
  const edgeU = new Uint16Array(edgeCount);
  const edgeV = new Uint16Array(edgeCount);
  const edgeW = new Float32Array(edgeCount);
  const order = new Int32Array(edgeCount);

  let idx = 0;
  for (let i = 0; i < m; i += 1) {
    const row = i * m;
    for (let j = i + 1; j < m; j += 1) {
      edgeU[idx] = i;
      edgeV[idx] = j;
      edgeW[idx] = dist[row + j];
      order[idx] = idx;
      idx += 1;
    }
  }

  order.sort((a, b) => edgeW[a] - edgeW[b]);

  const ufParent = new Int32Array(m);
  const ufRank = new Uint8Array(m);
  for (let i = 0; i < m; i += 1) {
    ufParent[i] = i;
  }

  function find(x) {
    let root = x;
    while (ufParent[root] !== root) {
      root = ufParent[root];
    }
    let cur = x;
    while (ufParent[cur] !== root) {
      const next = ufParent[cur];
      ufParent[cur] = root;
      cur = next;
    }
    return root;
  }

  function union(a, b) {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return false;
    if (ufRank[ra] < ufRank[rb]) {
      ufParent[ra] = rb;
    } else if (ufRank[ra] > ufRank[rb]) {
      ufParent[rb] = ra;
    } else {
      ufParent[rb] = ra;
      ufRank[ra] += 1;
    }
    return true;
  }

  const degree = new Uint8Array(m);
  const adj0 = new Int32Array(m).fill(-1);
  const adj1 = new Int32Array(m).fill(-1);

  let edgesAdded = 0;
  const targetEdges = m - 1;

  for (let e = 0; e < edgeCount && edgesAdded < targetEdges; e += 1) {
    const edgeId = order[e];
    const u = edgeU[edgeId];
    const v = edgeV[edgeId];

    if (degree[u] >= 2 || degree[v] >= 2) continue;
    if (!union(u, v)) continue;

    if (adj0[u] === -1) adj0[u] = v;
    else adj1[u] = v;

    if (adj0[v] === -1) adj0[v] = u;
    else adj1[v] = u;

    degree[u] += 1;
    degree[v] += 1;
    edgesAdded += 1;
  }

  // Walk from a degree-1 endpoint to assemble the open chain
  let start = 0;
  for (let i = 0; i < m; i += 1) {
    if (degree[i] === 1) {
      start = i;
      break;
    }
  }

  const path = new Array(m);
  let prev = -1;
  let curr = start;
  for (let pos = 0; pos < m; pos += 1) {
    path[pos] = curr;
    const n0 = adj0[curr];
    const n1 = adj1[curr];
    const next = n0 !== prev ? n0 : n1;
    prev = curr;
    curr = next;
  }

  return path;
}

function reverseSegment(arr, start, end) {
  let l = start;
  let r = end;
  while (l < r) {
    const tmp = arr[l];
    arr[l] = arr[r];
    arr[r] = tmp;
    l += 1;
    r -= 1;
  }
}

/**
 * Open-path 2-opt local search pass (including prefix and suffix reversals).
 */
function run2OptPass(path, dist, m, deadline) {
  let improved = false;

  for (let i = 0; i < m - 1; i += 1) {
    if (performance.now() >= deadline) break;

    for (let j = i + 1; j < m; j += 1) {
      if (i === 0 && j === m - 1) continue;

      const pi = path[i];
      const pj = path[j];

      const oldLeft = i > 0 ? dist[path[i - 1] * m + pi] : 0;
      const oldRight = j < m - 1 ? dist[pj * m + path[j + 1]] : 0;
      const newLeft = i > 0 ? dist[path[i - 1] * m + pj] : 0;
      const newRight = j < m - 1 ? dist[pi * m + path[j + 1]] : 0;

      if (newLeft + newRight + IMPROVE_EPS < oldLeft + oldRight) {
        reverseSegment(path, i, j);
        improved = true;
      }
    }
  }

  return improved;
}

/**
 * Open-path Or-opt local search pass relocating contiguous blocks of size
 * 1, 2, or 3 (in both forward and reversed orientation) to any lower-cost gap.
 */
function runOrOptPass(path, dist, m, deadline) {
  let improved = false;

  for (const blockSize of [1, 2, 3]) {
    if (m <= blockSize + 1) continue;

    for (let i = 0; i <= m - blockSize; i += 1) {
      if (performance.now() >= deadline) return improved;

      const bStart = path[i];
      const bEnd = path[i + blockSize - 1];
      const prev = i > 0 ? path[i - 1] : -1;
      const next = i + blockSize < m ? path[i + blockSize] : -1;

      const removedEdges =
        (prev !== -1 ? dist[prev * m + bStart] : 0) +
        (next !== -1 ? dist[bEnd * m + next] : 0);
      const bridgedEdge = prev !== -1 && next !== -1 ? dist[prev * m + next] : 0;
      const removeDelta = bridgedEdge - removedEdges;

      let bestDelta = -IMPROVE_EPS;
      let bestTargetGap = -1;
      let bestReverse = false;

      // Gap g means inserting before index g in the current path (0..m).
      // Gaps inside [i .. i + blockSize] represent the block's current position.
      for (let g = 0; g <= m; g += 1) {
        if (g >= i && g <= i + blockSize) continue;

        const left = g > 0 ? path[g - 1] : -1;
        const right = g < m ? path[g] : -1;
        const cutEdge = left !== -1 && right !== -1 ? dist[left * m + right] : 0;

        // Forward orientation: left -> bStart ... bEnd -> right
        const fwdAdd =
          (left !== -1 ? dist[left * m + bStart] : 0) +
          (right !== -1 ? dist[bEnd * m + right] : 0);
        const fwdDelta = removeDelta + fwdAdd - cutEdge;

        if (fwdDelta < bestDelta) {
          bestDelta = fwdDelta;
          bestTargetGap = g;
          bestReverse = false;
        }

        // Reversed orientation (only distinct when blockSize > 1)
        if (blockSize > 1) {
          const revAdd =
            (left !== -1 ? dist[left * m + bEnd] : 0) +
            (right !== -1 ? dist[bStart * m + right] : 0);
          const revDelta = removeDelta + revAdd - cutEdge;

          if (revDelta < bestDelta) {
            bestDelta = revDelta;
            bestTargetGap = g;
            bestReverse = true;
          }
        }
      }

      if (bestTargetGap !== -1) {
        const block = path.splice(i, blockSize);
        if (bestReverse) block.reverse();
        const insertAt = bestTargetGap > i ? bestTargetGap - blockSize : bestTargetGap;
        path.splice(insertAt, 0, ...block);
        improved = true;
      }
    }
  }

  return improved;
}

/**
 * Solves the Open TSP frame ordering problem from a flat symmetric N x N
 * Float32Array distance matrix and returns an exact index permutation [0..n-1].
 */
export function solveFrameOrder(distMatrix, n, options = {}) {
  if (n <= 0) return [];
  if (n === 1) return [0];
  if (n === 2) return [0, 1];

  const dedupEpsilon = options.dedupEpsilon ?? DEFAULT_DEDUP_EPSILON;
  const exactThreshold = options.exactThreshold ?? DEFAULT_EXACT_THRESHOLD;
  const timeBudgetMs = options.timeBudgetMs ?? DEFAULT_TIME_BUDGET_MS;

  const { groups, reducedDist } = deduplicateFrames(distMatrix, n, dedupEpsilon);
  const m = groups.length;

  let repOrder;
  if (m === 1) {
    repOrder = [0];
  } else if (m === 2) {
    repOrder = [0, 1];
  } else if (m <= exactThreshold) {
    repOrder = solveHeldKarp(reducedDist, m);
  } else {
    repOrder = solveMultiFragment(reducedDist, m);
    const deadline = performance.now() + timeBudgetMs;

    while (performance.now() < deadline) {
      const improved2Opt = run2OptPass(repOrder, reducedDist, m, deadline);
      const improvedOrOpt = runOrOptPass(repOrder, reducedDist, m, deadline);
      if (!improved2Opt && !improvedOrOpt) break;
    }
  }

  const expanded = [];
  for (const repIdx of repOrder) {
    const members = groups[repIdx];
    for (let i = 0; i < members.length; i += 1) {
      expanded.push(members[i]);
    }
  }

  return expanded;
}
