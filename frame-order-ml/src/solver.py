"""Scalable Open TSP solver with static deduplication, k-NN local search, and 2nd-order velocity continuity."""

from __future__ import annotations

from collections import deque
import time
from typing import Sequence

import numpy as np

IMPROVE_EPS = 1e-6


def _deduplicate_frames(
    dist: np.ndarray, epsilon: float
) -> tuple[list[int], list[list[int]], np.ndarray]:
    """Clusters near-identical frames against deterministic representatives."""
    n = dist.shape[0]
    if epsilon <= 0.0:
        return list(range(n)), [[i] for i in range(n)], dist

    reps: list[int] = []
    groups: list[list[int]] = []

    for i in range(n):
        best_group = -1
        best_dist = epsilon
        for g_idx, rep in enumerate(reps):
            d = float(dist[i, rep])
            if d < best_dist:
                best_dist = d
                best_group = g_idx
        if best_group != -1:
            groups[best_group].append(i)
        else:
            reps.append(i)
            groups.append([i])

    m = len(reps)
    if m == n:
        return reps, groups, dist

    idx = np.array(reps, dtype=np.int32)
    reduced = dist[np.ix_(idx, idx)].astype(np.float32, copy=True)
    return reps, groups, reduced


def _solve_held_karp(dist: np.ndarray) -> list[int]:
    """Exact Open TSP solver via Held-Karp bitmask dynamic programming (m <= 15)."""
    m = dist.shape[0]
    num_masks = 1 << m
    full_mask = num_masks - 1

    dp = np.full((num_masks, m), np.inf, dtype=np.float32)
    parent = np.full((num_masks, m), -1, dtype=np.int8)

    for i in range(m):
        dp[1 << i, i] = 0.0

    for mask in range(1, num_masks):
        remaining = full_mask ^ mask
        if remaining == 0:
            continue

        active = mask
        while active:
            last_bit = active & -active
            last = last_bit.bit_length() - 1
            active ^= last_bit

            base_cost = float(dp[mask, last])
            if not np.isfinite(base_cost):
                continue

            rem = remaining
            dist_row = dist[last]
            while rem:
                next_bit = rem & -rem
                nxt = next_bit.bit_length() - 1
                rem ^= next_bit

                nxt_mask = mask | next_bit
                cand = base_cost + float(dist_row[nxt])
                if cand < float(dp[nxt_mask, nxt]):
                    dp[nxt_mask, nxt] = cand
                    parent[nxt_mask, nxt] = last

    best_last = int(np.argmin(dp[full_mask]))
    path = [0] * m
    mask = full_mask
    curr = best_last
    for pos in range(m - 1, -1, -1):
        path[pos] = curr
        prev = int(parent[mask, curr])
        mask ^= 1 << curr
        curr = prev
    return path


def _build_knn(dist: np.ndarray, k: int) -> list[list[int]]:
    m = dist.shape[0]
    k_eff = min(m - 1, k)
    knn: list[list[int]] = []
    for i in range(m):
        row = dist[i].copy()
        row[i] = np.inf
        if k_eff < m - 1:
            part = np.argpartition(row, k_eff)[:k_eff]
            ordered = part[np.argsort(row[part])]
        else:
            ordered = np.argsort(row)[:k_eff]
        knn.append(ordered.tolist())
    return knn


def _solve_multifragment_knn(dist: np.ndarray, knn: list[list[int]]) -> list[int]:
    """k-NN Multi-Fragment (Union-Find) with exact fallback to merge disconnected components."""
    m = dist.shape[0]
    uf_parent = list(range(m))
    uf_rank = [0] * m

    def find(x: int) -> int:
        root = x
        while uf_parent[root] != root:
            root = uf_parent[root]
        while uf_parent[x] != root:
            nxt = uf_parent[x]
            uf_parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if uf_rank[ra] < uf_rank[rb]:
            uf_parent[ra] = rb
        elif uf_rank[ra] > uf_rank[rb]:
            uf_parent[rb] = ra
        else:
            uf_parent[rb] = ra
            uf_rank[ra] += 1
        return True

    # Collect sparse candidate edges from k-NN lists
    seen_edges: set[tuple[int, int]] = set()
    edges: list[tuple[float, int, int]] = []
    for u in range(m):
        for v in knn[u]:
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen_edges:
                seen_edges.add((a, b))
                edges.append((float(dist[a, b]), a, b))
    edges.sort(key=lambda item: item[0])

    degree = [0] * m
    adj: list[list[int]] = [[] for _ in range(m)]
    edges_added = 0

    for _, u, v in edges:
        if edges_added >= m - 1:
            break
        if degree[u] >= 2 or degree[v] >= 2:
            continue
        if union(u, v):
            adj[u].append(v)
            adj[v].append(u)
            degree[u] += 1
            degree[v] += 1
            edges_added += 1

    # Merge any remaining disconnected chains by closest open endpoints
    while edges_added < m - 1:
        endpoints = [i for i in range(m) if degree[i] < 2]
        best_cost = float("inf")
        best_pair = (-1, -1)
        for idx_a in range(len(endpoints)):
            u = endpoints[idx_a]
            ru = find(u)
            for idx_b in range(idx_a + 1, len(endpoints)):
                v = endpoints[idx_b]
                if ru == find(v):
                    continue
                c = float(dist[u, v])
                if c < best_cost:
                    best_cost = c
                    best_pair = (u, v)
        u, v = best_pair
        union(u, v)
        adj[u].append(v)
        adj[v].append(u)
        degree[u] += 1
        degree[v] += 1
        edges_added += 1

    start = next(i for i in range(m) if degree[i] == 1)
    path: list[int] = []
    prev = -1
    curr = start
    for _ in range(m):
        path.append(curr)
        neighbors = adj[curr]
        nxt = neighbors[0] if neighbors[0] != prev else (neighbors[1] if len(neighbors) > 1 else -1)
        prev, curr = curr, nxt
    return path


def _estimate_cut_threshold(edge_costs: np.ndarray) -> float:
    """Computes a robust outlier threshold separating smooth steps from abrupt scene cuts."""
    pos_edges = edge_costs[edge_costs > 1e-4]
    if pos_edges.size == 0:
        return float("inf")
    med = float(np.median(pos_edges))
    p75 = float(np.percentile(pos_edges, 75))
    mad = float(np.median(np.abs(pos_edges - med)))
    return max(p75 * 3.5, med * 5.0, med + 6.0 * max(mad, 1e-4))


def detect_scene_cuts(dist: np.ndarray, path: Sequence[int]) -> set[int]:
    """Returns edge indices i where (path[i], path[i+1]) is an anomalous scene cut."""
    if len(path) < 6:
        return set()
    costs = np.array([dist[path[i], path[i + 1]] for i in range(len(path) - 1)], dtype=np.float32)
    threshold = _estimate_cut_threshold(costs)
    return {i for i, c in enumerate(costs) if float(c) > threshold}


def _estimate_accel_scale(dist: np.ndarray, vecs: np.ndarray, path: Sequence[int]) -> float:
    """Scales 2nd-order acceleration norms onto the same scale as 1st-order edge costs."""
    if len(path) < 4:
        return 1.0
    d_edges = np.array([float(dist[path[i], path[i + 1]]) for i in range(len(path) - 1)], dtype=np.float32)
    v_steps = np.array(
        [float(np.linalg.norm(vecs[path[i + 1]] - vecs[path[i]])) for i in range(len(path) - 1)],
        dtype=np.float32,
    )
    valid = (d_edges > 1e-4) & (v_steps > 1e-4)
    if not np.any(valid):
        return 1.0
    med_d = float(np.median(d_edges[valid]))
    med_v = float(np.median(v_steps[valid]))
    return med_d / med_v


def _combined_path_cost(
    dist: np.ndarray,
    path: Sequence[int],
    vecs: np.ndarray | None,
    accel_weight: float,
    accel_scale: float,
    cut_threshold: float,
) -> float:
    m = len(path)
    total = 0.0
    for i in range(m - 1):
        total += float(dist[path[i], path[i + 1]])

    if vecs is not None and accel_weight > 0.0 and m >= 3:
        w = accel_weight * accel_scale
        for i in range(1, m - 1):
            a, b, c = path[i - 1], path[i], path[i + 1]
            if float(dist[a, b]) > cut_threshold or float(dist[b, c]) > cut_threshold:
                continue
            acc = vecs[c] - 2.0 * vecs[b] + vecs[a]
            total += w * float(np.linalg.norm(acc))
    return total


def _solve_momentum_chain(
    dist: np.ndarray,
    vecs: np.ndarray,
    knn: list[list[int]],
    mf_path: list[int],
    accel_weight: float,
    accel_scale: float,
    cut_threshold: float,
) -> list[int]:
    """Constructs open chains guided by 2nd-order velocity extrapolation (V_pred = 2*V_curr - V_prev)."""
    m = dist.shape[0]
    # Estimate typical non-zero step size from 2nd/3rd nearest neighbors (skipping exact twins)
    k_ref = min(2, len(knn[0]) - 1)
    ref_dists = np.array([dist[i, knn[i][k_ref]] for i in range(m)], dtype=np.float32)
    med_step = float(np.median(ref_dists[ref_dists > 1e-6])) if np.any(ref_dists > 1e-6) else 1.0
    twin_thresh = 1e-3 * med_step

    # Candidate seeds: Multi-Fragment endpoints + most isolated nodes + extremal projections along principal axis
    top_isolated = np.argsort(-ref_dists)[:3].tolist()
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    # Power iteration for top principal axis (avoids full SVD cost)
    pc = centered[int(np.argmax(np.linalg.norm(centered, axis=1)))].copy()
    pc_norm = float(np.linalg.norm(pc))
    if pc_norm > 1e-6:
        pc /= pc_norm
        for _ in range(5):
            pc = centered.T @ (centered @ pc)
            nrm = float(np.linalg.norm(pc))
            if nrm > 1e-6:
                pc /= nrm
        proj = centered @ pc
        extremal = [int(np.argmin(proj)), int(np.argmax(proj))]
    else:
        extremal = []

    interior_seeds = [mf_path[m // 4], mf_path[m // 2], mf_path[(3 * m) // 4]]
    seeds: list[int] = []
    for cand in [mf_path[0], mf_path[-1], *interior_seeds, *extremal, *top_isolated]:
        if cand not in seeds:
            seeds.append(cand)

    best_path = mf_path
    best_cost = _combined_path_cost(dist, mf_path, vecs, accel_weight, accel_scale, cut_threshold)
    w_mom = max(2.2, accel_weight * 3.0) * accel_scale

    for seed in seeds:
        # Try top-4 distinct initial neighbors so cross-leg twins never hide the true stride-1 velocity
        init_neighbors = [v for v in knn[seed] if float(dist[seed, v]) > twin_thresh][:4]
        if not init_neighbors:
            init_neighbors = [knn[seed][0]]

        for first_next in init_neighbors:
            visited = [False] * m
            visited[seed] = True
            visited[first_next] = True
            chain: deque[int] = deque([seed, first_next])

            while len(chain) < m:
                # Evaluate best extension at tail (chain[-2] -> chain[-1] -> v)
                t_prev, t_curr = chain[-2], chain[-1]
                t_pred = 2.0 * vecs[t_curr] - vecs[t_prev]
                t_cands = [v for v in knn[t_curr] if not visited[v]]
                if not t_cands:
                    t_cands = [v for v in range(m) if not visited[v]]

                best_t_v, best_t_score = -1, float("inf")
                for v in t_cands:
                    score = float(dist[t_curr, v]) + w_mom * float(np.linalg.norm(vecs[v] - t_pred))
                    if score < best_t_score:
                        best_t_score = score
                        best_t_v = v

                # Evaluate best extension at head (chain[1] -> chain[0] -> v)
                h_prev, h_curr = chain[1], chain[0]
                h_pred = 2.0 * vecs[h_curr] - vecs[h_prev]
                h_cands = [v for v in knn[h_curr] if not visited[v]]
                if not h_cands:
                    h_cands = [v for v in range(m) if not visited[v]]

                best_h_v, best_h_score = -1, float("inf")
                for v in h_cands:
                    score = float(dist[h_curr, v]) + w_mom * float(np.linalg.norm(vecs[v] - h_pred))
                    if score < best_h_score:
                        best_h_score = score
                        best_h_v = v

                if best_t_score <= best_h_score:
                    visited[best_t_v] = True
                    chain.append(best_t_v)
                else:
                    visited[best_h_v] = True
                    chain.appendleft(best_h_v)

            chain_list = list(chain)
            cost = _combined_path_cost(dist, chain_list, vecs, accel_weight, accel_scale, cut_threshold)
            if cost < best_cost:
                best_cost = cost
                best_path = chain_list

    return best_path


def _run_2opt_pass(path: list[int], dist: np.ndarray, knn: list[list[int]], deadline: float) -> bool:
    """Fast open-path 2-opt using k-NN candidate pruning plus endpoint reversals."""
    m = len(path)
    pos = [0] * m
    for idx, node in enumerate(path):
        pos[node] = idx

    improved = False
    use_full = m <= 120

    for i in range(m - 1):
        if time.perf_counter() >= deadline:
            break

        if use_full:
            j_candidates = range(i + 1, m)
        else:
            cand_set: set[int] = {m - 1}
            if i > 0:
                for nb in knn[path[i - 1]]:
                    p = pos[nb]
                    if p > i:
                        cand_set.add(p)
            for nb in knn[path[i]]:
                p = pos[nb] - 1
                if p > i:
                    cand_set.add(p)
            j_candidates = sorted(cand_set)

        for j in j_candidates:
            if i == 0 and j == m - 1:
                continue

            pi, pj = path[i], path[j]
            old_left = float(dist[path[i - 1], pi]) if i > 0 else 0.0
            old_right = float(dist[pj, path[j + 1]]) if j < m - 1 else 0.0
            new_left = float(dist[path[i - 1], pj]) if i > 0 else 0.0
            new_right = float(dist[pi, path[j + 1]]) if j < m - 1 else 0.0

            if new_left + new_right + IMPROVE_EPS < old_left + old_right:
                path[i : j + 1] = path[i : j + 1][::-1]
                for k_idx in range(i, j + 1):
                    pos[path[k_idx]] = k_idx
                improved = True
                break

    return improved


def _run_or_opt_pass(path: list[int], dist: np.ndarray, knn: list[list[int]], deadline: float) -> bool:
    """Open-path Or-opt relocating blocks of size 1, 2, 3 to k-NN candidate gaps + ends."""
    m = len(path)
    improved = False
    use_full = m <= 120

    for block_size in (1, 2, 3):
        if m <= block_size + 1:
            continue

        pos = [0] * m
        for idx, node in enumerate(path):
            pos[node] = idx

        i = 0
        while i <= m - block_size:
            if time.perf_counter() >= deadline:
                return improved

            b_start = path[i]
            b_end = path[i + block_size - 1]
            prev = path[i - 1] if i > 0 else -1
            nxt = path[i + block_size] if i + block_size < m else -1

            removed = (
                (float(dist[prev, b_start]) if prev != -1 else 0.0)
                + (float(dist[b_end, nxt]) if nxt != -1 else 0.0)
            )
            bridged = float(dist[prev, nxt]) if (prev != -1 and nxt != -1) else 0.0
            remove_delta = bridged - removed

            if use_full:
                gaps = range(0, m + 1)
            else:
                gap_set: set[int] = {0, m}
                for nb in knn[b_start]:
                    p = pos[nb]
                    gap_set.add(p)
                    gap_set.add(p + 1)
                if block_size > 1:
                    for nb in knn[b_end]:
                        p = pos[nb]
                        gap_set.add(p)
                        gap_set.add(p + 1)
                gaps = sorted(gap_set)

            best_delta = -IMPROVE_EPS
            best_gap = -1
            best_rev = False

            for g in gaps:
                if i <= g <= i + block_size:
                    continue
                left = path[g - 1] if g > 0 else -1
                right = path[g] if g < m else -1
                cut = float(dist[left, right]) if (left != -1 and right != -1) else 0.0

                fwd_add = (
                    (float(dist[left, b_start]) if left != -1 else 0.0)
                    + (float(dist[b_end, right]) if right != -1 else 0.0)
                )
                fwd_delta = remove_delta + fwd_add - cut
                if fwd_delta < best_delta:
                    best_delta = fwd_delta
                    best_gap = g
                    best_rev = False

                if block_size > 1:
                    rev_add = (
                        (float(dist[left, b_end]) if left != -1 else 0.0)
                        + (float(dist[b_start, right]) if right != -1 else 0.0)
                    )
                    rev_delta = remove_delta + rev_add - cut
                    if rev_delta < best_delta:
                        best_delta = rev_delta
                        best_gap = g
                        best_rev = True

            if best_gap != -1:
                block = path[i : i + block_size]
                if best_rev:
                    block.reverse()
                del path[i : i + block_size]
                insert_at = best_gap - block_size if best_gap > i else best_gap
                path[insert_at:insert_at] = block
                for idx, node in enumerate(path):
                    pos[node] = idx
                improved = True
            else:
                i += 1

    return improved


def _double_bridge_kick(path: list[int], rng: np.random.Generator) -> list[int]:
    """Non-sequential 4-edge perturbation to escape 2-opt/Or-opt local minima."""
    m = len(path)
    if m < 12:
        return list(path)
    cuts = sorted(rng.choice(np.arange(2, m - 2), size=3, replace=False).tolist())
    a, b, c = cuts
    return path[:a] + path[c:] + path[b:c] + path[a:b]


def _refine_first_order(
    initial_path: list[int],
    dist: np.ndarray,
    knn: list[list[int]],
    time_budget_ms: float,
) -> list[int]:
    if time_budget_ms <= 0.0:
        return list(initial_path)

    deadline = time.perf_counter() + time_budget_ms / 1000.0
    best = list(initial_path)

    def _converge(p: list[int]) -> list[int]:
        while time.perf_counter() < deadline:
            imp2 = _run_2opt_pass(p, dist, knn, deadline)
            impo = _run_or_opt_pass(p, dist, knn, deadline)
            if not imp2 and not impo:
                break
        return p

    best = _converge(best)
    best_cost = sum(float(dist[best[i], best[i + 1]]) for i in range(len(best) - 1))

    # Iterated Local Search (up to 4 Double-Bridge kicks while within budget)
    rng = np.random.default_rng(1337)
    for _ in range(4):
        if time.perf_counter() >= deadline:
            break
        kicked = _converge(_double_bridge_kick(best, rng))
        k_cost = sum(float(dist[kicked[i], kicked[i + 1]]) for i in range(len(kicked) - 1))
        if k_cost + IMPROVE_EPS < best_cost:
            best = kicked
            best_cost = k_cost

    return best


def solve_frame_order(
    dist_matrix: np.ndarray,
    compact_vectors: np.ndarray | None = None,
    dedup_epsilon: float = 1e-4,
    exact_threshold: int = 15,
    time_budget_ms: float = 2000.0,
    knn_k: int = 48,
    accel_weight: float = 1.6,
) -> list[int]:
    """Solves Open TSP with static deduplication, k-NN local search, and 2nd-order velocity continuity."""
    n = dist_matrix.shape[0]
    if n <= 0:
        return []
    if n == 1:
        return [0]
    if n == 2:
        return [0, 1]

    reps, groups, reduced_dist = _deduplicate_frames(dist_matrix, dedup_epsilon)
    m = len(groups)
    reduced_vecs = compact_vectors[np.array(reps, dtype=np.int32)] if compact_vectors is not None else None

    if m == 1:
        rep_order = [0]
    elif m == 2:
        rep_order = [0, 1]
    elif m <= exact_threshold:
        rep_order = _solve_held_karp(reduced_dist)
    else:
        knn = _build_knn(reduced_dist, knn_k)
        mf_raw = _solve_multifragment_knn(reduced_dist, knn)
        mf_refined = _refine_first_order(mf_raw, reduced_dist, knn, time_budget_ms)

        if reduced_vecs is not None and time_budget_ms > 0.0:
            edge_costs = np.array(
                [reduced_dist[mf_refined[i], mf_refined[i + 1]] for i in range(m - 1)],
                dtype=np.float32,
            )
            cut_threshold = _estimate_cut_threshold(edge_costs)
            accel_scale = _estimate_accel_scale(reduced_dist, reduced_vecs, mf_refined)

            mom_path = _solve_momentum_chain(
                reduced_dist, reduced_vecs, knn, mf_refined, accel_weight, accel_scale, cut_threshold
            )

            cost_mf = _combined_path_cost(
                reduced_dist, mf_refined, reduced_vecs, accel_weight, accel_scale, cut_threshold
            )
            cost_mom = _combined_path_cost(
                reduced_dist, mom_path, reduced_vecs, accel_weight, accel_scale, cut_threshold
            )
            rep_order = mom_path if cost_mom + IMPROVE_EPS < cost_mf else mf_refined
        else:
            rep_order = mf_refined

    expanded: list[int] = []
    for rep_idx in rep_order:
        expanded.extend(groups[rep_idx])
    return expanded
