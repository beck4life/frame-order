"""TDD test suite across the 3 agreed high-level seams for Frame Order v2."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.main import order_frames
from src.orientation import determine_orientation
from src.solver import solve_frame_order

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIGITS_DIR = PROJECT_ROOT / "examples" / "digits"

EXPECTED_DIGITS_FORWARD = [
    "27cecfd2.png",
    "4e8585ae.png",
    "79e53b10.png",
    "c93f39e4.png",
    "914dc7bc.png",
]


def _path_cost(dist: np.ndarray, order: list[int]) -> float:
    return float(sum(dist[order[i], order[i + 1]] for i in range(len(order) - 1)))


def _assert_valid_permutation(order: list[int], n: int) -> None:
    assert len(order) == n
    assert set(order) == set(range(n))


def _brute_force_optimal_cost(dist: np.ndarray) -> float:
    n = dist.shape[0]
    used = [False] * n
    best = float("inf")

    def dfs(depth: int, last: int, acc: float) -> None:
        nonlocal best
        if acc >= best:
            return
        if depth == n:
            best = acc
            return
        for nxt in range(n):
            if used[nxt]:
                continue
            used[nxt] = True
            step = 0.0 if depth == 0 else float(dist[last, nxt])
            dfs(depth + 1, nxt, acc + step)
            used[nxt] = False

    dfs(0, -1, 0.0)
    return best


def _adjacency_pct(recovered_ranks: list[int]) -> float:
    if len(recovered_ranks) < 2:
        return 100.0
    hits = sum(
        1 for i in range(len(recovered_ranks) - 1) if abs(recovered_ranks[i + 1] - recovered_ranks[i]) == 1
    )
    return 100.0 * hits / (len(recovered_ranks) - 1)


def _make_gravity_clip(num_frames: int = 36, size: int = 128) -> list[np.ndarray]:
    """Ball accelerating downward under gravity y(t) = y0 + 0.5 * g * t^2."""
    frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = i / (num_frames - 1)
        img = np.full((size, size, 3), 24, dtype=np.uint8)
        cy = int(14 + (size - 32) * (t * t))
        cx = size // 2
        cv2.circle(img, (cx, cy), 10, (240, 180, 50), -1)
        frames.append(img)
    return frames


def _make_expanding_burst_clip(num_frames: int = 36, size: int = 128) -> list[np.ndarray]:
    """Particles expanding radially outward from center with positive divergence."""
    frames: list[np.ndarray] = []
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for i in range(num_frames):
        t = i / (num_frames - 1)
        img = np.full((size, size, 3), 18, dtype=np.uint8)
        radius = 6.0 + 48.0 * t
        for a in angles:
            px = int(size / 2 + radius * np.cos(a))
            py = int(size / 2 + radius * np.sin(a))
            cv2.circle(img, (px, py), 4, (235, 235, 245), -1)
        frames.append(img)
    return frames


# ---------------------------------------------------------------------------
# Seam 2: Pure Sequence Reconstruction Solver (1st + 2nd Order Open TSP)
# ---------------------------------------------------------------------------


def test_solver_trivial_counts() -> None:
    assert solve_frame_order(np.zeros((0, 0), dtype=np.float32)) == []
    assert solve_frame_order(np.zeros((1, 1), dtype=np.float32)) == [0]
    d2 = np.array([[0.0, 2.5], [2.5, 0.0]], dtype=np.float32)
    _assert_valid_permutation(solve_frame_order(d2), 2)


def test_solver_deduplicates_static_frames_consecutively() -> None:
    coords = np.array([0.0, 20.0, 1e-5, 10.0, 20.00002, 2e-5, 10.00001, 20.00001], dtype=np.float32)
    dist = np.abs(coords[:, None] - coords[None, :]).astype(np.float32)

    order = solve_frame_order(dist, dedup_epsilon=1e-3)
    _assert_valid_permutation(order, len(coords))

    ordered_rounded = [int(round(float(coords[i]))) for i in order]
    assert ordered_rounded in (
        [0, 0, 0, 10, 10, 20, 20, 20],
        [20, 20, 20, 10, 10, 0, 0, 0],
    )


def test_solver_held_karp_exact_optimality() -> None:
    rng = np.random.default_rng(42)
    for n in (5, 7, 9):
        raw = rng.uniform(0.1, 10.0, size=(n, n)).astype(np.float32)
        dist = 0.5 * (raw + raw.T)
        np.fill_diagonal(dist, 0.0)

        optimal = _brute_force_optimal_cost(dist)
        order = solve_frame_order(dist, dedup_epsilon=0.0)
        _assert_valid_permutation(order, n)
        assert abs(_path_cost(dist, order) - optimal) < 1e-4


def test_solver_local_search_improves_multifragment_on_trap_graph() -> None:
    rng = np.random.default_rng(99)
    n = 25
    pts = rng.uniform(0.0, 100.0, size=(n, 2)).astype(np.float32)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1).astype(np.float32)

    mf_only = solve_frame_order(dist, dedup_epsilon=0.0, time_budget_ms=0.0)
    refined = solve_frame_order(dist, dedup_epsilon=0.0, time_budget_ms=1000.0)

    _assert_valid_permutation(mf_only, n)
    _assert_valid_permutation(refined, n)
    assert _path_cost(dist, refined) < _path_cost(dist, mf_only) - 1e-4


def test_solver_second_order_continuity_separates_cyclic_back_and_forth() -> None:
    """100-frame cyclic back-and-forth trajectory where 1st-order TSP interleaves but 2nd-order separates."""
    n = 100
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # Cyclic sweep 0 -> 1 -> 0 with modest ambient progression (1st-order TSP still interleaves heavily)
    sweep = 0.5 - 0.5 * np.cos(2.0 * np.pi * t)
    freqs = np.arange(1, 9, dtype=np.float32)
    vecs = np.concatenate(
        [
            np.sin(sweep[:, None] * freqs[None, :] * np.pi),
            np.cos(sweep[:, None] * freqs[None, :] * np.pi),
            (0.6 * t)[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    perm = rng.permutation(n)
    shuffled_vecs = vecs[perm]
    dist = np.linalg.norm(shuffled_vecs[:, None, :] - shuffled_vecs[None, :, :], axis=-1).astype(np.float32)

    # Confirm 1st-order alone fails badly on this cyclic trajectory
    first_order = solve_frame_order(dist, compact_vectors=None, dedup_epsilon=0.0)
    first_adj = _adjacency_pct([int(perm[idx]) for idx in first_order])
    assert first_adj < 60.0, f"Test fixture should challenge 1st-order TSP, got {first_adj:.1f}%"

    # With 2nd-order velocity continuity, trajectory separates cleanly
    order = solve_frame_order(dist, compact_vectors=shuffled_vecs, dedup_epsilon=0.0)
    _assert_valid_permutation(order, n)

    recovered = [int(perm[idx]) for idx in order]
    adj = _adjacency_pct(recovered)
    assert adj >= 92.0, f"Expected >= 92% adjacency on cyclic back-and-forth, got {adj:.1f}%"


# ---------------------------------------------------------------------------
# Seam 3: Offline CPU Arrow-of-Time Orientation Ensemble
# ---------------------------------------------------------------------------


def test_orientation_antisymmetric_on_gravity_clip() -> None:
    fwd = _make_gravity_clip()
    rev = list(reversed(fwd))

    res_fwd = determine_orientation(fwd, list(range(len(fwd))), use_ml=False)
    res_rev = determine_orientation(rev, list(range(len(rev))), use_ml=False)

    assert res_fwd.should_reverse is False, f"Expected forward gravity kept: {res_fwd}"
    assert res_rev.should_reverse is True, f"Expected reversed gravity flipped: {res_rev}"


def test_orientation_antisymmetric_on_expanding_burst_clip() -> None:
    fwd = _make_expanding_burst_clip()
    rev = list(reversed(fwd))

    res_fwd = determine_orientation(fwd, list(range(len(fwd))), use_ml=False)
    res_rev = determine_orientation(rev, list(range(len(rev))), use_ml=False)

    assert res_fwd.should_reverse is False, f"Expected forward burst kept: {res_fwd}"
    assert res_rev.should_reverse is True, f"Expected reversed burst flipped: {res_rev}"


def test_orientation_antisymmetric_on_digits_fixture() -> None:
    fwd = [np.asarray(Image.open(DIGITS_DIR / name).convert("RGB")) for name in EXPECTED_DIGITS_FORWARD]
    rev = list(reversed(fwd))

    res_fwd = determine_orientation(fwd, list(range(len(fwd))))
    res_rev = determine_orientation(rev, list(range(len(rev))))

    assert res_fwd.should_reverse is False, f"Expected 1->5 kept: {res_fwd}"
    assert res_rev.should_reverse is True, f"Expected 5->1 flipped: {res_rev}"


# ---------------------------------------------------------------------------
# Seam 1: CLI & Pipeline End-to-End Contract Boundary
# ---------------------------------------------------------------------------


def test_cli_edge_cases_and_non_png_filtering() -> None:
    with tempfile.TemporaryDirectory(prefix="frame-order-v2-edge-") as tmp:
        root = Path(tmp)
        (root / "notes.txt").write_text("ignore", encoding="utf-8")
        (root / "subdir.png").mkdir()

        # N = 0
        r0 = subprocess.run(
            [sys.executable, "-m", "src.main", str(root)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r0.returncode == 0
        assert r0.stdout == ""
        assert r0.stderr == ""

        # N = 1 (RGBA PNG)
        Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(root / "only.png")
        r1 = subprocess.run(
            [sys.executable, "-m", "src.main", str(root)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r1.returncode == 0
        assert r1.stdout.strip().splitlines() == ["only.png"]
        assert r1.stderr == ""

        # N = 2
        Image.new("RGB", (32, 32), (0, 255, 0)).save(root / "second.png")
        r2 = subprocess.run(
            [sys.executable, "-m", "src.main", str(root)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r2.returncode == 0
        assert sorted(r2.stdout.strip().splitlines()) == ["only.png", "second.png"]
        assert r2.stderr == ""


def test_cli_error_routes_to_stderr_with_nonzero_exit() -> None:
    missing = Path(tempfile.gettempdir()) / "frame-order-v2-nonexistent-99999"
    res = subprocess.run(
        [sys.executable, "-m", "src.main", str(missing)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert res.stdout == ""
    assert len(res.stderr.strip()) > 0


def test_order_frames_handles_grayscale_pngs() -> None:
    with tempfile.TemporaryDirectory(prefix="frame-order-v2-gray-") as tmp:
        root = Path(tmp)
        names = ["g0.png", "g1.png", "g2.png", "g3.png"]
        for idx, name in enumerate(names):
            arr = np.full((32, 32), 20, dtype=np.uint8)
            arr[:, idx * 7 : idx * 7 + 8] = 240
            Image.fromarray(arr, mode="L").save(root / name)

        ordered = order_frames(root)
        assert ordered in (names, list(reversed(names)))


def test_cli_reconstructs_examples_digits_strictly_forward_1_to_5() -> None:
    ordered = order_frames(DIGITS_DIR)
    assert ordered == EXPECTED_DIGITS_FORWARD, f"Expected strict 1->5, got {ordered}"

    res = subprocess.run(
        [sys.executable, "-m", "src.main", str(DIGITS_DIR)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert res.stderr == "", f"Unexpected stderr: {res.stderr}"
    assert res.stdout.strip().splitlines() == EXPECTED_DIGITS_FORWARD
