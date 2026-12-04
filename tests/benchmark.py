"""Synthetic + real-video benchmark harness for Frame Order v2 (isolated per-scenario maxRSS)."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIGITS_DIR = PROJECT_ROOT / "examples" / "digits"
REAL_MP4 = PROJECT_ROOT.parent / "frame-order" / "local-samples" / "386675_medium.mp4"

WIDTH = 160
HEIGHT = 90


def _signed_kendall_tau(ranks: list[int]) -> float:
    n = len(ranks)
    if n < 2:
        return 1.0
    conc = 0
    disc = 0
    for i in range(n):
        ri = ranks[i]
        for j in range(i + 1, n):
            if ri < ranks[j]:
                conc += 1
            elif ri > ranks[j]:
                disc += 1
    return (conc - disc) / (n * (n - 1) / 2.0)


def _adjacency_pct(ranks: list[int], group_ids: list[int] | None = None) -> float:
    n = len(ranks)
    if n < 2:
        return 100.0
    hits = 0
    for i in range(n - 1):
        a, b = ranks[i], ranks[i + 1]
        if abs(a - b) == 1:
            hits += 1
        elif group_ids is not None and group_ids[a] == group_ids[b]:
            hits += 1
    return 100.0 * hits / (n - 1)


def _render_scene_frame(
    scene_id: int,
    t: float,
    brightness_scale: float = 1.0,
    brightness_offset: float = 0.0,
    noise_amp: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = xx / WIDTH
    ny = yy / HEIGHT

    if scene_id == 0:
        px = nx + t * 1.4
        py = ny + t * 0.25
        r = 128 + 75 * np.sin(px * 6.5) + 35 * np.cos(py * 9.0)
        g = 120 + 70 * np.cos(px * 4.2 + py * 3.1) + 25 * np.sin(px * 11.0)
        b = 115 + 80 * np.sin(py * 5.5 - px * 2.8)
        cx = 0.15 + 0.7 * t
        cy = 0.5 + 0.18 * np.sin(t * np.pi * 2)
        mask = np.hypot((nx - cx) * (WIDTH / HEIGHT), ny - cy) < 0.16
        r[mask], g[mask], b[mask] = 235, 70, 45
    elif scene_id == 1:
        u = nx * 8 + t * 5.0
        v = ny * 7 - t * 3.5
        r = 35 + 30 * np.sin(u + v)
        g = 110 + 75 * np.sin(u * 0.8) + 30 * np.cos(v * 1.4)
        b = 175 + 65 * np.cos(u * 0.6 - v * 0.9)
        bx = 0.85 - 0.7 * t
        mask = (np.abs(nx - bx) < 0.08) & (np.abs(ny - 0.35) < 0.14)
        r[mask], g[mask], b[mask] = 240, 225, 90
    elif scene_id == 2:
        u = nx * 10 - t * 6.0
        v = ny * 5 + t * 2.0
        r = 45 + 40 * np.cos(v * 1.6)
        g = 140 + 80 * np.sin(u * 0.9 + v * 0.5)
        b = 70 + 45 * np.sin(u * 1.2)
        sx = 0.2 + 0.6 * t
        sy = 0.2 + 0.55 * t
        mask = (np.abs(nx - sx) < 0.09) & (np.abs(ny - sy) < 0.15)
        r[mask], g[mask], b[mask] = 220, 50, 180
    else:
        dx = nx - (0.3 + 0.4 * t)
        dy = ny - 0.5
        rad = np.hypot(dx * 5, dy * 5)
        r = 165 + 75 * np.sin(rad * 2.5 - t * 4.0)
        g = 65 + 55 * np.cos(nx * 6 + t * 3.0)
        b = 155 + 75 * np.cos(rad * 2.0 + t * 3.0)
        mask = np.abs(ny - (0.1 + 0.75 * t)) < 0.07
        r[mask], g[mask], b[mask] = 245, 245, 245

    rgb = np.stack([r, g, b], axis=-1)
    if brightness_scale != 1.0 or brightness_offset != 0.0:
        rgb = rgb * brightness_scale + brightness_offset
    if noise_amp > 0.0 and rng is not None:
        rgb = rgb + rng.uniform(-noise_amp, noise_amp, size=rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _save_scenario(work_dir: Path, slug: str, frames: list[np.ndarray]) -> tuple[Path, list[str]]:
    out = work_dir / slug
    out.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for img in frames:
        name = f"{secrets.token_hex(6)}.png"
        names.append(name)
        Image.fromarray(img, mode="RGB").save(out / name, compress_level=1)
    return out, names


def _run_isolated(label: str, dir_path: Path, ground_truth: list[str], group_ids: list[int] | None = None) -> dict:
    child_code = """
import json, resource, sys, time
from pathlib import Path
from src.main import order_frames
t0 = time.perf_counter()
ordered = order_frames(Path(sys.argv[1]))
elapsed = time.perf_counter() - t0
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({"ordered": ordered, "elapsed": elapsed, "peak_mb": peak_mb}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    res = subprocess.run(
        [sys.executable, "-c", child_code, str(dir_path)],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    ordered = payload["ordered"]
    rank_map = {name: idx for idx, name in enumerate(ground_truth)}
    ranks = [rank_map[name] for name in ordered]
    signed_tau = _signed_kendall_tau(ranks)
    return {
        "label": label,
        "frames": len(ground_truth),
        "adjacency": _adjacency_pct(ranks, group_ids),
        "signed_tau": signed_tau,
        "abs_tau": abs(signed_tau),
        "forward_ok": "Yes" if signed_tau > 0.0 else "No",
        "elapsed": float(payload["elapsed"]),
        "peak_mb": float(payload["peak_mb"]),
    }


def main() -> None:
    work_dir = Path(tempfile.mkdtemp(prefix="frame-order-v2-bench-"))
    results: list[dict] = []

    try:
        # 1. examples/digits (5 frames)
        digits_truth = [
            "27cecfd2.png",
            "4e8585ae.png",
            "79e53b10.png",
            "c93f39e4.png",
            "914dc7bc.png",
        ]
        results.append(_run_isolated("1. examples/digits", DIGITS_DIR, digits_truth))

        # 2. Smooth linear pan (200 frames)
        pan_frames = [_render_scene_frame(0, i / 199.0) for i in range(200)]
        d_pan, n_pan = _save_scenario(work_dir, "linear-pan", pan_frames)
        results.append(_run_isolated("2. Smooth linear pan", d_pan, n_pan))

        # 3. 3 abrupt scene cuts (300 frames: 4 x 75)
        cut_frames = [_render_scene_frame(i // 75, (i % 75) / 74.0) for i in range(300)]
        d_cut, n_cut = _save_scenario(work_dir, "scene-cuts", cut_frames)
        results.append(_run_isolated("3. 3 abrupt scene cuts", d_cut, n_cut))

        # 4. Cyclic back-and-forth motion (150 frames, subtle ambient lighting drift)
        cyc_frames = []
        for i in range(150):
            u = i / 149.0
            sweep = 0.5 - 0.5 * np.cos(2.0 * np.pi * u)
            frame = _render_scene_frame(0, float(sweep))
            # Subtle ambient sky warmth shift across clip (still confuses 1st-order TSP)
            frame[:, :, 0] = np.clip(frame[:, :, 0].astype(np.int16) + int(22 * u), 0, 255).astype(np.uint8)
            cyc_frames.append(frame)
        d_cyc, n_cyc = _save_scenario(work_dir, "cyclic", cyc_frames)
        results.append(_run_isolated("4. Cyclic back-and-forth", d_cyc, n_cyc))

        # 5. Static duplicates + brightness flicker & noise (200 frames)
        rng = np.random.default_rng(2026)
        motion_steps: list[int] = []
        group_ids: list[int] = []
        step = 0
        grp = 0
        for i in range(200):
            is_hold = (40 <= i < 50) or (100 <= i < 110) or (150 <= i < 160)
            if not is_hold and i > 0:
                step += 1
                grp += 1
            motion_steps.append(step)
            group_ids.append(grp)
        max_step = max(1, step)
        flicker_frames = [
            _render_scene_frame(
                0,
                motion_steps[i] / max_step,
                brightness_scale=float(0.8 + rng.random() * 0.4),
                brightness_offset=float((rng.random() * 2 - 1) * 18),
                noise_amp=4.0,
                rng=rng,
            )
            for i in range(200)
        ]
        d_flk, n_flk = _save_scenario(work_dir, "static-flicker", flicker_frames)
        results.append(_run_isolated("5. Static + flicker/noise", d_flk, n_flk, group_ids))

        # 6. Gravitational free-fall (60 frames)
        grav_frames = []
        for i in range(60):
            t = i / 59.0
            img = np.full((HEIGHT, WIDTH, 3), 24, dtype=np.uint8)
            cy = int(10 + (HEIGHT - 22) * (t * t))
            cv2.circle(img, (WIDTH // 2, cy), 8, (240, 180, 50), -1)
            grav_frames.append(img)
        d_grv, n_grv = _save_scenario(work_dir, "gravity", grav_frames)
        results.append(_run_isolated("6. Gravity free-fall", d_grv, n_grv))

        # 7. Expanding radial burst (60 frames)
        burst_frames = []
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        for i in range(60):
            t = i / 59.0
            img = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
            rad = 4.0 + 36.0 * t
            for a in angles:
                px = int(WIDTH / 2 + rad * np.cos(a))
                py = int(HEIGHT / 2 + rad * np.sin(a))
                cv2.circle(img, (px, py), 3, (235, 235, 245), -1)
            burst_frames.append(img)
        d_bst, n_bst = _save_scenario(work_dir, "radial-burst", burst_frames)
        results.append(_run_isolated("7. Expanding radial burst", d_bst, n_bst))

        # 8. Real video (386675_medium.mp4, if locally available + ffmpeg)
        if REAL_MP4.exists() and shutil.which("ffmpeg"):
            real_dir = work_dir / "real-440"
            real_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(REAL_MP4), str(real_dir / "f_%04d.png")],
                check=True,
            )
            real_truth = sorted(p.name for p in real_dir.glob("*.png"))
            results.append(_run_isolated("8. Real video (386675_medium)", real_dir, real_truth))

        print(
            "\n| Scenario | Frames | Adjacency (%) | Signed Tau | |Tau| | Forward OK | Time (s) | Peak RAM (MB) |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
        for r in results:
            print(
                f"| {r['label']} | {r['frames']} | {r['adjacency']:.1f}% | "
                f"{r['signed_tau']:+.3f} | {r['abs_tau']:.3f} | {r['forward_ok']} | "
                f"{r['elapsed']:.3f} | {r['peak_mb']:.1f} |"
            )
        print()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
