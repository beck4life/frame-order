"""Hybrid feature extraction: quantized ONNX MobileNetV3 embeddings + multi-scale perceptual descriptors."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.spatial.distance import cdist

ort.set_default_logger_severity(3)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_MOBILENET_CACHE: dict[str, ort.InferenceSession] = {}


def get_models_dir(models_dir: Path | None = None) -> Path:
    if models_dir is not None:
        return models_dir
    env_dir = os.environ.get("FRAME_ORDER_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "models"


def load_rgb_frames(
    dir_path: Path, filenames: list[str], max_workers: int | None = None, work_size: int = 224
) -> list[np.ndarray]:
    """Loads PNGs in parallel, converts RGB/RGBA/grayscale to uint8 RGB, and bounds working resolution."""
    if not filenames:
        return []
    workers = max_workers or min(16, max(4, (os.cpu_count() or 4)))

    def _load_one(name: str) -> np.ndarray:
        with Image.open(dir_path / name) as img:
            rgb = img.convert("RGB")
            if rgb.width > work_size or rgb.height > work_size:
                rgb = rgb.resize((work_size, work_size), Image.Resampling.BILINEAR)
            return np.asarray(rgb, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=min(workers, len(filenames))) as pool:
        return list(pool.map(_load_one, filenames))


def _encode_single_perceptual(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes exposure-invariant multi-scale (32x32 + 16x16) perceptual and compact vectors."""
    fine = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    coarse = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)

    def _to_norm_ycbcr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b

        mean_y = float(y.mean())
        y_centered = y - mean_y
        std_y = float(np.sqrt(np.mean(y_centered * y_centered)))

        if std_y > 1e-5:
            norm_y = y_centered / std_y
            chroma_scale = 1.0 / max(std_y, 0.05)
            norm_cb = cb * chroma_scale
            norm_cr = cr * chroma_scale
        else:
            norm_y = np.zeros_like(y)
            norm_cb = cb
            norm_cr = cr
        return norm_y, norm_cb, norm_cr

    fy, fcb, fcr = _to_norm_ycbcr(fine)
    cy, ccb, ccr = _to_norm_ycbcr(coarse)

    # Lightly smooth luminance before Sobel so edges tolerate small fast-pan shifts
    fy_blur = cv2.GaussianBlur(fy, (3, 3), 0.6)
    gx = cv2.Sobel(fy_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fy_blur, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy) * (1.0 / 8.0)

    fine_pixels = 32 * 32
    coarse_pixels = 16 * 16

    perceptual = np.concatenate(
        [
            (fy * (0.22 / fine_pixels)).ravel(),
            (fcb * (0.22 / fine_pixels)).ravel(),
            (fcr * (0.22 / fine_pixels)).ravel(),
            (edge * (0.35 / fine_pixels)).ravel(),
            (cy * (0.18 / coarse_pixels)).ravel(),
            (ccb * (0.18 / coarse_pixels)).ravel(),
            (ccr * (0.18 / coarse_pixels)).ravel(),
        ]
    ).astype(np.float32)

    compact = np.concatenate(
        [
            (cy * 0.45).ravel(),
            (ccb * 0.35).ravel(),
            (ccr * 0.35).ravel(),
        ]
    ).astype(np.float32)
    c_norm = float(np.linalg.norm(compact))
    if c_norm > 1e-6:
        compact /= c_norm

    return perceptual, compact


def _get_mobilenet_session(model_path: Path) -> ort.InferenceSession:
    key = str(model_path)
    if key not in _MOBILENET_CACHE:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 4)))
        _MOBILENET_CACHE[key] = ort.InferenceSession(
            key, sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _MOBILENET_CACHE[key]


def extract_ml_embeddings(
    frames_rgb: list[np.ndarray],
    models_dir: Path | None = None,
    batch_size: int = 32,
) -> np.ndarray | None:
    """Computes L2-normalized 576-d visual embeddings via FP32 MobileNetV3-Small ONNX."""
    model_path = get_models_dir(models_dir) / "mobilenetv3_small_embed.onnx"
    if not model_path.exists():
        sys.stderr.write(f"frame-order-v2 warning: missing embedding model {model_path}\n")
        return None

    sess = _get_mobilenet_session(model_path)
    input_name = sess.get_inputs()[0].name
    n = len(frames_rgb)
    embeddings = np.empty((n, 576), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = np.empty((end - start, 3, 224, 224), dtype=np.float32)
        for j, frame in enumerate(frames_rgb[start:end]):
            if frame.shape[0] != 224 or frame.shape[1] != 224:
                resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            else:
                resized = frame
            batch[j] = resized.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD

        out = sess.run(None, {input_name: batch})[0].astype(np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-6)
        embeddings[start:end] = out / norms

    return embeddings


def _median_nn_scale(dist: np.ndarray) -> float:
    n = dist.shape[0]
    if n < 2:
        return 1.0
    masked = dist.copy()
    np.fill_diagonal(masked, np.inf)
    nn = masked.min(axis=1)
    positive = nn[nn > 1e-6]
    if positive.size == 0:
        return 1.0
    return float(np.median(positive))


def compute_hybrid_distance_matrix(
    frames_rgb: list[np.ndarray],
    models_dir: Path | None = None,
    use_ml: bool = True,
    ml_weight: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes fused symmetric float32 distance matrix (N, N) and compact vectors (N, 768)."""
    n = len(frames_rgb)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 768), dtype=np.float32)

    perceptual_list: list[np.ndarray] = []
    compact_list: list[np.ndarray] = []
    for frame in frames_rgb:
        p_vec, c_vec = _encode_single_perceptual(frame)
        perceptual_list.append(p_vec)
        compact_list.append(c_vec)

    perceptual_mat = np.vstack(perceptual_list)
    compact_mat = np.vstack(compact_list)

    d_px = cdist(perceptual_mat, perceptual_mat, metric="cityblock").astype(np.float32)
    np.fill_diagonal(d_px, 0.0)
    scale_px = _median_nn_scale(d_px)
    d_px_norm = d_px / scale_px

    if use_ml and n >= 3:
        embeddings = extract_ml_embeddings(frames_rgb, models_dir=models_dir)
        if embeddings is not None:
            d_ml = np.clip(1.0 - embeddings @ embeddings.T, 0.0, 2.0).astype(np.float32)
            np.fill_diagonal(d_ml, 0.0)
            p90_ml = float(np.percentile(d_ml, 90))
            scale_ml = _median_nn_scale(d_ml)
            # Only fuse semantic embeddings when they carry meaningful dynamic range
            if p90_ml > 0.05 and scale_ml > 1e-4:
                d_ml_norm = d_ml / scale_ml
                fused = ((1.0 - ml_weight) * d_px_norm + ml_weight * d_ml_norm).astype(np.float32)
                np.fill_diagonal(fused, 0.0)
                return fused, compact_mat

    return d_px_norm.astype(np.float32), compact_mat
