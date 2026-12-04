"""CLI entrypoint and strict permutation validation for Frame Order v2."""

from __future__ import annotations

import sys
from pathlib import Path

from src.features import compute_hybrid_distance_matrix, load_rgb_frames
from src.orientation import determine_orientation
from src.solver import detect_scene_cuts, solve_frame_order


def _assert_exact_permutation(input_names: list[str], ordered_names: list[str]) -> None:
    if len(ordered_names) != len(input_names):
        raise RuntimeError(
            f"Permutation length mismatch: expected {len(input_names)}, got {len(ordered_names)}"
        )
    if set(ordered_names) != set(input_names):
        raise RuntimeError("Output filenames do not form an exact bijection of input filenames")


def order_frames(
    dir_path: Path | str,
    models_dir: Path | None = None,
    use_ml: bool = True,
) -> list[str]:
    """Lists PNG files in dir_path, reconstructs forward 1->N order, and validates permutation."""
    root = Path(dir_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    filenames = sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_file() and entry.name.lower().endswith(".png")
    )

    n = len(filenames)
    if n <= 1:
        return filenames

    frames_rgb = load_rgb_frames(root, filenames)

    if n == 2:
        orient = determine_orientation(frames_rgb, [0, 1], models_dir=models_dir, use_ml=use_ml)
        ordered = [filenames[1], filenames[0]] if orient.should_reverse else filenames
        _assert_exact_permutation(filenames, ordered)
        return ordered

    dist_matrix, compact_vecs = compute_hybrid_distance_matrix(
        frames_rgb, models_dir=models_dir, use_ml=use_ml
    )
    ordered_indices = solve_frame_order(dist_matrix, compact_vectors=compact_vecs)
    cuts = detect_scene_cuts(dist_matrix, ordered_indices)

    orient = determine_orientation(
        frames_rgb,
        ordered_indices,
        cut_positions=cuts,
        models_dir=models_dir,
        use_ml=use_ml,
    )
    if orient.should_reverse:
        ordered_indices.reverse()

    ordered_names = [filenames[idx] for idx in ordered_indices]
    _assert_exact_permutation(filenames, ordered_names)
    return ordered_names


def main() -> int:
    dir_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/frames")
    try:
        ordered = order_frames(dir_arg)
        if ordered:
            sys.stdout.write("\n".join(ordered) + "\n")
        return 0
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"frame-order-v2 error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
