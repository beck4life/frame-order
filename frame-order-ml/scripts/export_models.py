"""Export and INT8-quantize offline CPU ONNX models for Frame Order v2."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from transformers import VideoMAEForVideoClassification


MNIST_URLS = [
    "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx",
    "https://huggingface.co/unity/inference-engine-mnist-12/resolve/main/mnist-12.onnx",
]

VIDEOMAE_CANDIDATES = [
    "MCG-NJU/videomae-small-finetuned-ssv2",
    "MCG-NJU/videomae-base-finetuned-ssv2",
]


class MobileNetV3Embedding(nn.Module):
    """Feature trunk producing L2-ready 576-d embeddings per RGB image."""

    def __init__(self) -> None:
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.features(pixel_values)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class VideoMAELogits(nn.Module):
    """Thin wrapper returning classification logits for [B, 16, 3, 224, 224]."""

    def __init__(self, model: VideoMAEForVideoClassification) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits


def export_mobilenet(output_dir: Path) -> Path:
    onnx_path = output_dir / "mobilenetv3_small_embed.onnx"

    if onnx_path.exists():
        print(f"[skip] {onnx_path.name} already exists", file=sys.stderr)
        return onnx_path

    print("[export] MobileNetV3-Small FP32 embedding backbone...", file=sys.stderr)
    model = MobileNetV3Embedding().eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["embeddings"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    # Smoke-verify in ONNX Runtime CPU
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"pixel_values": np.zeros((2, 3, 224, 224), dtype=np.float32)})[0]
    assert out.shape == (2, 576), f"Unexpected MobileNet output shape: {out.shape}"
    print(f"[ok] {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB)", file=sys.stderr)
    return onnx_path


def export_videomae(output_dir: Path) -> Path:
    fp32_path = output_dir / "_videomae_ssv2_fp32.onnx"
    int8_path = output_dir / "videomae_ssv2_int8.onnx"
    labels_path = output_dir / "ssv2_labels.json"

    if int8_path.exists() and labels_path.exists():
        print(f"[skip] {int8_path.name} already exists", file=sys.stderr)
        return int8_path

    last_err: Exception | None = None
    for repo_id in VIDEOMAE_CANDIDATES:
        try:
            print(f"[export] Loading {repo_id}...", file=sys.stderr)
            hf_model = VideoMAEForVideoClassification.from_pretrained(repo_id).eval()
            wrapper = VideoMAELogits(hf_model).eval()
            dummy = torch.randn(1, 16, 3, 224, 224, dtype=torch.float32)

            torch.onnx.export(
                wrapper,
                (dummy,),
                str(fp32_path),
                input_names=["pixel_values"],
                output_names=["logits"],
                dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
                do_constant_folding=True,
            )

            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            fp32_path.unlink(missing_ok=True)

            id2label = {int(k): v for k, v in hf_model.config.id2label.items()}
            labels_path.write_text(
                json.dumps({"model_id": repo_id, "id2label": id2label}, indent=2),
                encoding="utf-8",
            )

            sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            out = sess.run(
                None, {"pixel_values": np.zeros((1, 16, 3, 224, 224), dtype=np.float32)}
            )[0]
            assert out.ndim == 2 and out.shape[0] == 1, f"Unexpected VideoMAE shape: {out.shape}"
            print(
                f"[ok] {int8_path.name} from {repo_id} ({int8_path.stat().st_size / 1e6:.2f} MB, classes={out.shape[1]})",
                file=sys.stderr,
            )
            return int8_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            fp32_path.unlink(missing_ok=True)
            int8_path.unlink(missing_ok=True)
            print(f"[warn] Failed exporting {repo_id}: {exc}", file=sys.stderr)

    raise RuntimeError(f"Could not export any VideoMAE SSv2 candidate: {last_err}")


def download_mnist(output_dir: Path) -> Path:
    mnist_path = output_dir / "mnist_12.onnx"
    if mnist_path.exists():
        print(f"[skip] {mnist_path.name} already exists", file=sys.stderr)
        return mnist_path

    last_err: Exception | None = None
    for url in MNIST_URLS:
        try:
            print(f"[download] Fetching MNIST ONNX from {url}...", file=sys.stderr)
            urllib.request.urlretrieve(url, str(mnist_path))
            sess = ort.InferenceSession(str(mnist_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            out = sess.run(None, {inp_name: np.zeros((1, 1, 28, 28), dtype=np.float32)})[0]
            assert out.shape[-1] == 10, f"Unexpected MNIST output shape: {out.shape}"
            print(f"[ok] {mnist_path.name} ({mnist_path.stat().st_size / 1e3:.1f} KB)", file=sys.stderr)
            return mnist_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            mnist_path.unlink(missing_ok=True)
            print(f"[warn] Failed downloading {url}: {exc}", file=sys.stderr)

    raise RuntimeError(f"Could not download mnist_12.onnx: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export quantized ONNX models for Frame Order v2.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_mobilenet(args.output_dir)
    export_videomae(args.output_dir)
    download_mnist(args.output_dir)


if __name__ == "__main__":
    main()
