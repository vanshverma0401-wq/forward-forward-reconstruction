"""Train-only benchmark acquisition with source hashes and fixed split IDs."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

from .records import write_json_atomic


_TRAIN = {
    "mnist": (
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "fashion_mnist": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "25c81989df183df01b3e8a0aad5dffbe",
    ),
}


def resources(dataset: str) -> list[dict]:
    """Return only the two official-training-pool resources; never test files."""
    if dataset not in _TRAIN:
        raise ValueError(f"Unknown dataset: {dataset}")
    base, image_hash, label_hash = _TRAIN[dataset]
    return [
        {"filename": name, "url": base + name, "md5": digest}
        for name, digest in (
            ("train-images-idx3-ubyte.gz", image_hash),
            ("train-labels-idx1-ubyte.gz", label_hash),
        )
    ]


def verify_file(path: Path, expected_md5: str) -> dict:
    content = Path(path).read_bytes()
    digest = hashlib.md5(content).hexdigest()
    if digest != expected_md5:
        raise ValueError(f"Source checksum mismatch: {path}")
    return {
        "bytes": len(content),
        "md5": digest,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def parse_idx_pair(image_bytes: bytes, label_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    if len(image_bytes) < 16 or len(label_bytes) < 8:
        raise ValueError("Truncated IDX header")
    magic, count, rows, cols = struct.unpack(">IIII", image_bytes[:16])
    label_magic, label_count = struct.unpack(">II", label_bytes[:8])
    if magic != 2051 or label_magic != 2049 or min(count, rows, cols) <= 0:
        raise ValueError("Invalid IDX format or dimensions")
    if count != label_count:
        raise ValueError("Image and label count disagree")
    if len(image_bytes) != 16 + count * rows * cols or len(label_bytes) != 8 + count:
        raise ValueError("IDX byte count disagrees with header")
    images = np.frombuffer(image_bytes, dtype=np.uint8, offset=16).reshape(count, rows, cols)
    labels = np.frombuffer(label_bytes, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("Invalid class label")
    return images, labels


def split_indices(count: int, train_size: int = 50_000, seed: int = 20_261_207):
    if not 0 < train_size < count:
        raise ValueError("Training size must leave a nonempty validation pool")
    permutation = np.random.default_rng(seed).permutation(count)
    return np.sort(permutation[:train_size]), np.sort(permutation[train_size:])


def prepare_training(dataset: str, root: Path) -> dict:
    """Acquire/verify training data and persist provenance, without test access."""
    directory = Path(root) / dataset
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for resource in resources(dataset):
        path = directory / resource["filename"]
        if not path.exists():
            response = requests.get(resource["url"], timeout=(10, 60))
            response.raise_for_status()
            partial = path.with_suffix(path.suffix + ".partial")
            partial.write_bytes(response.content)
            verify_file(partial, resource["md5"])
            partial.replace(path)
        records.append({**resource, **verify_file(path, resource["md5"])})
    images, labels = parse_idx_pair(
        gzip.decompress((directory / records[0]["filename"]).read_bytes()),
        gzip.decompress((directory / records[1]["filename"]).read_bytes()),
    )
    if images.shape != (60_000, 28, 28):
        raise ValueError("Benchmark training pool must contain 60,000 28x28 images")
    train_ids, val_ids = split_indices(len(labels))
    manifest_path = directory / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    created_at = datetime.now(timezone.utc).isoformat()
    if previous.get("resources") == records:
        created_at = previous.get("retrieved_or_verified_at_utc", created_at)
    manifest = {
        "dataset": dataset,
        "retrieved_or_verified_at_utc": created_at,
        "resources": records,
        "image_shape": list(images.shape),
        "official_test_downloaded": False,
        "split_seed": 20_261_207,
        "train_count": len(train_ids),
        "validation_count": len(val_ids),
        "train_ids_sha256": hashlib.sha256(train_ids.astype("<i8").tobytes()).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(val_ids.astype("<i8").tobytes()).hexdigest(),
        "train_class_counts": np.bincount(labels[train_ids], minlength=10).tolist(),
        "validation_class_counts": np.bincount(labels[val_ids], minlength=10).tolist(),
        "checksum_reference": "https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/mnist.py",
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def load_training(dataset: str, root: Path) -> dict:
    """Load verified training/validation data as float32 pixels and int64 labels."""
    manifest = prepare_training(dataset, root)
    directory = Path(root) / dataset
    files = resources(dataset)
    images, labels = parse_idx_pair(
        gzip.decompress((directory / files[0]["filename"]).read_bytes()),
        gzip.decompress((directory / files[1]["filename"]).read_bytes()),
    )
    train_ids, val_ids = split_indices(len(labels))
    return {
        "train_x": images[train_ids].reshape(-1, 784).astype(np.float32) / 255.0,
        "train_y": labels[train_ids].astype(np.int64),
        "validation_x": images[val_ids].reshape(-1, 784).astype(np.float32) / 255.0,
        "validation_y": labels[val_ids].astype(np.int64),
        "train_ids": train_ids,
        "validation_ids": val_ids,
        "manifest": manifest,
    }
