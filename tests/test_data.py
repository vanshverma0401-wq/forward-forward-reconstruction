import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest


def image_idx(values):
    array = np.asarray(values, dtype=np.uint8)
    return struct.pack(">IIII", 2051, *array.shape) + array.tobytes()


def label_idx(values):
    array = np.asarray(values, dtype=np.uint8)
    return struct.pack(">II", 2049, len(array)) + array.tobytes()


def test_idx_pair_preserves_examples_and_pixels():
    from ff_study.data import parse_idx_pair

    images, labels = parse_idx_pair(image_idx([[[0, 255]], [[128, 64]]]), label_idx([3, 7]))
    assert images.shape == (2, 1, 2)
    assert images.dtype == np.uint8
    assert images[0, 0, 1] == 255
    np.testing.assert_array_equal(labels, [3, 7])


@pytest.mark.parametrize("broken", [b"", struct.pack(">IIII", 2051, 2, 28, 28), struct.pack(">IIII", 999, 0, 28, 28)])
def test_bad_idx_is_rejected(broken):
    from ff_study.data import parse_idx_pair

    with pytest.raises(ValueError):
        parse_idx_pair(broken, label_idx([0]))


def test_mismatched_labels_and_nonclass_values_are_rejected():
    from ff_study.data import parse_idx_pair

    with pytest.raises(ValueError, match="count"):
        parse_idx_pair(image_idx([[[1]], [[2]]]), label_idx([0]))
    with pytest.raises(ValueError, match="label"):
        parse_idx_pair(image_idx([[[1]]]), label_idx([10]))


def test_cached_checksum_failure_stops_before_parsing(tmp_path):
    from ff_study.data import verify_file

    p = tmp_path / "source.gz"
    p.write_bytes(gzip.compress(b"fixture"))
    digest = hashlib.md5(p.read_bytes()).hexdigest()
    assert verify_file(p, digest)["bytes"] == p.stat().st_size
    p.write_bytes(p.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        verify_file(p, digest)


def test_frozen_split_is_disjoint_complete_and_reproducible():
    from ff_study.data import split_indices

    train, val = split_indices(60, 50, 123)
    train2, val2 = split_indices(60, 50, 123)
    np.testing.assert_array_equal(train, train2)
    np.testing.assert_array_equal(val, val2)
    assert len(set(train) & set(val)) == 0
    assert set(train) | set(val) == set(range(60))
    assert len(train) == 50 and len(val) == 10
    with pytest.raises(ValueError):
        split_indices(60, 60, 123)


def test_development_resources_never_include_test_files():
    from ff_study.data import resources

    for dataset in ("mnist", "fashion_mnist"):
        files = resources(dataset)
        assert len(files) == 2
        assert all("train-" in item["filename"] and "t10k" not in item["url"] for item in files)


def test_cached_training_pipeline_is_stable_normalized_and_offline(tmp_path, monkeypatch):
    from ff_study import data

    images = np.zeros((60_000, 28, 28), dtype=np.uint8)
    images[:, 0, :2] = [128, 255]
    labels = np.arange(60_000, dtype=np.uint32).astype(np.uint8) % 10
    image_content = gzip.compress(image_idx(images), compresslevel=1, mtime=0)
    label_content = gzip.compress(label_idx(labels), compresslevel=1, mtime=0)
    monkeypatch.setitem(data._TRAIN, "mnist", (
        "https://example.invalid/", hashlib.md5(image_content).hexdigest(), hashlib.md5(label_content).hexdigest()
    ))
    directory = tmp_path / "mnist"
    directory.mkdir()
    (directory / "train-images-idx3-ubyte.gz").write_bytes(image_content)
    label_path = directory / "train-labels-idx1-ubyte.gz"
    label_path.write_bytes(label_content)

    def forbid_network(*args, **kwargs):
        raise AssertionError("Cached training validation must be offline")

    monkeypatch.setattr(data.requests, "get", forbid_network)
    first = data.load_training("mnist", tmp_path)
    second = data.prepare_training("mnist", tmp_path)
    assert first["manifest"] == second
    assert first["train_x"].shape == (50_000, 784)
    assert first["train_x"].dtype == np.float32
    assert first["train_x"][0, 0] == np.float32(128 / 255)
    assert first["train_x"][0, 1] == 1
    assert sum(second["validation_class_counts"]) == 10_000
    assert second["train_ids_sha256"] == hashlib.sha256(first["train_ids"].astype("<i8").tobytes()).hexdigest()
    assert not any("t10k" in p.name for p in directory.iterdir())
    manifest_path = directory / "manifest.json"
    previous_manifest = manifest_path.read_bytes()
    with monkeypatch.context() as scoped:
        def interrupted_replace(self, target):
            raise OSError("Simulated interruption before atomic replacement")

        scoped.setattr(Path, "replace", interrupted_replace)
        with pytest.raises(OSError, match="interruption"):
            data.prepare_training("mnist", tmp_path)
    assert manifest_path.read_bytes() == previous_manifest
    label_path.write_bytes(label_content + b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        data.load_training("mnist", tmp_path)
