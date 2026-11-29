"""Exercise cache identities and resume boundaries without pretrained inference.

Tests keep real image decoding, prescribed torchvision preprocessing, cache
arrays and file hashes. A tiny deterministic encoder replaces ResNet18. Only
the temporary placeholder weight file receives a stubbed accepted checksum;
all other files are hashed by the production SHA256 implementation.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from crisismmd import features as cache_module
from crisismmd.common import read_json, sha256 as real_sha256, write_json


class TinyEncoder(nn.Module):
    """Retain a real parameter so freezing and inference mode are observable."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.fc = nn.Linear(512, 3)
        self.observations = []

    def forward(self, images):
        self.observations.append({
            "examples": len(images),
            "training": self.training,
            "requires_grad": [parameter.requires_grad for parameter in self.parameters()],
            "grad_enabled": torch.is_grad_enabled(),
            "inference_mode": torch.is_inference_mode_enabled(),
            "identity_head": isinstance(self.fc, nn.Identity),
        })
        values = images.mean(dim=(1, 2, 3)).unsqueeze(1) * self.scale
        return self.fc(values.expand(-1, 512))


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.directory = self.root / "data/cache/resnet18"
        self.metadata_path = self.directory / "metadata.json"
        self.feature_path = self.directory / "features.npy"
        self.done_path = self.directory / "completed.npy"
        self.index_path = self.directory / "index.json"
        self.identifiers = ["101_0", "102_0", "103_0"]

        # Deliberately use non-sorted input order to test ID-to-row alignment.
        audit = {}
        for image_id, colour in (("103_0", (200, 100, 50)), ("101_0", (30, 80, 120)), ("102_0", (90, 40, 10))):
            relative = f"sample/{image_id}.png"
            path = self.root / "data/raw/images" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 10), colour).save(path)
            audit[image_id] = {"valid": True, "image_path": relative, "sha256": real_sha256(path)}
        self.audit = audit
        write_json(self.root / "data/processed/image_audit.json", audit)
        write_json(self.root / "configs/environment.json", {})

        weights = cache_module.ResNet18_Weights.IMAGENET1K_V1
        self.weight_path = self.root / "data/weights/checkpoints" / weights.url.rsplit("/", 1)[-1]
        self.weight_path.parent.mkdir(parents=True, exist_ok=True)
        self.weight_path.write_bytes(b"test-only placeholder; never passed to a real encoder")
        self.accepted_weight_hash = "f37072fd" + "0" * 56

        def selective_sha256(path):
            if Path(path).resolve() == self.weight_path.resolve():
                return self.accepted_weight_hash
            return real_sha256(path)

        checksum_patch = patch.object(cache_module, "sha256", side_effect=selective_sha256)
        checksum_patch.start()
        self.addCleanup(checksum_patch.stop)
        network_patch = patch.object(
            cache_module.torch.hub, "download_url_to_file",
            side_effect=AssertionError("Cache tests must never download weights"),
        )
        self.download = network_patch.start()
        self.addCleanup(network_patch.stop)
        self.encoders = []

        def new_encoder(*, weights):
            self.assertIs(weights, cache_module.ResNet18_Weights.IMAGENET1K_V1)
            encoder = TinyEncoder()
            self.encoders.append(encoder)
            return encoder

        encoder_patch = patch.object(cache_module, "resnet18", side_effect=new_encoder)
        self.encoder_factory = encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        previous_hub_directory = torch.hub.get_dir()
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.hub.set_dir, previous_hub_directory)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def build(self):
        return cache_module.cache_features(self.root, batch_size=2, threads=1, num_workers=0)

    def test_fresh_cache_has_aligned_frozen_eval_512d_features(self):
        metadata = self.build()
        array = np.load(self.feature_path, allow_pickle=False)
        self.assertEqual(array.shape, (3, 512))
        self.assertEqual(array.dtype, np.float32)
        self.assertTrue(np.isfinite(array).all())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["completed_images"], 3)
        self.assertEqual(metadata["features_sha256"], real_sha256(self.feature_path))
        self.assertEqual(metadata["index_sha256"], real_sha256(self.index_path))
        self.assertEqual(read_json(self.index_path), {image_id: i for i, image_id in enumerate(self.identifiers)})
        np.testing.assert_array_equal(np.load(self.done_path, allow_pickle=False), np.ones(3, dtype=bool))
        self.assertEqual(len(self.encoders), 1)
        observations = self.encoders[0].observations
        self.assertEqual(sum(item["examples"] for item in observations), 3)
        for item in observations:
            self.assertFalse(item["training"])
            self.assertFalse(any(item["requires_grad"]))
            self.assertFalse(item["grad_enabled"])
            self.assertTrue(item["inference_mode"])
            self.assertTrue(item["identity_head"])
        transform = cache_module.ResNet18_Weights.IMAGENET1K_V1.transforms()
        for position, image_id in enumerate(self.identifiers):
            with Image.open(self.root / "data/raw/images" / self.audit[image_id]["image_path"]) as image:
                expected = float(transform(image.convert("RGB")).mean())
            np.testing.assert_allclose(array[position], expected, atol=1e-6, rtol=1e-6)
        self.download.assert_not_called()

    def test_completed_cache_reuse_never_constructs_encoder_or_new_run(self):
        first_metadata = self.build()
        original_hash = real_sha256(self.feature_path)
        original_log = (self.root / "logs/environment/runs.jsonl").read_bytes()
        with patch.object(cache_module, "resnet18", side_effect=AssertionError("Encoder must not be constructed")) as encoder:
            with patch.object(cache_module, "RunTracker", side_effect=AssertionError("Reuse must not start model run")) as tracker:
                reused_metadata = self.build()
        self.assertEqual(reused_metadata, first_metadata)
        self.assertEqual(real_sha256(self.feature_path), original_hash)
        self.assertEqual((self.root / "logs/environment/runs.jsonl").read_bytes(), original_log)
        encoder.assert_not_called()
        tracker.assert_not_called()
        self.download.assert_not_called()

    def test_tampered_completed_index_is_rejected_even_with_updated_hash(self):
        original_metadata = self.build()
        wrong_index = {"101_0": 1, "102_0": 0, "103_0": 2}
        for update_recorded_hash in (False, True):
            with self.subTest(update_recorded_hash=update_recorded_hash):
                write_json(self.index_path, wrong_index)
                metadata = dict(original_metadata)
                if update_recorded_hash:
                    metadata["index_sha256"] = real_sha256(self.index_path)
                write_json(self.metadata_path, metadata)
                with patch.object(cache_module, "resnet18") as encoder:
                    with self.assertRaisesRegex(ValueError, "index mismatch"):
                        self.build()
                    encoder.assert_not_called()

    def test_partial_mask_shape_and_dtype_rejected_before_encoder(self):
        original_metadata = self.build()
        invalid_masks = (
            np.ones(2, dtype=bool),
            np.ones((3, 1), dtype=bool),
            np.ones(3, dtype=np.int64),
        )
        for mask in invalid_masks:
            with self.subTest(shape=mask.shape, dtype=str(mask.dtype)):
                write_json(self.metadata_path, {**original_metadata, "status": "incomplete"})
                np.save(self.done_path, mask, allow_pickle=False)
                with patch.object(cache_module, "resnet18") as encoder:
                    with self.assertRaisesRegex(ValueError, "Invalid completed mask"):
                        self.build()
                    encoder.assert_not_called()

    def test_resume_encodes_only_unfinished_rows_and_preserves_completed_rows(self):
        original_metadata = self.build()
        expected = np.load(self.feature_path, allow_pickle=False)
        incomplete = expected.copy()
        incomplete[1] = np.nan
        np.save(self.feature_path, incomplete, allow_pickle=False)
        np.save(self.done_path, np.array([True, False, True], dtype=bool), allow_pickle=False)
        write_json(self.metadata_path, {**original_metadata, "status": "incomplete"})
        resumed = self.build()
        actual = np.load(self.feature_path, allow_pickle=False)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(actual[[0, 2]], expected[[0, 2]])
        self.assertEqual(len(self.encoders), 2)
        self.assertEqual(sum(item["examples"] for item in self.encoders[-1].observations), 1)
        self.assertEqual(resumed["completed_images"], 3)
        self.assertEqual(resumed["features_sha256"], real_sha256(self.feature_path))
        rows = [json.loads(line) for line in (self.root / "logs/environment/runs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["examples_processed"], 1)
        self.assertEqual(rows[-1]["planned_examples"], 1)
        self.assertTrue(rows[-1]["cache_used"])

    def test_encoder_startup_failure_does_not_claim_planned_examples_processed(self):
        with patch.object(cache_module, "resnet18", side_effect=RuntimeError("encoder startup failed")):
            with self.assertRaisesRegex(RuntimeError, "encoder startup failed"):
                self.build()
        rows = [json.loads(line) for line in (self.root / "logs/environment/runs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["run_status"], "failed")
        self.assertEqual(rows[-1]["examples_processed"], 0)
        self.assertEqual(rows[-1]["planned_examples"], 3)
        self.assertEqual(read_json(self.metadata_path)["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
