"""Contract tests guarding split leakage, padding, and modality alignment."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from crisismmd.dataset import CrisisDataset, build_vocabulary, encode_text, tokenize
from crisismmd.models import BiLSTM, TextCNN, build_model


def rows():
    return [
        {"tweet_id": "0912345678912345678", "image_id": "img-a", "tweet_text": "Flood rescue", "label": "informative", "split": "train"},
        {"tweet_id": "0912345678912345679", "image_id": "img-b", "tweet_text": "Rescue now", "label": "not_informative", "split": "train"},
    ]


class VocabularyTests(unittest.TestCase):
    def test_rejects_validation_and_test_fitting(self):
        for split in ("val", "validation", "test"):
            records = rows()
            records[-1]["split"] = split
            with self.assertRaisesRegex(ValueError, "training rows only"):
                build_vocabulary(records)

    def test_vocabulary_is_deterministic_and_unseen_words_are_unknown(self):
        vocabulary = build_vocabulary(rows())
        reversed_vocabulary = build_vocabulary(reversed(rows()))
        self.assertEqual(vocabulary["token_to_id"], reversed_vocabulary["token_to_id"])
        self.assertNotIn("testonly", vocabulary["token_to_id"])
        self.assertEqual(encode_text("testonly", vocabulary, 4), ([1, 0, 0, 0], 1))
        self.assertEqual(encode_text("   ", vocabulary, 4), ([1, 0, 0, 0], 1))
        self.assertEqual(tokenize("@Alice HELP https://example.org/path"), ["<user>", "help", "<url>"])

    def test_truncation_does_not_exceed_sequence_width(self):
        vocabulary = build_vocabulary(rows())
        ids, length = encode_text("flood rescue now flood rescue", vocabulary, 3)
        self.assertEqual(len(ids), 3)
        self.assertEqual(length, 3)


class DatasetTests(unittest.TestCase):
    def test_feature_alignment_uses_ids_and_preserves_string_ids(self):
        records = rows()
        with tempfile.TemporaryDirectory() as directory:
            features_path = Path(directory) / "features.npy"
            np.save(features_path, np.stack([np.full(512, 20), np.full(512, 10)]).astype(np.float32))
            dataset = CrisisDataset(records, build_vocabulary(records), ["not_informative", "informative"], features_path, {"img-a": 1, "img-b": 0})
            self.assertTrue(torch.equal(dataset[0]["image_features"], torch.full((512,), 10.0)))
            self.assertEqual(dataset[0]["labels"].item(), 1)
            self.assertEqual(dataset.rows[0]["tweet_id"], "0912345678912345678")
            self.assertEqual(dataset[1]["index"].item(), 1)
            with self.assertRaisesRegex(ValueError, "no feature"):
                CrisisDataset(records, build_vocabulary(records), ["not_informative", "informative"], features_path, {"img-a": 1})
            dataset.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                dataset[0]

    def test_rejects_unknown_labels_and_numeric_identifiers(self):
        records = rows()
        vocabulary = build_vocabulary(records)
        records[0]["tweet_id"] = 123
        with self.assertRaisesRegex(ValueError, "remain strings"):
            CrisisDataset(records, vocabulary, ["not_informative", "informative"], require_images=False)
        records = rows()
        records[0]["label"] = "unrecognised"
        with self.assertRaisesRegex(ValueError, "Unknown task label"):
            CrisisDataset(records, vocabulary, ["not_informative", "informative"], require_images=False)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tokens = torch.tensor([[2, 3, 4, 0], [5, 0, 0, 0]])
        self.lengths = torch.tensor([3, 1])
        self.images = torch.randn(2, 512)

    def test_text_features_are_padding_invariant(self):
        for encoder_class in (TextCNN, BiLSTM):
            with self.subTest(encoder=encoder_class.__name__):
                encoder = encoder_class(12).eval()
                with torch.no_grad():
                    original = encoder(self.tokens, self.lengths)
                    longer = encoder(torch.nn.functional.pad(self.tokens, (0, 7)), self.lengths)
                    individual = encoder(self.tokens[1:2, :1], self.lengths[1:2])
                torch.testing.assert_close(original, longer, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(original[1:2], individual, rtol=1e-5, atol=1e-6)
                self.assertEqual(tuple(original.shape), (2, 128))

    def test_all_architectures_backpropagate(self):
        for architecture in ("text", "image", "fusion"):
            for text_encoder in ("cnn", "bilstm"):
                with self.subTest(architecture=architecture, text_encoder=text_encoder):
                    model = build_model(architecture, text_encoder, 12, 5)
                    logits = model(self.tokens, self.lengths, self.images)
                    self.assertEqual(tuple(logits.shape), (2, 5))
                    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 3])).backward()
                    self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
                    self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
                    if architecture != "image":
                        self.assertEqual(model.text_encoder.embedding.embedding_dim, 128)
                        self.assertTrue(torch.equal(model.text_encoder.embedding.weight.grad[0], torch.zeros(128)))

    def test_fusion_head_is_fixed_across_text_architectures(self):
        torch.manual_seed(2)
        cnn_model = build_model("fusion", "cnn", 12, 2)
        torch.manual_seed(2)
        lstm_model = build_model("fusion", "bilstm", 12, 2)
        for name, tensor in cnn_model.classifier.state_dict().items():
            torch.testing.assert_close(tensor, lstm_model.classifier.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(lstm_model.text_encoder.lstm.num_layers, 1)
        self.assertTrue(lstm_model.text_encoder.lstm.bidirectional)


if __name__ == "__main__":
    unittest.main()
