"""test_models.py - model shapes, the fixed fusion classifier, padding and gradients (adapted from Ian's tests/test_models.py, ModelTests)."""
import unittest

import torch

from helpers import nb

VOCAB_SIZE = 50


def make_model(text_encoder_type, use_image, seed=0):
    torch.manual_seed(seed)
    return nb["CrisisClassifier"](text_encoder_type, VOCAB_SIZE, num_filters=20, use_image=use_image,
                                  num_classes=2, hidden_size=32, dropout=0.2)


class ModelTests(unittest.TestCase):
    def test_both_text_encoders_output_128_features(self):
        tokens = torch.randint(1, VOCAB_SIZE, (4, nb["MAX_TOKENS"]))
        self.assertEqual(nb["TextCNN"](VOCAB_SIZE, 20)(tokens).shape, (4, 128))
        self.assertEqual(nb["BiLSTMEncoder"](VOCAB_SIZE)(tokens).shape, (4, 128))

    def test_fusion_classifier_is_identical_for_both_text_encoders(self):
        # The brief: swap the text encoder while keeping the image branch and classifier fixed
        cnn_fusion = make_model("cnn", use_image=True)
        lstm_fusion = make_model("lstm", use_image=True)
        self.assertEqual(cnn_fusion.classifier[1].in_features, 128 + 512)
        for (name, a), (_, b) in zip(cnn_fusion.classifier.state_dict().items(),
                                     lstm_fusion.classifier.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)

    def test_bilstm_ignores_padding(self):
        encoder = nb["BiLSTMEncoder"](VOCAB_SIZE).eval()
        short = torch.tensor([[5, 6, 7] + [0] * 7])
        long = torch.tensor([[5, 6, 7] + [0] * 61])
        self.assertTrue(torch.allclose(encoder(short), encoder(long), atol=1e-6))

    def test_every_model_type_trains_every_parameter(self):
        tokens = torch.randint(1, VOCAB_SIZE, (8, nb["MAX_TOKENS"]))
        images = torch.randn(8, 512)
        labels = torch.tensor([0, 1] * 4)
        for name, (text_encoder_type, use_image) in nb["MODEL_SPECS"].items():
            model = make_model(text_encoder_type, use_image)
            torch.nn.functional.cross_entropy(model(tokens, images), labels).backward()
            for parameter_name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, f"{name}: {parameter_name}")

    def test_same_seed_gives_the_same_model(self):
        a, b = make_model("cnn", True, seed=1), make_model("cnn", True, seed=1)
        for x, y in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    unittest.main()
