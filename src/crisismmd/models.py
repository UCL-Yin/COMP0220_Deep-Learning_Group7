"""Small text encoders and fixed-width classifiers for cached ResNet18 features.

TextCNN and BiLSTM both return 128-dimensional representations by default.
The fusion classifier is therefore identical when the text encoder changes.
No image backbone is trained here: image inputs are frozen 512-dimensional
ResNet18 features produced by the separate feature-cache command.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


def _check_text_inputs(input_ids: Tensor, lengths: Tensor) -> None:
    if input_ids.ndim != 2 or lengths.ndim != 1:
        raise ValueError("Expected input_ids [batch, tokens] and lengths [batch].")
    if input_ids.shape[0] != lengths.shape[0]:
        raise ValueError("Text batch and length batch must match.")
    if torch.any(lengths < 1) or torch.any(lengths > input_ids.shape[1]):
        raise ValueError("Lengths must be between 1 and the padded sequence width.")


class TextCNN(nn.Module):
    """Embedding -> width-3/4/5 convolutions -> masked max pool -> projection.

    Full convolution retains boundary windows, including for one-token tweets.
    Masking removes windows lying entirely in right padding, making features
    independent of the padded width or the other sequences in a batch.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        output_dim: int = 128,
        channels: int = 64,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.kernel_sizes = (3, 4, 5)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, k, padding=k - 1)
            for k in self.kernel_sizes
        )
        self.projection = nn.Linear(channels * len(self.kernel_sizes), output_dim)

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        _check_text_inputs(input_ids, lengths)
        lengths = lengths.to(input_ids.device)
        token_mask = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :] < lengths[:, None]
        embedded = self.embedding(input_ids) * token_mask[..., None]
        embedded = embedded.transpose(1, 2)
        pooled = []
        for k, convolution in zip(self.kernel_sizes, self.convolutions):
            activations = torch.relu(convolution(embedded))
            valid_windows = torch.arange(activations.shape[-1], device=input_ids.device)[None, :] < (lengths + k - 1)[:, None]
            activations = activations.masked_fill(~valid_windows[:, None, :], -torch.inf)
            pooled.append(activations.amax(dim=-1))
        return torch.relu(self.projection(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    """One-layer bidirectional LSTM using packed, nonempty sequences."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        if output_dim % 2:
            raise ValueError("BiLSTM output_dim must be even.")
        self.output_dim = output_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, output_dim // 2, num_layers=1,
            batch_first=True, bidirectional=True,
        )

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        _check_text_inputs(input_ids, lengths)
        packed = pack_padded_sequence(
            self.embedding(input_ids), lengths.detach().cpu(),
            batch_first=True, enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return torch.cat((hidden[-2], hidden[-1]), dim=1)


class CrisisClassifier(nn.Module):
    """Text-only, image-only, or feature-concatenation classifier.

    Construct the classifier before the text encoder so resetting the same
    random seed also gives CNN/BiLSTM fusion variants identical initial head
    weights, in addition to an identical head architecture.
    """

    def __init__(
        self,
        architecture: str,
        text_encoder: str,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        text_feature_dim: int = 128,
        image_feature_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if architecture not in {"text", "image", "fusion"}:
            raise ValueError("architecture must be text, image, or fusion.")
        if text_encoder not in {"cnn", "bilstm"}:
            raise ValueError("text_encoder must be cnn or bilstm.")
        if vocab_size < 2 or num_classes < 2:
            raise ValueError("At least PAD/UNK tokens and two classes are required.")
        self.architecture = architecture
        self.text_encoder_name = text_encoder
        self.image_feature_dim = image_feature_dim
        width = {
            "text": text_feature_dim,
            "image": image_feature_dim,
            "fusion": text_feature_dim + image_feature_dim,
        }[architecture]
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width, 128),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, num_classes),
        )
        self.text_encoder = None
        if architecture != "image":
            encoder_class = TextCNN if text_encoder == "cnn" else BiLSTM
            self.text_encoder = encoder_class(vocab_size, embedding_dim, text_feature_dim)

    def forward(
        self,
        input_ids: Tensor | None = None,
        lengths: Tensor | None = None,
        image_features: Tensor | None = None,
    ) -> Tensor:
        representations = []
        if self.architecture != "image":
            if input_ids is None or lengths is None:
                raise ValueError("Text and fusion models require input_ids and lengths.")
            representations.append(self.text_encoder(input_ids, lengths))
        if self.architecture != "text":
            if image_features is None or image_features.ndim != 2:
                raise ValueError("Image and fusion models require image_features [batch, 512].")
            if image_features.shape[1] != self.image_feature_dim:
                raise ValueError("Image feature width does not match the configured encoder.")
            representations.append(image_features)
        features = representations[0] if len(representations) == 1 else torch.cat(representations, dim=1)
        return self.classifier(features)

    def forward_batch(self, batch: Mapping[str, Tensor]) -> Tensor:
        return self(batch.get("input_ids"), batch.get("lengths"), batch.get("image_features"))


def build_model(
    architecture: str,
    text_encoder: str,
    vocab_size: int,
    num_classes: int,
    embedding_dim: int = 128,
    text_feature_dim: int = 128,
    image_feature_dim: int = 512,
    dropout: float = 0.2,
) -> CrisisClassifier:
    return CrisisClassifier(
        architecture, text_encoder, vocab_size, num_classes,
        embedding_dim, text_feature_dim, image_feature_dim, dropout,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
