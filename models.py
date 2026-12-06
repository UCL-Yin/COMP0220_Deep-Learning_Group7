"""Small trainable CrisisMMD heads operating on token IDs and frozen ResNet18 features."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


PART_MODELS = {
    "A": ("majority", "text_cnn", "image", "concat_cnn", "concat_lstm"),
    "B": ("text_cnn", "image", "concat_ce", "concat_weighted"),
    "C": ("simple", "gate", "gate_dropout"),
}
HIDDEN = 96
EMBEDDING = 128


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, recurrent):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING, padding_idx=0)
        self.recurrent = recurrent
        if recurrent:
            self.lstm = nn.LSTM(EMBEDDING, HIDDEN // 2, num_layers=1,
                                batch_first=True, bidirectional=True)
        else:
            self.convolutions = nn.ModuleList(
                nn.Conv1d(EMBEDDING, HIDDEN // 3, k, padding=k // 2) for k in (3, 5, 7)
            )
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        if self.recurrent:
            packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            _, (state, _) = self.lstm(packed)
            representation = torch.cat((state[0], state[1]), dim=1)
        else:
            signal = embedded.transpose(1, 2)
            pad = tokens.eq(0).unsqueeze(1)
            representation = torch.cat([
                conv(signal).relu().masked_fill(pad, -1e4).amax(dim=2)
                for conv in self.convolutions
            ], dim=1)
        return self.norm(representation)


class Classifier(nn.Module):
    def __init__(self, part, name, vocab_size, classes):
        super().__init__()
        if name not in PART_MODELS[part] or name == "majority":
            raise ValueError(f"Unknown learned model {part}/{name}")
        self.part = part
        self.name = name
        self.text_enabled = name != "image"
        self.image_enabled = name != "text_cnn"
        self.gated = name in {"gate", "gate_dropout"}
        dims = HIDDEN
        if self.text_enabled and self.image_enabled and not self.gated:
            dims = 2 * HIDDEN
        if part == "C":
            dims += 2
        # Shared modules are constructed first, so A's two fusion models also start
        # with identical image-branch and head weights for a given seed.
        if self.image_enabled:
            self.visual = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, HIDDEN),
                                        nn.LayerNorm(HIDDEN), nn.GELU())
        self.head = nn.Sequential(nn.Linear(dims, 64), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(64, classes))
        if self.gated:
            self.gate = nn.Linear(HIDDEN * 2 + 2, HIDDEN)
        if self.text_enabled:
            self.text = TextEncoder(vocab_size, recurrent=(name == "concat_lstm"))

    def encode(self, tokens, lengths, features):
        text = self.text(tokens, lengths) if self.text_enabled else None
        image = self.visual(features) if self.image_enabled else None
        return text, image

    def classify(self, text, image, available):
        if not self.image_enabled:
            return self.head(text)
        if not self.text_enabled:
            return self.head(image)
        if self.part == "C":
            text = text * available[:, :1]
            image = image * available[:, 1:]
        if self.gated:
            gate = self.gate(torch.cat((text, image, available), dim=1)).sigmoid()
            gate = torch.where(available[:, :1].bool(), gate, 0.)
            gate = torch.where(available[:, 1:].bool(), gate, 1.)
            joined = gate * text + (1. - gate) * image
        else:
            joined = torch.cat((text, image), dim=1)
        if self.part == "C":
            joined = torch.cat((joined, available), dim=1)
        return self.head(joined)

    def forward(self, tokens, lengths, features, available):
        text, image = self.encode(tokens, lengths, features)
        return self.classify(text, image, available)
