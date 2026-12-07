"""Leaderboard model: a hashed n-gram linear branch and a pure-PyTorch ELECTRA ensemble, fused on calibrated margins.

Standard library and `torch` only: the WordPiece vocabulary and every weight travel inside `model.pt`.
A margin is `logit(NBC) - logit(FoxNews)`; predicted class is the sign of `w1 * z_electra + w2 * z_ngram + b`
(falling back cleanly to `z_ngram` if the CPU time budget is exhausted or `num_seeds == 0`).
"""

import os
import time
import unicodedata
import zlib
from collections.abc import Iterable
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import nn

LABELS = ("FoxNews", "NBC")
DEFAULT_ARCH = "small"
DEFAULT_NUM_SEEDS = 2
ARCHS = {
    "small": dict(embed_dim=128, hidden_dim=256, layers=12, heads=4, intermediate_dim=1024),
    "base": dict(embed_dim=768, hidden_dim=768, layers=12, heads=12, intermediate_dim=3072),
}
VOCAB_SHAPE = (30522, 32)  # WordPiece tokens as rows of null-padded UTF-8 bytes
PAD, UNK, CLS, SEP = 0, 100, 101, 102
MAX_LENGTH = 128
NUM_BUCKETS = 1 << 20
ELECTRA_BATCH = 16
TIME_BUDGET_S = 240.0  # of the leaderboard's 7 CPU minutes; past it only the n-gram branch runs

_CJK_RANGES = (
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F),
)


def featurize(slug: str) -> tuple[list[int], list[float]]:
    """CRC32 bucket ids and weights of one masked slug; each feature group is deduplicated and L2-normalized.

    Groups: word 1-3 grams of `<s> ... </s>`, character 3-5 grams of `^...$`, and two length tokens.
    """
    core = slug.lstrip("/")
    words = [w for w in core.split("-") if w]
    padded, text, chars = ["<s>", *words, "</s>"], f"^{core}$", len(core)
    groups = (
        dict.fromkeys("w:" + " ".join(padded[i : i + n]) for n in (1, 2, 3) for i in range(len(padded) - n + 1)),
        dict.fromkeys("c:" + text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1)),
        # one bucket per length in 55..80: NBC's CMS cuts slugs off at exactly 70 characters
        (f"L:WLEN={min(len(words), 30)}", f"L:CLEN={chars}" if 55 <= chars <= 80 else f"L:CLEN~{chars // 5 * 5}"),
    )
    ids, weights = [], []
    for group in groups:
        ids.extend(zlib.crc32(feature.encode("utf-8")) & (NUM_BUCKETS - 1) for feature in group)
        weights.extend(len(group) ** -0.5 for _ in group)
    return ids, weights


def ngram_inputs(slugs: list[str], device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(ids, offsets, per_sample_weights)` of a batch of masked slugs for `HashedNgram`."""
    features = [featurize(slug) for slug in slugs]
    lengths = torch.tensor([len(ids) for ids, _ in features], device=device)
    ids = torch.tensor([i for ids, _ in features for i in ids], device=device)
    weights = torch.tensor([w for _, weights in features for w in weights], device=device)
    return ids, lengths.cumsum(0) - lengths, weights


class HashedNgram(nn.Module):
    """Linear classifier over the `featurize` buckets."""

    def __init__(self) -> None:
        super().__init__()
        self.bag = nn.EmbeddingBag(NUM_BUCKETS, 2, mode="sum")
        self.bias = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.bag.weight)  # buckets never seen in training stay silent

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.bag(ids, offsets, per_sample_weights=weights) + self.bias


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    ascii_symbol = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
    return ascii_symbol or unicodedata.category(char).startswith("P")


def basic_tokens(text: str) -> list[str]:
    """BERT `BasicTokenizer`: clean up, isolate CJK, lowercase, strip accents, split off punctuation."""
    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if char in "\t\n\r" or category == "Zs":
            cleaned.append(" ")
        elif char != "\ufffd" and not category.startswith("C"):
            cleaned.append(f" {char} " if any(low <= ord(char) <= high for low, high in _CJK_RANGES) else char)
    tokens = []
    for word in "".join(cleaned).split():
        letters = (c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn")
        tokens += "".join(f" {c} " if _is_punctuation(c) else c for c in letters).split()
    return tokens


class WordPieceTokenizer:
    """Pure-Python port of HuggingFace `ElectraTokenizer(do_lower_case=True)` for single sequences."""

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = {token: index for index, token in enumerate(vocab)}

    def encode(self, text: str) -> list[int]:
        ids = [i for word in basic_tokens(text) for i in self._pieces(word)]
        return [CLS, *ids[: MAX_LENGTH - 2], SEP]

    def _pieces(self, word: str) -> list[int]:
        """Greedy longest match first; a word with any unmatched remainder is one `[UNK]`."""
        if len(word) > 100:
            return [UNK]
        ids, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    break
            else:
                return [UNK]
            ids.append(self.vocab[piece])
            start = end
        return ids


def electra_inputs(tokenizer: WordPieceTokenizer, slugs: list[str], device=None) -> torch.Tensor:
    """Token ids of masked slugs read as sentences (hyphens become spaces), padded to the longest in the batch."""
    rows = [torch.tensor(tokenizer.encode(slug.lstrip("/").replace("-", " "))) for slug in slugs]
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=PAD).to(device)


class EncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, intermediate_dim: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dense = nn.Linear(hidden_dim, hidden_dim)
        self.attention_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        self.intermediate = nn.Linear(hidden_dim, intermediate_dim)
        self.output_dense = nn.Linear(intermediate_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim, eps=1e-12)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_head = (*x.shape[:2], self.heads, -1)
        q, k, v = (f(x).view(per_head).transpose(1, 2) for f in (self.query, self.key, self.value))
        drop_p = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p).transpose(1, 2).flatten(2)
        x = self.attention_norm(x + F.dropout(self.attention_dense(attended), self.dropout, self.training))
        hidden = self.output_dense(F.gelu(self.intermediate(x), approximate="none"))
        return self.output_norm(x + F.dropout(hidden, self.dropout, self.training))


class ElectraClassifier(nn.Module):
    """ELECTRA discriminator encoder and its two-class sequence head, numerically equal to HuggingFace's."""

    def __init__(
        self, embed_dim: int, hidden_dim: int, layers: int, heads: int, intermediate_dim: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.word_embeddings = nn.Embedding(VOCAB_SHAPE[0], embed_dim)
        self.position_embeddings = nn.Embedding(512, embed_dim)
        self.token_type_embeddings = nn.Embedding(2, embed_dim)
        self.embeddings_norm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.embeddings_project = nn.Linear(embed_dim, hidden_dim) if embed_dim != hidden_dim else nn.Identity()
        self.layers = nn.ModuleList(EncoderLayer(hidden_dim, heads, intermediate_dim, dropout) for _ in range(layers))
        self.classifier_dense = nn.Linear(hidden_dim, hidden_dim)
        self.classifier_out = nn.Linear(hidden_dim, 2)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.word_embeddings(input_ids) + self.token_type_embeddings.weight[0]
        x = self.embeddings_norm(x + self.position_embeddings(positions))
        x = self.embeddings_project(F.dropout(x, self.dropout, self.training))
        mask = (input_ids != PAD)[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        cls = self.classifier_dense(F.dropout(x[:, 0], self.dropout, self.training))
        return self.classifier_out(F.dropout(F.gelu(cls, approximate="none"), self.dropout, self.training))


def nbc_margin(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, 1] - logits[:, 0]


class Model(nn.Module):
    """Inference-only fusion of both branches: `predict(masked slugs)` returns `"FoxNews"` / `"NBC"`.

    `Model()` has exactly the shapes of the exported `model.pt`, because the evaluator silently skips
    every checkpoint tensor whose shape differs.
    """

    def __init__(
        self, weights_path: str | None = None, arch: str = DEFAULT_ARCH, num_seeds: int = DEFAULT_NUM_SEEDS
    ) -> None:
        super().__init__()
        self.ngram = HashedNgram()
        self.electra = nn.ModuleList(ElectraClassifier(**ARCHS[arch]) for _ in range(num_seeds))
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_SHAPE, dtype=torch.uint8))
        self.register_buffer("fusion", torch.tensor([0.0, 1.0, 0.0]))  # w1, w2, b
        self.register_buffer("_loaded", torch.zeros(1, dtype=torch.uint8))  # 1 only in an exported checkpoint
        self.inference_s = 0.0
        if weights_path and os.path.isfile(weights_path):
            self.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=False)
        self.eval()

    @cached_property
    def tokenizer(self) -> WordPieceTokenizer:
        return WordPieceTokenizer([bytes(row).rstrip(b"\0").decode("utf-8") for row in self.vocab_bytes.tolist()])

    @torch.inference_mode()
    def margins(self, slugs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """`(z_electra, z_ngram)` per slug; `z_electra` is `nan` for rows skipped once the time budget expires."""
        start = time.perf_counter()
        device = self.fusion.device
        z_ngram = nbc_margin(self.ngram(*ngram_inputs(slugs, device)))
        z_electra = torch.full_like(z_ngram, float("nan"))
        by_length = sorted(range(len(slugs)), key=lambda row: len(slugs[row]))
        for at in range(0, len(slugs), ELECTRA_BATCH):
            if len(self.electra) == 0 or self.inference_s + time.perf_counter() - start > TIME_BUDGET_S:
                break
            rows = by_length[at : at + ELECTRA_BATCH]
            input_ids = electra_inputs(self.tokenizer, [slugs[row] for row in rows], device)
            z_electra[rows] = torch.stack([nbc_margin(net(input_ids)) for net in self.electra]).mean(0)
        self.inference_s += time.perf_counter() - start
        return z_electra, z_ngram

    def predict(self, batch: Iterable[str]) -> list[str]:
        assert self._loaded.item() == 1, "model.pt never reached these weights: predictions would be random"
        z_electra, z_ngram = self.margins(list(batch))
        w1, w2, b = self.fusion.tolist()
        fused = torch.where(z_electra.isnan(), z_ngram, w1 * z_electra + w2 * z_ngram + b)
        return [LABELS[z >= 0.0] for z in fused.tolist()]


NewsClassifier = Model


def get_model() -> Model:
    return Model()
