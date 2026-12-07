"""Submission checks for `preprocess.py`, `model.py` and the exported `model.pt` (build it first: see `train.py`).

The HuggingFace equivalence tests need `transformers`, which the project itself never installs:
`uv run --no-sync --with pytest --with transformers pytest tests/test_model.py`.
"""

import os

import pandas as pd
import pytest
import torch

import eval_project_b
import model as submission
import preprocess
from cis_5190_isthatafox import splits, train

TRAIN_CSV = "url_train.csv"
UNICODE_TEXTS = [
    "",
    "Caf\u00e9 Z\u00fcrich na\u00efve co\u00f6peration \u00c5NGSTR\u00d6M",
    "\u65e5\u672c\u8a9e news \u4e2d\u6587headline",
    "tab\tnew\nline\u00a0nbsp\u3000wide",
    "don't stop-believin'! (really)\u2026 \u201cquoted\u201d",
    "\x00\x07control\u200bzero\ufffdwidth",
    "x" * 101,
    "overflow " * 200,
]


@pytest.fixture(scope="module")
def slugs() -> list[str]:
    return preprocess.prepare_data(TRAIN_CSV)[0]


@pytest.fixture(scope="module")
def transformers():
    return pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer() -> submission.WordPieceTokenizer:
    return submission.WordPieceTokenizer(train.read_vocab("small"))


@pytest.fixture(scope="module")
def loaded() -> submission.Model:
    """The submission exactly as the evaluator builds it from `model.pt`."""
    return eval_project_b._load_checkpoint(eval_project_b._instantiate_model(submission), "model.pt")


def labels_of(margins: torch.Tensor) -> list[str]:
    return [submission.LABELS[z >= 0.0] for z in margins.tolist()]


def logit_gap(reference, arch: str, slugs: list[str], tokenizer: submission.WordPieceTokenizer) -> float:
    """Largest logit difference between a HuggingFace classifier and an `ElectraClassifier` given its weights."""
    net = submission.ElectraClassifier(**submission.ARCHS[arch]).eval()
    net.load_state_dict(train.from_hf(reference.state_dict()))
    gaps = []
    with torch.inference_mode():
        for at in range(0, len(slugs), 256):
            input_ids = submission.electra_inputs(tokenizer, slugs[at : at + 256])
            expected = reference(input_ids=input_ids, attention_mask=(input_ids != submission.PAD).long()).logits
            gaps.append((net(input_ids) - expected).abs().max().item())
    return max(gaps)


def test_prepare_data_matches_the_evaluator_row_for_row():
    labels, hidden_csv = eval_project_b._hide_answers(TRAIN_CSV)
    hidden = pd.read_csv(hidden_csv).url.tolist()

    assert len(hidden) == 4800
    assert preprocess.prepare_data(TRAIN_CSV) == (hidden, labels)
    assert preprocess.prepare_data(hidden_csv) == (hidden, [""] * 4800)
    os.remove(hidden_csv)


def test_featurize_normalizes_each_group_and_resolves_the_70_character_wall():
    def length_bucket(chars: int) -> int:
        return submission.featurize("/" + "a" * chars)[0][-1]

    ids, weights = submission.featurize("/trump-s-tariffs-rattle-markets")
    assert len(ids) == len(weights) and all(0 <= bucket < submission.NUM_BUCKETS for bucket in ids)
    assert sum(weight**2 for weight in weights) == pytest.approx(3)  # three groups of unit L2 norm
    assert len({length_bucket(chars) for chars in range(55, 81)}) == 26
    assert length_bucket(50) == length_bucket(54) != length_bucket(55)
    assert length_bucket(80) != length_bucket(81) == length_bucket(84)


def test_ngram_branch_clears_its_cv_bar():
    folds = splits.build_folds(TRAIN_CSV)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = torch.tensor(folds.label.map(submission.LABELS.index).to_numpy(), device=device)
    hits = 0
    for fold in range(5):
        held_out = folds.fold.to_numpy() == fold
        ngram = train.train_ngram(folds.masked_slug[~held_out].tolist(), targets[~held_out])
        predicted = ngram(*submission.ngram_inputs(folds.masked_slug[held_out].tolist(), device)).argmax(1)
        hits += (predicted == targets[held_out]).sum().item()
    assert hits / len(folds) >= 0.805


def test_wordpiece_matches_huggingface_on_every_slug(slugs, tokenizer, transformers):
    reference = transformers.AutoTokenizer.from_pretrained(train.hf_dir("small"))
    texts = slugs + [slug.lstrip("/").replace("-", " ") for slug in slugs] + UNICODE_TEXTS
    expected = reference(texts, truncation=True, max_length=submission.MAX_LENGTH)["input_ids"]
    assert [tokenizer.encode(text) for text in texts] == expected


def test_electra_small_logits_match_huggingface_on_every_slug(slugs, tokenizer, transformers):
    reference = transformers.AutoModelForSequenceClassification.from_pretrained(train.hf_dir("small"), num_labels=2)
    assert logit_gap(reference.eval(), "small", slugs, tokenizer) < 1e-4


def test_electra_base_logits_match_huggingface(slugs, tokenizer, transformers):
    dims = submission.ARCHS["base"]
    config = transformers.ElectraConfig(
        embedding_size=dims["embed_dim"],
        hidden_size=dims["hidden_dim"],
        num_hidden_layers=dims["layers"],
        num_attention_heads=dims["heads"],
        intermediate_size=dims["intermediate_dim"],
    )
    reference = transformers.ElectraForSequenceClassification(config).eval()  # random weights: nothing to download
    assert logit_gap(reference, "base", slugs[:256], tokenizer) < 1e-4


def test_predict_refuses_weights_that_were_never_loaded():
    with pytest.raises(AssertionError):
        submission.Model(weights_path="__no_weights__.pth").predict(["/some-headline"])


def test_nothing_is_named_model():
    fresh = submission.get_model()
    assert submission.NewsClassifier is submission.Model
    assert not hasattr(fresh, "model")
    assert not any(key.startswith(("model.", "module.")) for key in fresh.state_dict())


def test_checkpoint_is_plain_fp16_tensors_that_fill_every_key():
    checkpoint = torch.load("model.pt", map_location="cpu", weights_only=True)
    fresh = eval_project_b._instantiate_model(submission)

    assert {tensor.dtype for tensor in checkpoint.values()} == {torch.float16, torch.uint8}
    assert eval_project_b._load_state_into_target(fresh, checkpoint) == len(checkpoint) == len(fresh.state_dict())
    assert all(torch.equal(fresh.state_dict()[key].to(tensor.dtype), tensor) for key, tensor in checkpoint.items())
    assert fresh._loaded.item() == 1


def test_spent_time_budget_falls_back_to_the_ngram_branch(loaded, slugs, monkeypatch):
    sample = slugs[:256]
    z_electra, z_ngram = loaded.margins(sample)
    assert not z_electra.isnan().any()  # within budget every row gets its ELECTRA margin

    monkeypatch.setattr(loaded, "inference_s", submission.TIME_BUDGET_S + 1)
    monkeypatch.setattr(submission.ElectraClassifier, "forward", None)  # any ELECTRA call would now raise
    assert loaded.margins(sample)[0].isnan().all()
    assert loaded.predict(sample) == labels_of(z_ngram)


def test_ngram_only_mode_runs_without_electra(loaded, slugs):
    alone = train.assemble(loaded.ngram, [], train.read_vocab("small"))
    alone.fusion.copy_(torch.tensor([0.5, 0.3, -9.0]))  # joint fusion bias is ignored when ELECTRA is absent
    assert len(alone.electra) == 0
    assert alone.predict(slugs[:256]) == labels_of(loaded.margins(slugs[:256])[1])
