"""Encoder choice (report Table 2): which pre-trained encoder to fuse with the hashed n-gram branch.

Every candidate is fine-tuned by `train.fine_tune`, the submission's recipe (one seed, 6 epochs, AdamW, linear
warmup and decay, the same slug-as-sentence text), on `url_train` + the aligned 30k sample over the golden 5 folds.
A candidate with two learning rates gets both tried on fold 0 and the better one run on the other folds.
`table` then fuses each candidate's out-of-fold margins with the main run's n-gram margins exactly as `train.score`
fuses the submission's, so every row shares one n-gram branch and one fusion procedure.

`transformers` is needed for the candidates without a pure-PyTorch port. From the repository root:
`USE_HUB_KERNELS=NO uv run --no-sync --with transformers python -m cis_5190_isthatafox.encoders fit [name ...]`,
then `... encoders cost`, then `uv run --locked python -m cis_5190_isthatafox.encoders table`.
Each fold is written to `runs/v2/encoders/` as soon as it finishes, so an interrupted `fit` resumes where it stopped.
"""

import argparse
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import (
    ARCHS,
    ELECTRA_BATCH,
    LABELS,
    MAX_LENGTH,
    PAD,
    HashedNgram,
    WordPieceTokenizer,
    nbc_margin,
    ngram_inputs,
)

from . import benchmark, splits, train
from .paths import DATA, RESULTS, RUNS, TRAIN_CSV

OUT = RUNS / "encoders"
EXTRA_CSV = DATA / "train_aligned_30k.csv"
MAIN_OOF = RUNS / "oof_+aligned_30k_smallx2.csv"  # the main run: n-gram margins and the 2-seed ELECTRA-small
EPOCHS = 6
CPU_THREADS = 2
TIMED_ROWS = 480
TEST_ROWS = 8000
BERT_FILES = ("config.json", "vocab.txt", "pytorch_model.bin")
ROBERTA_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
ROBERTA_FILES += ("model.safetensors",)
CANDIDATES = {  # name -> pure-PyTorch `arch` or Hub `(repo, files)`, batch size, learning rates tried on fold 0
    "electra_small": ("small", train.LARGE_BATCH_SIZE, (1.5e-4,)),  # what `train.py` uses past 10k rows
    "electra_base": ("base", train.BATCH_SIZE, (1e-4, 3e-5)),
    "bert_small": (("google/bert_uncased_L-12_H-256_A-4", BERT_FILES), train.LARGE_BATCH_SIZE, (1.5e-4,)),
    "roberta_large": (("FacebookAI/roberta-large", ROBERTA_FILES), train.BATCH_SIZE, (2e-5, 1e-5)),
}
TABLE = (  # row label, candidate, seeds; rows with 0 or 2 seeds are read from the main run
    ("none (n-gram only)", "electra_small", 0),
    ("ELECTRA-small", "electra_small", 1),
    ("ELECTRA-small, 2 seeds (ours)", "electra_small", 2),
    ("ELECTRA-base", "electra_base", 1),
    ("BERT L-12 H-256 A-4", "bert_small", 1),
    ("RoBERTa-large", "roberta_large", 1),
)
MAIN_RECIPE = "the main run: `train.py` defaults, the recipe of row 1 for each of 2 seeds"


class HubClassifier(nn.Module):
    """A Hugging Face sequence classifier called like `ElectraClassifier`: token ids in, two logits out."""

    def __init__(self, directory: str) -> None:
        import transformers  # not a project dependency: only the candidates without a port need it

        super().__init__()
        self.net = transformers.AutoModelForSequenceClassification.from_pretrained(directory, num_labels=2)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(directory)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids != self.tokenizer.pad_token_id
        return self.net(input_ids=input_ids, attention_mask=mask).logits


def load(name: str) -> tuple[nn.Module, Callable[[str], list[int]], int]:
    """`(pre-trained classifier with a fresh head, text -> token ids, pad id)` of one candidate."""
    source = CANDIDATES[name][0]
    if source in ARCHS:
        return train.pretrained(source), WordPieceTokenizer(train.read_vocab(source)).encode, PAD
    net = HubClassifier(str(train.hub_dir(*source)))
    return net, net.encode, net.tokenizer.pad_token_id


@torch.inference_mode()
def margins(net: nn.Module, all_ids: torch.Tensor, lengths: torch.Tensor, batch: int = 256) -> np.ndarray:
    """fp32 NBC margins of already tokenized rows, in order."""
    spans = [slice(at, at + batch) for at in range(0, len(all_ids), batch)]
    z = [nbc_margin(net(all_ids[span, : int(lengths[span].max())]).float()) for span in spans]
    return torch.cat(z).cpu().numpy()


def fit_fold(name: str, lr: float, fold: int, folds: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Held-out margins `z` of one fold and the fine-tuning seconds, cached in `runs/v2/encoders/`."""
    cache = OUT / f"{name}_lr{lr:g}_fold{fold}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, held_out = pd.concat([folds[folds.fold != fold], extra]), folds[folds.fold == fold]
    torch.manual_seed(train.SEED)
    net, encode, pad = load(name)
    all_ids, lengths = train.padded([encode(train.as_sentence(slug)) for slug in rows.masked_slug], pad, device)
    targets = torch.tensor(rows.label.map(LABELS.index).to_numpy(), device=device)
    start = time.perf_counter()
    net = train.fine_tune(net.to(device).train(), all_ids, lengths, targets, EPOCHS, CANDIDATES[name][1], lr)
    seconds = time.perf_counter() - start
    held_ids = train.padded([encode(train.as_sentence(slug)) for slug in held_out.masked_slug], pad, device)
    scored = pd.DataFrame({"z": margins(net, *held_ids), "fit_s": seconds}, index=held_out.index)
    OUT.mkdir(parents=True, exist_ok=True)
    scored.to_csv(cache)
    return scored


def accuracy(z: pd.Series, folds: pd.DataFrame) -> float:
    return float(((z >= 0) == (folds.label[z.index] == "NBC")).mean())


def fit(name: str) -> None:
    """Fold 0 at every learning rate of the candidate, then folds 1-4 at the one that scored best on fold 0."""
    folds = splits.build_folds(TRAIN_CSV)
    extra = train.load_extra(EXTRA_CSV, folds)

    def run(lr: float, fold: int) -> float:
        scored = fit_fold(name, lr, fold, folds, extra)
        held_out_accuracy = accuracy(scored.z, folds)
        print(f"{name} lr {lr:g} fold {fold}: {held_out_accuracy:.4f} in {scored.fit_s.iloc[0]:.0f} s", flush=True)
        return held_out_accuracy

    probe = {lr: run(lr, 0) for lr in CANDIDATES[name][2]}
    best = max(probe, key=probe.get)
    for fold in range(1, 5):
        run(best, fold)


def cost() -> None:
    """Parameters and CPU seconds of every candidate and of the n-gram branch -> `runs/v2/encoders/cost.csv`.

    Timed like the leaderboard runs the submission: `CPU_THREADS` threads, fp32, rows sorted by length in batches
    of `model.ELECTRA_BATCH`, on `TIMED_ROWS` random `url_train` slugs and scaled linearly to `TEST_ROWS` rows.
    Tokenization is left out for the encoders, so their figure is the forward pass alone.
    """
    torch.set_num_threads(CPU_THREADS)
    slugs = sorted(splits.build_folds(TRAIN_CSV).masked_slug.sample(TIMED_ROWS, random_state=train.SEED), key=len)
    chunks = [slugs[at : at + ELECTRA_BATCH] for at in range(0, TIMED_ROWS, ELECTRA_BATCH)]
    ngram, start = HashedNgram(), time.perf_counter()
    with torch.inference_mode():
        ngram(*ngram_inputs(slugs))
    rows = [("crc32_ngram", sum(p.numel() for p in ngram.parameters()), time.perf_counter() - start)]
    for name in CANDIDATES:
        net, encode, pad = load(name)
        batches = [train.padded([encode(train.as_sentence(slug)) for slug in chunk], pad, "cpu")[0] for chunk in chunks]
        net.eval()
        with torch.inference_mode():
            net(batches[0])  # warm-up
            start = time.perf_counter()
            for input_ids in batches:
                net(input_ids)
            rows.append((name, sum(p.numel() for p in net.parameters()), time.perf_counter() - start))
    costs = pd.DataFrame(rows, columns=["branch", "params", "cpu_s"])
    costs["cpu_s"] *= TEST_ROWS / TIMED_ROWS
    OUT.mkdir(parents=True, exist_ok=True)
    costs.to_csv(OUT / "cost.csv", index=False)
    print(costs.to_string(index=False))


def chosen(name: str, folds: pd.DataFrame) -> tuple[pd.Series, str]:
    """`(out-of-fold margins, recipe used)` of a fitted candidate, at the learning rate that won fold 0."""
    _, batch, lrs = CANDIDATES[name]
    probe = {lr: accuracy(pd.read_csv(OUT / f"{name}_lr{lr:g}_fold0.csv", index_col=0).z, folds) for lr in lrs}
    best = max(probe, key=probe.get)
    tried = ", ".join(f"{lr:g} -> {acc:.4f}" for lr, acc in probe.items())
    caches = sorted(OUT.glob(f"{name}_lr{best:g}_fold*.csv"))
    z = pd.concat(pd.read_csv(cache, index_col=0) for cache in caches).z
    return z, f"lr {best:g}, batch {batch}, {EPOCHS} epochs (fold-0 accuracy by lr tried: {tried})"


def table() -> None:
    """One row per encoder choice -> `results/v2/encoder_comparison.csv`; the paired tests are against row 1.

    The test is repeated on folds 1-4 alone, because fold 0 chose the learning rate of the candidates with two.
    """
    main, costs = pd.read_csv(MAIN_OOF), pd.read_csv(OUT / "cost.csv").set_index("branch")
    judged = []  # per table row: recipe, per-row correctness of the encoder alone and of its fusion with the n-gram
    for _, name, seeds in TABLE:
        z, recipe = chosen(name, main) if seeds == 1 else (main.z_electra, MAIN_RECIPE if seeds else "")
        right = train.correct(main.loc[z.index].assign(z_electra=z))
        judged.append((recipe, right.electra, right.hybrid if seeds else right.crc32_ngram))
    rows = []
    for row, ((label, name, seeds), (recipe, alone, fused)) in enumerate(zip(TABLE, judged)):
        fold = main.fold[fused.index]
        encoder_acc = alone.groupby(fold).mean() if seeds else pd.Series(np.nan, index=[0])
        fused_acc = fused.groupby(fold).mean()
        params = seeds * costs.params[name]
        row1, unprobed = judged[1][2][fused.index], fold != 0
        rows.append((
            row, label, seeds, params, recipe, fold.nunique(), len(fused), encoder_acc.mean(), encoder_acc.std(),
            fused_acc.mean(), fused_acc.std(), *benchmark.mcnemar(row1, fused),
            *benchmark.mcnemar(row1[unprobed], fused[unprobed]),
            costs.cpu_s.crc32_ngram + seeds * costs.cpu_s[name], 2 * (params + costs.params.crc32_ngram) / 2**20,
        ))
    columns = [
        "row", "encoder", "seeds", "encoder_params", "recipe", "folds", "rows", "encoder_acc_mean", "encoder_acc_std",
        "fused_acc_mean", "fused_acc_std", "gained_vs_row1", "lost_vs_row1", "mcnemar_p_vs_row1",
        "gained_vs_row1_folds_1to4", "lost_vs_row1_folds_1to4", "mcnemar_p_vs_row1_folds_1to4",
        f"cpu_s_{TEST_ROWS}_rows_{CPU_THREADS}_threads", "fp16_mib",
    ]
    out = pd.DataFrame(rows, columns=columns)
    out.to_csv(RESULTS / "encoder_comparison.csv", index=False)
    print(out.drop(columns="recipe").round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cis_5190_isthatafox.encoders", description=__doc__)
    parser.add_argument("step", choices=("fit", "cost", "table"))
    parser.add_argument("names", nargs="*", default=list(CANDIDATES), help="candidates to fit (default: all)")
    args = parser.parse_args()
    if args.step == "fit":
        for name in args.names:
            fit(name)
    else:
        {"cost": cost, "table": table}[args.step]()


if __name__ == "__main__":
    main()
