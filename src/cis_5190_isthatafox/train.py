"""Hybrid model training: 5-fold CV of both branches, OOF-calibrated fusion, full-data multi-seed training, and fp16 export.

Run from the repository root, where the submission's `model.py` lives: `python -m cis_5190_isthatafox.train
[--extra-csv data/v2/train_aligned_30k.csv] [--metrics-out results/v2/metrics.csv]`.
Held-out rows are always scored on CPU through `Model.margins`, the code path the leaderboard runs.
The out-of-fold margins and the exported checkpoint land in the git-ignored `runs/v2/`, named after the data
variant, the encoder and the seed count; the submission's root `model.pt` is only ever replaced by hand.
"""

import argparse
import math
import time
import urllib.request
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn

from model import (
    ARCHS,
    DEFAULT_ARCH,
    DEFAULT_NUM_SEEDS,
    LABELS,
    PAD,
    VOCAB_SHAPE,
    ElectraClassifier,
    HashedNgram,
    Model,
    WordPieceTokenizer,
    ngram_inputs,
)

from . import benchmark, splits
from .paths import HF_CACHE, RUNS, TRAIN_CSV

SEED = 42
NGRAM_L2 = 0.01
BATCH_SIZE = 32
LARGE_BATCH_SIZE = 128
WARMUP = 0.1
HF_RENAMES = (  # HuggingFace ELECTRA parameter names -> `model.ElectraClassifier` names, applied in order
    ("electra.embeddings.LayerNorm", "embeddings_norm"),
    ("electra.embeddings.", ""),
    ("electra.embeddings_project", "embeddings_project"),
    ("electra.encoder.layer.", "layers."),
    (".attention.self.", "."),
    (".attention.output.dense", ".attention_dense"),
    (".attention.output.LayerNorm", ".attention_norm"),
    (".intermediate.dense", ".intermediate"),
    (".output.dense", ".output_dense"),
    (".output.LayerNorm", ".output_norm"),
    ("classifier.dense", "classifier_dense"),
    ("classifier.out_proj", "classifier_out"),
)


def hub_dir(repo: str, files: tuple[str, ...]) -> Path:
    """`runs/hf_cache/<repo>` holding `files`, each downloaded from HuggingFace on first use."""
    directory = HF_CACHE / repo
    directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        if not (directory / name).exists():
            urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{name}", directory / name)
    return directory


def hf_dir(arch: str) -> Path:
    """The pre-trained ELECTRA discriminator of size `arch`."""
    return hub_dir(f"google/electra-{arch}-discriminator", ("config.json", "vocab.txt", "pytorch_model.bin"))


def read_vocab(arch: str) -> list[str]:
    return (hf_dir(arch) / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")


def from_hf(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A HuggingFace ELECTRA `state_dict` under `ElectraClassifier` names, without its pre-training head."""
    renamed = {}
    for key, tensor in state.items():
        if key.startswith("discriminator_predictions"):
            continue
        for old, new in HF_RENAMES:
            key = key.replace(old, new)
        renamed[key] = tensor
    return renamed


def pretrained(arch: str) -> ElectraClassifier:
    """The pre-trained discriminator encoder under a freshly initialized classification head."""
    dims = ARCHS[arch]
    net = ElectraClassifier(**dims)
    raw = from_hf(torch.load(hf_dir(arch) / "pytorch_model.bin", map_location="cpu", weights_only=True))
    if dims["embed_dim"] == dims["hidden_dim"]:
        raw = {k: v for k, v in raw.items() if not k.startswith("embeddings_project.")}
    keys = net.load_state_dict(raw, strict=False)
    assert not keys.unexpected_keys and all(key.startswith("classifier") for key in keys.missing_keys), keys
    return net


def train_ngram(slugs: list[str], targets: torch.Tensor) -> HashedNgram:
    """L2-regularized logistic regression on the hashed features, solved by full-batch L-BFGS."""
    ngram = HashedNgram().to(targets.device)
    inputs = ngram_inputs(slugs, targets.device)
    optimizer = torch.optim.LBFGS(ngram.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        penalty = NGRAM_L2 * ngram.bag.weight.square().sum()
        loss = F.cross_entropy(ngram(*inputs), targets, reduction="sum") + penalty
        loss.backward()
        return loss

    optimizer.step(closure)
    return ngram


def as_sentence(slug: str) -> str:
    """A masked slug as the text an encoder reads, exactly as `model.electra_inputs` writes it."""
    return slug.lstrip("/").replace("-", " ")


def fine_tune(
    net: nn.Module, all_ids: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor, epochs: int, bsz: int,
    lr: float,
) -> nn.Module:
    """Fine-tune every weight of `net` (token ids -> two logits) with AdamW under a linear warmup and decay."""
    steps = epochs * math.ceil(len(all_ids) / bsz)
    warmup = WARMUP * steps
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    ramp = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (steps - step) / (steps - warmup))
    )
    use_amp = targets.is_cuda
    for _ in range(epochs):
        for rows in torch.randperm(len(all_ids), device=targets.device).split(bsz):
            input_ids = all_ids[rows, : int(lengths[rows].max())]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(net(input_ids), targets[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            ramp.step()
            optimizer.zero_grad(set_to_none=True)
    return net.eval()


def train_electra(
    all_ids: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor, seed: int, args: argparse.Namespace
) -> ElectraClassifier:
    """One fine-tuned ELECTRA; past 10k rows ELECTRA-small takes 4x larger batches at 1.5x the learning rate."""
    torch.manual_seed(seed)
    net = pretrained(args.arch).to(targets.device).train()
    large = len(all_ids) > 10_000 and args.arch == "small"
    bsz, lr = (LARGE_BATCH_SIZE, args.lr * 1.5) if large else (BATCH_SIZE, args.lr)
    return fine_tune(net, all_ids, lengths, targets, args.epochs, bsz, lr)


def padded(encoded: list[list[int]], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`(ids, lengths)` of tokenized slugs on `device`, padded to the longest."""
    rows = [torch.tensor(ids) for ids in encoded]
    all_ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad_id).to(device)
    return all_ids, torch.tensor([len(ids) for ids in encoded], device=device)


def train_branches(
    rows: pd.DataFrame, vocab: list[str], args: argparse.Namespace
) -> tuple[HashedNgram, list[ElectraClassifier]]:
    slugs, tokenizer = rows.masked_slug.tolist(), WordPieceTokenizer(vocab)
    all_ids, lengths = padded([tokenizer.encode(as_sentence(slug)) for slug in slugs], PAD, args.device)
    targets = torch.tensor(rows.label.map(LABELS.index).to_numpy(), device=args.device)
    seeds = range(SEED, SEED + args.num_seeds)
    return train_ngram(slugs, targets), [train_electra(all_ids, lengths, targets, seed, args) for seed in seeds]


def assemble(ngram: HashedNgram, nets: list[ElectraClassifier], vocab: list[str]) -> Model:
    """The CPU submission `Model` around trained branches, vocabulary packed as null-padded UTF-8 rows."""
    packed = Model(num_seeds=0)
    packed.ngram, packed.electra = ngram, nn.ModuleList(nets)
    padded = [list(token.encode("utf-8").ljust(VOCAB_SHAPE[1], b"\0")) for token in vocab]
    packed.vocab_bytes.copy_(torch.tensor(padded))
    packed._loaded.fill_(1)
    return packed.cpu()


def load_extra(extra_csv: str, folds: pd.DataFrame) -> pd.DataFrame:
    """Crawled rows that may join training: unique by URL and by masked slug, and unseen in `url_train`."""
    extra = splits.describe(pd.read_csv(extra_csv).url).drop_duplicates("url").drop_duplicates("masked_slug")
    return extra[~extra.masked_slug.isin(folds.masked_slug)]


def cross_validate(
    folds: pd.DataFrame, extra: pd.DataFrame, vocab: list[str], args: argparse.Namespace
) -> pd.DataFrame:
    """`folds` plus each row's out-of-fold margins and CPU milliseconds per branch; `extra` only ever trains."""
    oof = folds.assign(z_electra=0.0, z_ngram=0.0, ms_electra=0.0, ms_ngram=0.0, n_train=0)
    for fold in range(5):
        train, held_out = pd.concat([folds[folds.fold != fold], extra]), folds.fold == fold
        ngram, nets = train_branches(train, vocab, args)
        alone, both = assemble(ngram, [], vocab), assemble(ngram, nets, vocab)
        slugs = folds.masked_slug[held_out].tolist()
        oof.loc[held_out, "z_ngram"] = alone.margins(slugs)[1].numpy()
        oof.loc[held_out, "z_electra"] = both.margins(slugs)[0].numpy()
        oof.loc[held_out, "ms_ngram"] = 1000 * alone.inference_s / len(slugs)
        oof.loc[held_out, "ms_electra"] = 1000 * (both.inference_s - alone.inference_s) / len(slugs)
        oof.loc[held_out, "n_train"] = len(train)
    return oof


def fit_fusion(oof: pd.DataFrame) -> list[float]:
    """`(w1, w2, b)` of `p(NBC) = sigmoid(w1 * z_electra + w2 * z_ngram + b)`."""
    calibrator = LogisticRegression().fit(oof[["z_electra", "z_ngram"]], oof.label == "NBC")
    return [*calibrator.coef_[0], calibrator.intercept_[0]]


def fuse(oof: pd.DataFrame) -> pd.Series:
    """Fused margin of every golden row, with the fusion weights fitted on the other folds only."""
    fused = pd.Series(0.0, index=oof.index)
    for fold in oof.fold.unique():
        w1, w2, b = fit_fusion(oof[oof.fold != fold])
        held_out = oof.fold == fold
        fused[held_out] = w1 * oof.z_electra[held_out] + w2 * oof.z_ngram[held_out] + b
    return fused


def correct(oof: pd.DataFrame) -> pd.DataFrame:
    """Per golden row: is the out-of-fold prediction of each branch and of their fusion right?"""
    margins = {"crc32_ngram": oof.z_ngram, "electra": oof.z_electra, "hybrid": fuse(oof)}
    return pd.DataFrame({name: (margin >= 0) == (oof.label == "NBC") for name, margin in margins.items()})


def score(oof: pd.DataFrame, arch: str, variant: str) -> pd.DataFrame:
    """One `results/metrics.csv` row per (model, fold); the hybrid's fusion weights come from the other four folds."""
    right = correct(oof).rename(columns={"electra": f"electra_{arch}"})
    cpu_ms = {"crc32_ngram": oof.ms_ngram, f"electra_{arch}": oof.ms_electra, "hybrid": oof.ms_ngram + oof.ms_electra}
    rows = []
    for fold, held_out in oof.groupby("fold"):
        for name in right:
            accuracy, ms = right.loc[held_out.index, name].mean(), cpu_ms[name][held_out.index].iloc[0]
            rows.append((name, variant, held_out.n_train.iloc[0], fold, accuracy, ms))
    return pd.DataFrame(rows, columns=benchmark.METRIC_COLUMNS)


def export(packed: Model, path: str, dummy_mb: int = 0) -> None:
    """Plain-tensor `state_dict` with floats as fp16, loadable under `torch.load(weights_only=True)`."""
    tensors = {key: value.half() if value.is_floating_point() else value for key, value in packed.state_dict().items()}
    if dummy_mb:
        tensors["_probe"] = torch.zeros(dummy_mb * 2**19, dtype=torch.float16)
    torch.save(tensors, path)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cis_5190_isthatafox.train", description=__doc__)
    parser.add_argument("--train-csv", default=TRAIN_CSV, help="primary labeled URL CSV (default: url_train.csv)")
    parser.add_argument("--extra-csv", help="crawled rows with a `url` column, added to every training fold")
    parser.add_argument("--arch", choices=ARCHS, default=DEFAULT_ARCH)
    parser.add_argument("--num-seeds", type=int, default=DEFAULT_NUM_SEEDS, help="ELECTRA models to average")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dummy-mb", type=int, default=0, help="optional fp16 padding MiB for upload size testing")
    parser.add_argument("--metrics-out", help="upsert CV rows into this CSV, e.g. results/v2/metrics.csv")
    parser.add_argument("--out", help="checkpoint path (default: runs/v2/model_<variant>_<arch>x<seeds>.pt)")
    args = parser.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()

    folds, vocab = splits.build_folds(args.train_csv), read_vocab(args.arch)
    extra = load_extra(args.extra_csv, folds) if args.extra_csv else folds.iloc[:0]
    variant = "+" + Path(args.extra_csv).stem.removeprefix("train_") if args.extra_csv else "url_train_4.8k"
    run = f"{variant}_{args.arch}x{args.num_seeds}"
    out = args.out or str(RUNS / f"model_{run}.pt")

    oof = cross_validate(folds, extra, vocab, args)
    RUNS.mkdir(parents=True, exist_ok=True)
    oof.to_csv(RUNS / f"oof_{run}.csv", index=False)
    metrics = score(oof, args.arch, variant)
    print(metrics.groupby("model", sort=False)[["acc", "infer_ms"]].agg(["mean", "std"]).round(4))
    if args.metrics_out:
        benchmark.upsert(metrics, Path(args.metrics_out))
    print(f"cross-validation: {time.perf_counter() - start:.0f} s", flush=True)

    fusion = fit_fusion(oof) if args.num_seeds else [0.0, 1.0, 0.0]
    print("fusion (w1, w2, b):", [round(float(value), 4) for value in fusion])
    packed = assemble(*train_branches(pd.concat([folds, extra]), vocab, args), vocab)
    packed.fusion.copy_(torch.tensor(fusion))
    export(packed, out, args.dummy_mb)

    reloaded = Model(out, args.arch, args.num_seeds)
    fitted = (pd.Series(reloaded.predict(folds.masked_slug)) == folds.label).mean()
    size = Path(out).stat().st_size / 2**20
    print(f"{out}: {size:.1f} MiB, accuracy on its own training rows {fitted:.4f}")
    print(f"total: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
