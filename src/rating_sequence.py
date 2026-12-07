"""Compare pooled and sequence-based Word2Vec models on original Vietnamese reviews."""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src.rating_features import scores
from src.rating_fully_connected import fit_head, infer, isolated_mask, standardize
from src.review_experiments import OUT, ROOT, SPLITS
from src.text_features import Word2VecFeatures, tokenize


LIMIT = 80
SEED = 42
BATCH = 128
MAX_EPOCHS = 18
PATIENCE = 4
SETTINGS = (("random", 0.0), ("frozen", 0.0), ("tuned", 0.0), ("tuned", 0.3))


def trim(text):
    tokens = tokenize(text)
    if len(tokens) > LIMIT:
        tokens = tokens[: LIMIT // 2] + tokens[-LIMIT // 2 :]
    return " ".join(tokens)


def encode(texts, vocabulary, device):
    ids = np.zeros((len(texts), LIMIT), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = [vocabulary.get(token, 1) for token in tokenize(text)] or [1]
        ids[row, :len(tokens)] = tokens
    return torch.as_tensor(ids, device=device)


def embedding_weights(vectors):
    raw = torch.as_tensor(vectors.vectors.copy())
    scaled = F.normalize(raw, dim=1) * (vectors.vector_size ** 0.5 * 0.25)
    return torch.cat([torch.zeros_like(scaled[:1]), scaled.mean(0, keepdim=True), scaled])


def valid_pool(values, mask):
    mask = mask.unsqueeze(-1)
    maximum = values.masked_fill(~mask, -torch.inf).amax(dim=1)
    average = values.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return torch.cat([maximum, average], dim=1)


def reverse_valid(values, mask):
    steps = torch.arange(values.shape[1], device=values.device)[None, :]
    indexes = (mask.sum(dim=1, keepdim=True) - 1 - steps).clamp_min(0)
    reversed_values = values.gather(1, indexes.unsqueeze(-1).expand_as(values))
    return reversed_values.masked_fill(~mask.unsqueeze(-1), 0)


class RatingSequence(nn.Module):
    def __init__(self, arch, weights, initialization):
        super().__init__()
        self.arch = arch
        width = weights.shape[1]
        if initialization == "random":
            weights = torch.empty_like(weights).normal_(std=0.25)
            weights[0].zero_()
        self.embedding = nn.Embedding.from_pretrained(
            weights.clone(), freeze=initialization == "frozen", padding_idx=0)
        self.input_dropout = nn.Dropout(0.15)
        if arch == "TextCNN":
            self.convs = nn.ModuleList(nn.Conv1d(width, 64, k, padding=k // 2) for k in (3, 5, 7))
            output_width = 3 * 64
        elif arch == "BiGRU":
            self.forward_gru = nn.GRU(width, 64, batch_first=True)
            self.backward_gru = nn.GRU(width, 64, batch_first=True)
            output_width = 2 * 64
        elif arch == "Transformer":
            self.positions = nn.Embedding(LIMIT, width)
            self.attention = nn.TransformerEncoderLayer(
                width, nhead=4, dim_feedforward=192, dropout=0.2, activation="gelu",
                batch_first=True, norm_first=True)
            output_width = width
        else:
            raise ValueError(f"Unknown sequence architecture: {arch}")
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(output_width * 2, 5))

    def forward(self, ids):
        mask = ids.ne(0)
        words = self.input_dropout(self.embedding(ids))
        if self.arch == "TextCNN":
            channels = words.transpose(1, 2)
            values = torch.cat([conv(channels).relu().transpose(1, 2) for conv in self.convs], dim=2)
        elif self.arch == "BiGRU":
            forward, _ = self.forward_gru(words)
            backward, _ = self.backward_gru(reverse_valid(words, mask))
            values = torch.cat([forward, reverse_valid(backward, mask)], dim=2)
        else:
            positions = torch.arange(ids.shape[1], device=ids.device)
            values = self.attention(words + 0.25 * self.positions(positions), src_key_padding_mask=~mask)
        return self.classifier(valid_pool(values, mask))


@torch.inference_mode()
def predict(model, values):
    model.eval()
    return np.concatenate([model(batch).argmax(1).cpu().numpy() + 1 for batch in values.split(BATCH * 2)])


def fit_sequence(arch, initialization, ordinal, weights, X, y, V, truth, seed):
    torch.manual_seed(seed)
    model = RatingSequence(arch, weights, initialization).to(X.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    counts = torch.bincount(y, minlength=5).float()
    objective = nn.CrossEntropyLoss(weight=(counts / counts.max()).pow(-0.65))
    cuts = torch.arange(4, device=X.device)
    best, best_state, selected_epoch = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(y), device=X.device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(X[batch])
            loss = objective(logits, y[batch])
            if ordinal:
                cdf = logits.softmax(dim=1).cumsum(dim=1)[:, :-1]
                target = (y[batch, None] <= cuts).float()
                loss = loss + ordinal * F.mse_loss(cdf, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        metric = f1_score(truth, predict(model, V), average="macro")
        if metric > best:
            best, best_state, selected_epoch = metric, deepcopy(model.state_dict()), epoch
        if epoch - selected_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, selected_epoch


def metadata(model, initialization, ordinal, epoch, seed):
    return dict(model=model, initialization=initialization, ordinal_weight=ordinal, epoch=epoch, seed=seed)


def main():
    train, val, test = frames = [
        pd.read_csv(ROOT / "data" / "prepared" / f"{split}.csv", keep_default_na=False) for split in SPLITS
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    y = torch.as_tensor(train.rating.to_numpy() - 1, dtype=torch.long, device=device)
    texts = [frame.clean_text.map(trim) for frame in frames]
    with threadpool_limits(limits=2):
        w2v = Word2VecFeatures(epochs=12, pooling="stats").fit(texts[0])
        vectors = w2v.vectors_
        vocab = {word: index + 2 for index, word in enumerate(vectors.index_to_key)}
        weights = embedding_weights(vectors)
        X, V, T = [encode(part, vocab, device) for part in texts]
        print("Word2Vec vocabulary", len(vocab), flush=True)

        pooled = [torch.as_tensor(matrix, device=device) for matrix in standardize(
            [w2v.transform(part) for part in texts])]
        mlp, epoch = fit_head(pooled[0], y, pooled[1], val.rating, (256, 64), 0.65, 0.001, SEED)
        base_metadata = metadata("MLP", "pooled", 0.0, epoch, SEED)
        base_validation = scores(val.rating, infer(mlp, pooled[1]).argmax(1) + 1)
        trials = [{"stage": "grid", **base_metadata, **base_validation}]
        selected = [(base_metadata, base_validation, infer(mlp, pooled[2]).argmax(1) + 1)]
        print("MLP", f"Validation {base_validation['macro_f1']:.2%}", flush=True)

        for arch in ("TextCNN", "BiGRU", "Transformer"):
            best = None
            for initialization, ordinal in SETTINGS:
                model, epoch = fit_sequence(arch, initialization, ordinal, weights, X, y, V, val.rating, SEED)
                result = scores(val.rating, predict(model, V))
                config = metadata(arch, initialization, ordinal, epoch, SEED)
                trials.append({"stage": "grid", **config, **result})
                if best is None or result["macro_f1"] > best[1]["macro_f1"]:
                    best = config, result, model
                print(arch, initialization, ordinal, epoch, f"Validation {result['macro_f1']:.2%}", flush=True)
            config, result, model = best
            selected.append((config, result, predict(model, T)))
            repeated, epoch = fit_sequence(arch, config["initialization"], config["ordinal_weight"],
                                           weights, X, y, V, val.rating, 137)
            repeat_config = metadata(arch, config["initialization"], config["ordinal_weight"], epoch, 137)
            result = scores(val.rating, predict(repeated, V))
            trials.append({"stage": "repeat", **repeat_config, **result})
            selected.append((repeat_config, result, predict(repeated, T)))
            print(arch, "seed 137", f"Validation {result['macro_f1']:.2%}", flush=True)

    mask = isolated_mask(test)
    rows = []
    for config, result, prediction in selected:
        metrics = scores(test.rating, prediction)
        row = dict(**config, train_rows=len(train), test_rows=len(test),
                   validation_macro_f1=result["macro_f1"], **metrics)
        if mask is not None:
            row["isolated_macro_f1"] = f1_score(test.rating[mask], prediction[mask], average="macro")
        rows.append(row)
        print(config["model"], config["seed"], f"Test {metrics['macro_f1']:.2%}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(OUT / "rating_sequence_validation.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "rating_sequence_test.csv", index=False)


if __name__ == "__main__":
    main()
