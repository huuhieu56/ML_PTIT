"""Measure fully connected rating heads on the original Vietnamese review split."""
from copy import deepcopy
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from src.data_audit import light_text
from src.rating_features import scores
from src.review_experiments import CACHE, OUT, ROOT, SPLITS, lexical_features
from src.text_features import Word2VecFeatures


SETTINGS = [
    ((), 0.6, 0.001), ((), 1.0, 0.001),
    ((128,), 0.6, 0.001), ((128,), 1.0, 0.001),
    ((256, 64), 0.6, 0.001), ((256, 64), 1.0, 0.001),
]
EPOCHS = 30
PATIENCE = 5
SEEDS = (42, 137, 314)
BATCH = 256


def standardize(matrices):
    scaler = StandardScaler().fit(matrices[0])
    return [scaler.transform(matrix).astype(np.float32, copy=False) for matrix in matrices]


def features(frames):
    """Build feature maps using the original Train only."""
    train, validation, test = frames
    clean = [part.clean_text for part in frames]
    w2v = Word2VecFeatures(epochs=12, pooling="stats").fit(clean[0])
    yield "Word2Vec", standardize([w2v.transform(text) for text in clean])

    text = [part.raw_text.map(light_text) for part in frames]
    tfidf = lexical_features()
    matrix = tfidf.fit_transform(text[0])
    selector = SelectKBest(chi2, k=min(6144, matrix.shape[1])).fit(matrix, train.rating)
    sparse = [matrix, tfidf.transform(text[1]), tfidf.transform(text[2])]
    lexical = [16 * selector.transform(part).toarray() for part in sparse]
    yield "TF-IDF + chọn 6144 đặc trưng", lexical


def dense_head(width, hidden):
    layers = []
    for units in hidden:
        layers.extend([nn.Linear(width, units), nn.ReLU(), nn.Dropout(p=0.25)])
        width = units
    layers.append(nn.Linear(width, 5))
    return nn.Sequential(*layers)


def fit_head(inputs, labels, validation, truth, hidden, power, learning_rate, seed):
    torch.manual_seed(seed)
    model = dense_head(inputs.shape[1], hidden).to(inputs.device)
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    counts = torch.bincount(labels, minlength=5).float()
    weights = (counts / counts.max()).pow(-power)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(labels), device=labels.device).split(BATCH):
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs[batch]), labels[batch])
            loss.backward()
            optim.step()
        validation_logits = infer(model, validation)
        prediction = validation_logits.argmax(axis=1) + 1
        score = f1_score(truth, prediction, average="macro")
        if score > best:
            best, best_state, best_epoch = score, deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best_epoch


@torch.inference_mode()
def infer(model, values):
    model.eval()
    return np.concatenate([model(batch).cpu().numpy() for batch in values.split(1024)])


def isolated_mask(test):
    audit_path = CACHE / "test_overlap.csv"
    if not audit_path.is_file():
        return None
    audit = pd.read_csv(audit_path)
    hashes = test.raw_text.map(lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest())
    if hashes.tolist() != audit.text_sha256.tolist():
        raise ValueError("Test rows do not match the near-duplicate audit")
    return audit.isolated.to_numpy(dtype=bool)


def description(name, hidden, power, learning_rate, seed, epoch):
    return dict(feature=name, hidden="-".join(map(str, hidden)) if hidden else "0",
                balance=power, learning_rate=learning_rate, seed=seed, epoch=epoch)


def main():
    prepared = ROOT / "data" / "prepared"
    train, validation, test = frames = [
        pd.read_csv(prepared / f"{name}.csv", keep_default_na=False) for name in SPLITS
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    y = torch.as_tensor(train.rating.to_numpy() - 1, dtype=torch.long, device=device)
    trials, winners, representations = [], {}, {}
    with threadpool_limits(limits=2):
        for name, matrices in features(frames):
            representations[name] = matrices
            inputs, val = [torch.as_tensor(matrix, device=device) for matrix in matrices[:2]]
            for hidden, power, lr in SETTINGS:
                model, epoch = fit_head(inputs, y, val, validation.rating, hidden, power, lr, SEEDS[0])
                metrics = scores(validation.rating, infer(model, val).argmax(axis=1) + 1)
                metadata = description(name, hidden, power, lr, SEEDS[0], epoch)
                trials.append({"stage": "grid", **metadata, **metrics})
                bucket = "MLP" if hidden else "Tuyến tính"
                if bucket not in winners or metrics["macro_f1"] > winners[bucket][0]:
                    winners[bucket] = metrics["macro_f1"], name, hidden, power, lr, epoch, model.cpu()
                print(name, metadata["hidden"], power, lr, epoch, f"Validation {metrics['macro_f1']:.2%}",
                      flush=True)

        mask = isolated_mask(test)
        test_rows = []
        for bucket, (_, name, hidden, power, lr, epoch, model) in winners.items():
            inputs, val, heldout = [torch.as_tensor(matrix, device=device)
                                     for matrix in representations[name]]
            models = [(SEEDS[0], epoch, model.to(device))]
            if hidden:
                for seed in SEEDS[1:]:
                    fitted, epoch = fit_head(inputs, y, val, validation.rating, hidden, power, lr, seed)
                    models.append((seed, epoch, fitted))
            for seed, epoch, fitted in models:
                validation_metrics = scores(validation.rating, infer(fitted, val).argmax(axis=1) + 1)
                metadata = description(name, hidden, power, lr, seed, epoch)
                if seed != SEEDS[0]:
                    trials.append({"stage": "repeat", **metadata, **validation_metrics})
                prediction = infer(fitted, heldout).argmax(axis=1) + 1
                metrics = scores(test.rating, prediction)
                row = dict(model=bucket, **metadata, train_rows=len(train), test_rows=len(test),
                           validation_macro_f1=validation_metrics["macro_f1"], **metrics)
                if mask is not None:
                    row["isolated_macro_f1"] = f1_score(test.rating[mask], prediction[mask], average="macro")
                test_rows.append(row)
                print(bucket, seed, f"Test {metrics['macro_f1']:.2%}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(OUT / "rating_fully_connected_validation.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT / "rating_fully_connected_test.csv", index=False)


if __name__ == "__main__":
    main()
