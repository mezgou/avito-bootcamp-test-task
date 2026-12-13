import json
from pathlib import Path

import polars as pl

from price_extraction.data import clean_train, fold_id, load_dialogues
from price_extraction.metrics import evaluate, evaluate_run
from price_extraction.span.model import MODEL, SpanExtractor, select_prices
from price_extraction.span.windows import build_windows


def calibrate(dev: pl.DataFrame, scores: pl.DataFrame) -> tuple[float, float]:
    """Перебирает пороги на шкале отрыва от [CLS]. При равенстве предпочитает близкий к нулю."""
    margins = scores["margin"].filter(scores["margin"].is_finite())
    thresholds = {0.0, *(round(x * 2) / 2 for x in margins)}
    return max(
        ((evaluate(dev, select_prices(scores, t)).macro_f1, t) for t in thresholds),
        key=lambda pair: (pair[0], -abs(pair[1]), pair[1]),
    )


def train_span(
    train: pl.DataFrame, output: Path, source: str | Path = MODEL
) -> tuple[SpanExtractor, float]:
    """Выбирает эпоху и порог на части train, затем повторяет обучение с исходных весов."""
    output.mkdir(parents=True, exist_ok=True)
    dev = train.filter(fold_id() == 0)
    dev_ids = set(dev["chat_id"])
    model = SpanExtractor(source)
    windows = build_windows(train, model.tokenizer, training=True)
    fit_windows = [w for w in windows if w.chat_id not in dev_ids]
    dev_windows = build_windows(dev.drop("target"), model.tokenizer)

    history = []
    for epoch, loss in enumerate(model.fit(fit_windows, epochs=3), 1):
        scores = model.score(dev_windows)
        f1, threshold = calibrate(dev, scores)
        print(
            f"Эпоха {epoch}, loss {loss:.4f}, Macro-F1 на dev {f1:.5f}, порог {threshold}",
            flush=True,
        )
        if not history or f1 > max(row["macro_f1"] for row in history):
            scores.write_csv(output / "dev_scores.csv")
            model.save(output / "fold_0")
        history.append({"epoch": epoch, "loss": loss, "macro_f1": f1, "threshold": threshold})

    best = max(history, key=lambda row: row["macro_f1"])
    del model
    print(f"Обучение на всём train, эпох — {best['epoch']}", flush=True)
    model = SpanExtractor(source)
    for epoch, loss in enumerate(model.fit(windows, epochs=best["epoch"]), 1):
        print(f"Эпоха {epoch}, loss {loss:.4f}", flush=True)

    model.save(output / "model")
    report = {
        "dev_size": dev.height,
        "train_size": len({w.chat_id for w in windows}),
        "epochs": best["epoch"],
        "threshold": best["threshold"],
        "history": history,
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return model, best["threshold"]


def run_experiment(root: Path) -> None:
    """Обучает RuModernBERT и сохраняет результаты для раздела 03 ноутбука."""
    output = root / "artifacts/03_modernbert"
    local = root / "artifacts/pretrained/modernbert"
    val = load_dialogues(root / "data/val.csv")
    inputs = val.drop("target")
    train = clean_train(load_dialogues(root / "data/train.csv"), validation=inputs)
    model, threshold = train_span(train, output, local if local.is_dir() else MODEL)

    scores = model.score(build_windows(inputs, model.tokenizer))
    scores.write_csv(output / "val_scores.csv")
    result = evaluate_run(val, select_prices(scores, threshold), output, threshold=threshold)
    print(f"Macro-F1 на val — {result.macro_f1:.5f}")


if __name__ == "__main__":
    run_experiment(Path.cwd())
