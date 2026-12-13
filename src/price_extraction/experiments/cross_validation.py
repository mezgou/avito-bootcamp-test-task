import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from price_extraction.data import N_FOLDS, fold_id, training_data
from price_extraction.metrics import evaluate
from price_extraction.span.model import MODEL, SEED, SpanExtractor, select_prices
from price_extraction.span.training import calibrate
from price_extraction.span.windows import build_windows

EPOCHS = 3


def fold_model(root: Path, fold: int) -> Path:
    """Используем веса эксперимента 03, если его нулевой фолд обучен столько же эпох."""
    previous = root / "artifacts/03_modernbert"
    if fold == 0 and (previous / "fold_0/model.safetensors").exists():
        report = json.loads((previous / "training.json").read_text(encoding="utf-8"))
        if report["epochs"] == EPOCHS:
            return previous / "fold_0"
    return root / f"artifacts/04_ensemble/fold_{fold}"


def fit_model(
    root: Path,
    train: pl.DataFrame,
    path: Path,
    *,
    seed: int = SEED,
    max_tokens: int | None = 2048,
) -> SpanExtractor:
    """Загружает готовую модель или обучает её на переданных диалогах."""
    if (path / "model.safetensors").exists():
        return SpanExtractor(path, seed=seed)

    local = root / "artifacts/pretrained/modernbert"
    model = SpanExtractor(local if local.is_dir() else MODEL, seed=seed)
    windows = build_windows(train, model.tokenizer, training=True)
    print(f"{path.name}, seed {seed}, окон для обучения {len(windows)}")
    for epoch, loss in enumerate(model.fit(windows, EPOCHS, max_tokens=max_tokens), 1):
        print(f"{path.name}, эпоха {epoch}, loss {loss:.4f}", flush=True)

    model.save(path)
    return model


def train_fold(root: Path, train: pl.DataFrame, fold: int) -> None:
    """Обучает модель без указанного фолда и сохраняет оценки на отложенных диалогах."""
    model = fit_model(root, train.filter(fold_id() != fold), fold_model(root, fold))
    held_out = train.filter(fold_id() == fold).drop("target")

    scores = model.score(build_windows(held_out, model.tokenizer))
    output = root / "artifacts/04_ensemble"
    output.mkdir(parents=True, exist_ok=True)
    scores.write_csv(output / f"oof_{fold}.csv")
    print(f"Фолд {fold}, записано {scores.height} прогнозов", flush=True)


def train_folds(root: Path, folds: Iterable[int] = range(N_FOLDS)) -> None:
    train = training_data(root)
    for fold in folds:
        train_fold(root, train, fold)


def evaluate_folds(root: Path) -> tuple[float, float]:
    """Оценивает каждый фолд с порогом остальных фолдов и выбирает единый порог для val."""
    output = root / "artifacts/04_ensemble"
    train = training_data(root).select("chat_id", "vertical", "target", fold=fold_id())
    parts = []
    for fold in range(N_FOLDS):
        scores = pl.read_csv(
            output / f"oof_{fold}.csv", schema_overrides={"chat_id": pl.String, "text": pl.String}
        )
        expected = train.filter(pl.col("fold") == fold)
        if not scores["chat_id"].sort().equals(expected["chat_id"].sort()):
            raise ValueError(f"Фолд {fold} содержит неверный набор диалогов")
        parts.append(scores)

    scores = train.join(pl.concat(parts), on="chat_id", validate="1:1", maintain_order="left")
    reports, answers = [], []
    for fold in range(N_FOLDS):
        held_out = scores.filter(pl.col("fold") == fold)
        others = scores.filter(pl.col("fold") != fold)
        _, threshold = calibrate(others, others.select("chat_id", "text", "margin"))
        predictions = select_prices(held_out, threshold)
        result = evaluate(held_out, predictions)
        reports.append(
            {"fold": fold, "size": len(held_out), "threshold": threshold, "f1": result.macro_f1}
        )
        answers.append(predictions)

    oof = pl.concat(answers)
    scores.select("chat_id", "fold", "text", "margin").join(
        oof, on="chat_id", maintain_order="left"
    ).write_csv(output / "oof.csv")
    pl.DataFrame(reports).write_csv(output / "folds.csv")

    _, threshold = calibrate(train, scores)
    return evaluate(train, oof).macro_f1, threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение RuModernBERT по фолдам")
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=range(N_FOLDS), default=list(range(N_FOLDS))
    )
    train_folds(Path.cwd(), parser.parse_args().folds)
