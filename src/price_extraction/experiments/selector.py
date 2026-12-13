import json
from pathlib import Path
from typing import Self

import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from price_extraction.data import (
    N_FOLDS,
    NO_PRICE,
    VERTICALS,
    fold_id,
    load_dialogues,
    training_data,
)
from price_extraction.experiments.cascade import HOLDOUT, SEEDS, Cascade, replica
from price_extraction.experiments.confidence import RoutingRule
from price_extraction.experiments.cross_validation import fit_model, fold_model
from price_extraction.metrics import evaluate, evaluate_run
from price_extraction.span.model import SpanExtractor

OUTPUT = Path("artifacts/07_selector")


def _features(rows: pl.DataFrame) -> pl.DataFrame:
    """Малый отрыв указывает на конкурирующие фрагменты. Бесконечный отрыв даёт ноль."""
    return rows.select(
        pl.col("distance", "trio_distance"),
        (pl.col("gap", "trio_gap") + 1).pow(-1),
        pl.col("single", "trio") == NO_PRICE,
        *[(pl.col("vertical") == name).alias(name) for name in VERTICALS],
    )


class AnswerSelector:
    """Выбирает ответ тройки только там, где он отличается от первого прогноза."""

    def __init__(self) -> None:
        self.model = make_pipeline(StandardScaler(), LogisticRegression())

    def fit(self, rows: pl.DataFrame) -> Self:
        gold = pl.col("target")
        known = rows.filter(
            (pl.col("single") != pl.col("trio"))
            & ((gold == pl.col("single")) | (gold == pl.col("trio")))
        )
        self.train_size = len(known)
        self.model.fit(_features(known).to_numpy(), (known["trio"] == known["target"]).to_numpy())
        return self

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        disputed = rows.filter(pl.col("single") != pl.col("trio"))
        if disputed.is_empty():
            return rows.select("chat_id", target_price="single")

        prefer_trio = self.model.predict(_features(disputed).to_numpy())
        changes = disputed.filter(prefer_trio).select("chat_id", replacement="trio")
        return rows.join(changes, on="chat_id", how="left", maintain_order="left").select(
            "chat_id", target_price=pl.coalesce("replacement", "single")
        )


def _fold_scores(
    root: Path, train: pl.DataFrame, fold: int, threshold: float, rule: RoutingRule
) -> pl.DataFrame:
    """Все три модели обучены без диалогов текущего фолда."""
    models = [SpanExtractor(fold_model(root, fold))]
    fit = train.filter(fold_id() != fold)
    for seed in SEEDS:
        if fold == HOLDOUT:
            models.append(replica(root, train, seed, full=False))
        else:
            path = root / OUTPUT / f"fold_{fold}/seed_{seed}"
            models.append(fit_model(root, fit, path, seed=seed))

    held = train.filter(fold_id() == fold)
    scores = Cascade(models, threshold).score(held.drop("target"), rule)
    return held.select("chat_id", "vertical", "target", fold=pl.lit(fold)).join(
        scores, on="chat_id", validate="1:1", maintain_order="left"
    )


def check_selector(rows: pl.DataFrame) -> pl.DataFrame:
    """Сравнивает на фолдах, которые не использовались для выбора эпох и правила каскада."""
    results = []
    for fold in range(N_FOLDS):
        if fold in (0, HOLDOUT):
            continue
        held = rows.filter(pl.col("fold") == fold)
        selector = AnswerSelector().fit(rows.filter(pl.col("fold") != fold))
        predictions = {
            "Одна модель": held.select("chat_id", target_price="single"),
            "Каскад": held.select("chat_id", target_price=pl.coalesce("trio", "single")),
            "С выбором ответа": selector.predict(held.drop("target")),
        }
        scores = {k: round(evaluate(held, p).macro_f1, 5) for k, p in predictions.items()}
        results.append({"Фолд": fold, "Примеров для обучения": selector.train_size, **scores})
    return pl.DataFrame(results)


def run_selector(root: Path) -> None:
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((root / "artifacts/05_confidence/summary.json").read_text(encoding="utf-8"))
    threshold = report["threshold"]
    rule = RoutingRule(**report["rule"])
    train = training_data(root)

    rows = pl.concat(_fold_scores(root, train, fold, threshold, rule) for fold in range(N_FOLDS))
    if not rows["chat_id"].sort().equals(train["chat_id"].sort()):
        raise ValueError("Для обучения нужны прогнозы на каждом диалоге train ровно один раз")
    rows.write_csv(output / "oof.csv")
    check_selector(rows).write_csv(output / "folds.csv")
    selector = AnswerSelector().fit(rows)
    print(f"Примеров для обучения выбора ответа — {selector.train_size}", flush=True)

    main = SpanExtractor(root / "artifacts/03_modernbert/model")
    models = [main, *(replica(root, train, seed, full=True) for seed in SEEDS)]
    val = load_dialogues(root / "data/val.csv")
    scores = Cascade(models, threshold).score(val.drop("target"), rule)
    inputs = scores.join(val.select("chat_id", "vertical"), on="chat_id", maintain_order="left")
    answers = selector.predict(inputs)
    result = evaluate_run(val, answers, output, threshold=threshold)
    print(f"Macro-F1 на val — {result.macro_f1:.5f}")


if __name__ == "__main__":
    run_selector(Path.cwd())
