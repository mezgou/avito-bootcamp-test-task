from pathlib import Path
from typing import Self

import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from price_extraction.data import NO_PRICE, VERTICALS, clean_train, fold_id, load_dialogues
from price_extraction.metrics import evaluate, evaluate_run


def _features(rows: pl.DataFrame) -> pl.DataFrame:
    text = pl.col("text")
    return rows.select(
        "margin",
        length=text.str.len_chars().log1p(),
        digits=text.str.contains(r"\d"),
        letters=text.str.contains(r"\p{L}"),
        **{v: pl.col("vertical") == v for v in VERTICALS},
    )


def _answers(scores: pl.DataFrame, threshold: float) -> pl.DataFrame:
    price = pl.when(pl.col("probability") >= threshold).then("text").otherwise(pl.lit(NO_PRICE))
    return scores.select("chat_id", target_price=price)


class PriceVerifier:
    """Проверяет лучшую строку одной модели до применения порога NONE."""

    def __init__(self) -> None:
        self.model = make_pipeline(StandardScaler(), LogisticRegression())

    def fit(self, scores: pl.DataFrame) -> Self:
        rows = scores.filter(pl.col("margin").is_finite())
        correct = (rows["target"] != NO_PRICE) & (rows["text"] == rows["target"])
        features = _features(rows).to_numpy()
        probabilities = cross_val_predict(
            self.model,
            features,
            correct.to_numpy(),
            cv=PredefinedSplit(rows["fold"].to_numpy()),
            method="predict_proba",
        )[:, 1]
        oof = scores.join(
            rows.select("chat_id", pl.Series("probability", probabilities)),
            on="chat_id",
            how="left",
        )
        self.threshold = max(
            (i / 50 for i in range(51)),
            key=lambda t: (evaluate(scores, _answers(oof, t)).macro_f1, -abs(t - 0.5)),
        )
        self.model.fit(features, correct.to_numpy())
        return self

    def predict(self, scores: pl.DataFrame, threshold: float | None = None) -> pl.DataFrame:
        rows = scores.filter(pl.col("margin").is_finite())
        if rows.is_empty():
            return scores.select("chat_id", target_price=pl.lit(NO_PRICE))

        probabilities = self.model.predict_proba(_features(rows).to_numpy())[:, 1]
        estimates = rows.select("chat_id", pl.Series("probability", probabilities))
        combined = scores.join(estimates, on="chat_id", how="left", maintain_order="left")
        return _answers(combined, self.threshold if threshold is None else threshold)


def _join_scores(data: pl.DataFrame, path: Path) -> pl.DataFrame:
    scores = pl.read_csv(path, schema_overrides={"chat_id": pl.String, "text": pl.String})
    if not scores["chat_id"].sort().equals(data["chat_id"].sort()):
        raise ValueError(f"В {path.name} неверный набор диалогов")
    return data.drop("payload").join(
        scores.select("chat_id", "text", "margin"),
        on="chat_id",
        maintain_order="left",
        validate="1:1",
    )


def fit_verifier(root: Path, inputs: pl.DataFrame) -> PriceVerifier:
    train = clean_train(load_dialogues(root / "data/train.csv"), validation=inputs)
    path = root / "artifacts/04_ensemble/oof.csv"
    return PriceVerifier().fit(_join_scores(train.with_columns(fold=fold_id()), path))


def run_verifier(root: Path) -> None:
    """Обучает проверку цены на OOF-прогнозах и применяет её к модели на всём train."""
    val = load_dialogues(root / "data/val.csv")
    verifier = fit_verifier(root, val.drop("target"))
    inputs = _join_scores(val.drop("target"), root / "artifacts/04_ensemble/full/val_scores.csv")
    output = root / "artifacts/08_verifier"
    evaluate_run(val, verifier.predict(inputs, 0.5), output / "default", threshold=0.5)
    evaluate_run(val, verifier.predict(inputs), output, threshold=verifier.threshold)


if __name__ == "__main__":
    run_verifier(Path.cwd())
