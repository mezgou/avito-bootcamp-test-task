import re
from typing import Self

import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

from price_extraction.data import NO_PRICE, fold_id
from price_extraction.metrics import evaluate

WINDOW = 48


def _contexts(dialogues: pl.DataFrame, candidates: pl.DataFrame) -> list[str]:
    rows = candidates.join(
        dialogues.select("chat_id", "vertical", "payload"),
        on="chat_id",
        how="left",
        maintain_order="left",
        validate="m:1",
    ).select(
        "vertical",
        "start",
        "end",
        message=pl.col("payload").list.get("message_index").struct.field("text"),
        largest=pl.col("amount") == pl.col("amount").max().over("chat_id"),
    )

    contexts = []
    for vertical, start, end, message, largest in rows.iter_rows():
        left = message[max(0, start - WINDOW) : start]
        right = message[end : end + WINDOW]
        rank = "maxprice" if largest else "smaller"
        context = f"{vertical} |{left}<{message[start:end]}>{right}| {rank}"
        contexts.append(re.sub(r"\d", "0", context))

    return contexts


def _best(dialogues: pl.DataFrame, candidates: pl.DataFrame, scores: pl.Series) -> pl.DataFrame:
    top = (
        candidates.select("chat_id", "text", score=scores)
        .sort("score", descending=True, maintain_order=True)
        .unique("chat_id", keep="first")
    )
    return dialogues.select("chat_id").join(top, on="chat_id", how="left", maintain_order="left")


def _answers(best: pl.DataFrame, threshold: float) -> pl.DataFrame:
    price = pl.when(pl.col("score") >= threshold).then("text").otherwise(pl.lit(NO_PRICE))
    return best.select("chat_id", target_price=price)


class TfidfRanker:
    """Оценивает кандидатов по контексту и подбирает порог отказа на train."""

    def __init__(self) -> None:
        characters = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True
        )
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"\w+|[^\w\s]")
        classifier = LogisticRegression(solver="lbfgs", alpha=0.125, tol=1e-5, max_iter=300)
        self.pipeline = make_pipeline(make_union(characters, words), classifier)

    def fit(self, train: pl.DataFrame, candidates: pl.DataFrame) -> Self:
        contexts = _contexts(train, candidates)

        labels = train.select("chat_id", "target", fold=fold_id())
        rows = candidates.join(labels, on="chat_id", how="left", maintain_order="left")
        correct = (rows["text"] == rows["target"]).to_numpy()

        scores = cross_val_predict(
            self.pipeline,
            contexts,
            correct,
            cv=PredefinedSplit(rows["fold"].to_numpy()),
            method="predict_proba",
        )[:, 1]

        best = _best(train, candidates, pl.Series(scores))
        thresholds = [i / 50 for i in range(51)]
        self.oof_macro_f1, self.threshold = max(
            (evaluate(train, _answers(best, t)).macro_f1, t) for t in thresholds
        )

        self.pipeline.fit(contexts, correct)
        return self

    def predict(self, dialogues: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
        if candidates.is_empty():
            return dialogues.select("chat_id", target_price=pl.lit(NO_PRICE))

        contexts = _contexts(dialogues, candidates)
        scores = self.pipeline.predict_proba(contexts)[:, 1]
        best = _best(dialogues, candidates, pl.Series(scores))
        return _answers(best, self.threshold)
