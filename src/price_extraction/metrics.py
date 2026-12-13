import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from price_extraction.data import NO_PRICE, VERTICALS


@dataclass(frozen=True)
class EvaluationResult:
    macro_f1: float
    by_vertical: pl.DataFrame


def _validate_rows(frame: pl.DataFrame, price_column: str) -> None:
    for name in ("chat_id", price_column):
        column = frame[name]
        if (
            column.dtype != pl.String
            or column.has_nulls()
            or (column.str.strip_chars() == "").any()
        ):
            raise ValueError(f"{name} должен содержать непустые строки")

    if frame["chat_id"].n_unique() != frame.height:
        raise ValueError(f"В таблице с {price_column} повторяются chat_id")


def evaluate(dialogues: pl.DataFrame, predictions: pl.DataFrame) -> EvaluationResult:
    """Сопоставляет ответы по chat_id и считает Macro-F1 по точному совпадению цены."""
    _validate_rows(dialogues, "target")
    _validate_rows(predictions, "target_price")

    if not dialogues["vertical"].is_in(VERTICALS, nulls_equal=True).all():
        raise ValueError("Неизвестная категория диалога")

    rows = dialogues.select("chat_id", "vertical", "target").join(
        predictions.select("chat_id", "target_price"), on="chat_id"
    )
    if rows.height != dialogues.height or rows.height != predictions.height:
        raise ValueError("Наборы chat_id в разметке и предсказаниях должны совпадать")

    target = pl.col("target")
    prediction = pl.col("target_price")
    has_prediction = prediction != NO_PRICE

    counts = rows.group_by(pl.col("vertical").cast(pl.String)).agg(
        correct=(has_prediction & (prediction == target)).sum(),
        predicted=has_prediction.sum(),
        actual=(target != NO_PRICE).sum(),
    )

    denominator = pl.col("predicted") + pl.col("actual")
    f1 = pl.when(denominator > 0).then(2 * pl.col("correct") / denominator).otherwise(0.0)
    by_vertical = (
        pl.DataFrame({"vertical": VERTICALS})
        .join(counts, on="vertical", how="left", maintain_order="left")
        .fill_null(0)
        .with_columns(f1=f1)
    )

    return EvaluationResult(macro_f1=by_vertical["f1"].mean(), by_vertical=by_vertical)


def evaluate_run(
    validation: pl.DataFrame,
    predictions: pl.DataFrame,
    output_dir: Path,
    *,
    threshold: float | None = None,
) -> EvaluationResult:
    """Сохраняет оценку и прогнозы для сравнения моделей на одних и тех же диалогах."""
    answers = predictions.select("chat_id", "target_price")
    result = evaluate(validation, answers)
    metrics = {"macro_f1": result.macro_f1, "by_vertical": result.by_vertical.to_dicts()}
    if threshold is not None:
        metrics["threshold"] = threshold

    output_dir.mkdir(parents=True, exist_ok=True)
    answers.write_csv(output_dir / "val.csv")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    return result
