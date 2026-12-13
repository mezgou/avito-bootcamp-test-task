import json
from pathlib import Path

import numpy as np
import polars as pl

from price_extraction.data import NO_PRICE, VERTICALS
from price_extraction.metrics import evaluate


def compare_predictions(validation: pl.DataFrame, runs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Сравнивает выдачу моделей на тех же диалогах, разделяя пропуски и неверные суммы."""
    rows = []
    for name, predictions in runs.items():
        result = evaluate(validation, predictions)
        pairs = validation.select("chat_id", "target").join(predictions, on="chat_id")
        actual = pairs["target"] != NO_PRICE
        predicted = pairs["target_price"] != NO_PRICE
        exact = pairs["target"] == pairs["target_price"]

        rows.append(
            {
                "Метод": name,
                "Точные цены": (actual & exact).sum(),
                "Лишние цены": (~actual & predicted).sum(),
                "Пропуски": (actual & ~predicted).sum(),
                "Неверные цены": (actual & predicted & ~exact).sum(),
                "Macro-F1": round(result.macro_f1, 5),
            }
        )

    return pl.DataFrame(rows)


def fold_summary(directory: Path) -> pl.DataFrame:
    """Сопоставляет оценки фолда на отложенной части train и на общей val."""
    folds = pl.read_csv(directory / "folds.csv")
    val = []
    for fold in folds["fold"]:
        path = directory / f"fold_{fold}/metrics.json"
        val.append(json.loads(path.read_text(encoding="utf-8"))["macro_f1"])

    return folds.select(
        pl.col("fold").alias("Фолд"),
        pl.col("size").alias("Диалогов"),
        pl.col("threshold").alias("Порог на фолде"),
        pl.col("f1").round(5).alias("Macro-F1 на фолде"),
        pl.Series("Macro-F1 на val", val).round(5),
    )


def ensemble_summary(
    validation: pl.DataFrame, directory: Path, names: dict[str, str]
) -> pl.DataFrame:
    """Считает изменения ответов относительно первого метода, включая ответы NONE."""
    timing = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    truth = validation.select("chat_id", "target")
    reference = None
    rows = []
    for key, name in names.items():
        predictions = pl.read_csv(directory / key / "val.csv", infer_schema=False)
        result = evaluate(validation, predictions)
        pairs = truth.join(predictions, on="chat_id", maintain_order="left")
        correct = pairs["target"] == pairs["target_price"]
        if reference is None:
            reference = correct

        rows.append(
            {
                "Модель": name,
                "Macro-F1": round(result.macro_f1, 5),
                "Время, с": round(timing["median_seconds"][key], 2),
                "Исправлено": (~reference & correct).sum(),
                "Новых ошибок": (reference & ~correct).sum(),
            }
        )

    return pl.DataFrame(rows)


def routing_summary(check: dict, names: dict[str, str]) -> pl.DataFrame:
    """Показывает, сколько ошибок попало на второй проход и сколько удалось исправить."""
    rows = []
    for key, name in names.items():
        stats = check[key]
        rows.append(
            {
                "Модель": name,
                "Передано": stats["routed"],
                "Доля, %": round(100 * stats["routed"] / stats["size"], 1),
                "Из них с ошибкой": stats["routed_errors"],
                "Исправлено": stats["fixed"],
                "Новых ошибок": stats["new_errors"],
                "Macro-F1": round(stats["macro_f1"], 5),
            }
        )
    return pl.DataFrame(rows)


def cascade_errors(validation: pl.DataFrame, directory: Path) -> pl.DataFrame:
    """Сравнивает изменения ответов и F1 внутри каждой категории."""
    flags = pl.read_csv(directory / "routing.csv", schema_overrides={"chat_id": pl.String})
    rows = validation.select("chat_id", "vertical", "target").join(
        flags, on="chat_id", validate="1:1"
    )
    if len(rows) != len(validation) or len(flags) != len(rows):
        raise ValueError("Для каждого диалога нужна одна отметка о перепроверке")

    scores = {"vertical": VERTICALS}
    for key, name in (("single", "F1 одной модели"), ("cascade", "F1 каскада")):
        answers = pl.read_csv(directory / key / "val.csv", infer_schema=False)
        result = evaluate(validation, answers).by_vertical
        scores[name] = result["f1"].round(5)
        rows = rows.join(answers.rename({"target_price": key}), on="chat_id")

    error = pl.col("single") != pl.col("target")
    correct = pl.col("cascade") == pl.col("target")
    counts = rows.group_by("vertical").agg(
        error.sum().alias("Ошибок"),
        (error & pl.col("routed")).sum().alias("Из них передано"),
        (error & correct).sum().alias("Исправлено"),
        (~error & ~correct).sum().alias("Новых ошибок"),
    )
    return (
        counts.sort("vertical")
        .with_columns(pl.col("vertical").cast(pl.String))
        .join(pl.DataFrame(scores), on="vertical", maintain_order="left")
        .rename({"vertical": "Категория"})
    )


def analyze_disagreements(
    validation: pl.DataFrame, directory: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Разделяет ошибки первой модели и оценивает предел выбора из двух готовых ответов."""
    rows = validation.select("chat_id", "target")
    for key in ("single", "cascade", "trio"):
        answers = pl.read_csv(directory / key / "val.csv", infer_schema=False)
        rows = rows.join(answers.rename({"target_price": key}), on="chat_id", validate="1:1")

    gold, first = pl.col("target"), pl.col("single")
    nested = first.str.contains(gold, literal=True) | gold.str.contains(first, literal=True)
    reason = (
        pl.when(gold == NO_PRICE)
        .then(pl.lit("Лишняя цена"))
        .when(first == NO_PRICE)
        .then(pl.lit("Пропуск"))
        .when(nested)
        .then(pl.lit("Одна строка входит в другую"))
        .otherwise(pl.lit("Другой фрагмент"))
    )
    errors = (
        rows.filter(first != gold)
        .group_by(reason.alias("Ошибка первой модели"))
        .agg(
            pl.len().alias("Всего"),
            (pl.col("cascade") == gold).sum().alias("Исправил каскад"),
            (pl.col("trio") == gold).sum().alias("Исправила тройка"),
        )
        .sort("Всего", descending=True)
    )

    comparisons = []
    for key, name in (("cascade", "Каскад"), ("trio", "Все три")):
        other = pl.col(key)
        # При двух ошибках NONE, если доступен, не добавляет лишнюю цену в знаменатель F1.
        use_other = (other == gold) | ((first != gold) & (other == NO_PRICE))
        oracle = rows.select(
            "chat_id", target_price=pl.when(use_other).then(other).otherwise(first)
        )
        upper = evaluate(validation, oracle).macro_f1
        comparisons.append(
            rows.filter(first != other).select(
                pl.lit(name).alias("Второй ответ"),
                pl.len().alias("Различий"),
                (first == gold).sum().alias("Верный первый"),
                (other == gold).sum().alias("Верный второй"),
                ((first != gold) & (other != gold)).sum().alias("Оба неверны"),
                pl.lit(round(upper, 5)).alias("Предел Macro-F1"),
            )
        )
    return errors, pl.concat(comparisons)


def analyze_candidates(
    validation: pl.DataFrame, candidates: pl.DataFrame, predictions: pl.DataFrame
) -> pl.DataFrame:
    """Проверяет наличие точного ответа среди кандидатов и разделяет причины ошибок."""
    available = candidates.select("chat_id", target="text").unique().with_columns(found=True)
    rows = (
        validation.select("chat_id", "vertical", "target")
        .join(predictions, on="chat_id", validate="1:1")
        .join(available, on=["chat_id", "target"], how="left")
    )

    positive = pl.col("target") != NO_PRICE
    predicted = pl.col("target_price") != NO_PRICE
    found = pl.col("found").fill_null(False)
    wrong = pl.col("target") != pl.col("target_price")

    return (
        rows.group_by("vertical")
        .agg(
            actual=positive.sum(),
            covered=(positive & found).sum(),
            missing=(positive & ~found & wrong).sum(),
            wrong_choice=(positive & found & wrong).sum(),
            false_positive=(~positive & predicted).sum(),
        )
        .sort("vertical")
    )


def ensemble_validation(counts: pl.DataFrame) -> pl.DataFrame:
    """Восстанавливает F1 по счётчикам общей части val для одиночной модели и ансамблей."""
    denominator = pl.col("predicted") + pl.col("actual")
    f1 = 2 * pl.col("correct") / denominator.clip(lower_bound=1)
    scores = counts.with_columns(f1=f1)

    return (
        scores.group_by("method", maintain_order=True)
        .agg(
            pl.col("dialogues").sum().alias("Диалогов"),
            pl.col("f1").mean().round(5).alias("Macro-F1"),
            pl.col("fixed").sum().alias("Исправлено"),
            pl.col("regressed").sum().alias("Новых ошибок"),
            *(
                pl.col("f1").filter(pl.col("vertical") == name).item().round(3).alias(name)
                for name in VERTICALS
            ),
        )
        .rename({"method": "Вариант"})
    )


def _bootstrap_f1(pairs: pl.DataFrame, repeats: int = 5000) -> np.ndarray:
    """Сохраняет размеры категорий. Одинаковый seed даёт одни и те же диалоги для всех методов."""
    rng = np.random.default_rng(42)
    scores = np.zeros(repeats)
    for vertical in VERTICALS:
        rows = pairs.filter(pl.col("vertical") == vertical)
        if rows.is_empty():
            continue
        indices = rng.integers(len(rows), size=(repeats, len(rows)), dtype=np.int32)
        target, answer = rows["target"], rows["target_price"]
        exact = ((target == answer) & (target != NO_PRICE)).to_numpy()
        counts = (target != NO_PRICE).to_numpy().astype(np.uint8) + (answer != NO_PRICE).to_numpy()
        numerator = 2 * exact[indices].sum(axis=1)
        denominator = counts[indices].sum(axis=1)
        scores += numerator / np.maximum(denominator, 1)

    return scores / len(VERTICALS)


def final_summary(val: pl.DataFrame, base: Path, names: dict[str, str]) -> pl.DataFrame:
    """Сравнивает финалистов с первой моделью на одних и тех же выборках из val."""
    timing = json.loads((base / "10_final/summary.json").read_text(encoding="utf-8"))
    rows = []
    reference = None
    for key, name in names.items():
        answers = pl.read_csv(base / key / "val.csv", infer_schema=False)
        score = evaluate(val, answers).macro_f1
        pairs = val.select("chat_id", "vertical", "target").join(
            answers, on="chat_id", maintain_order="left"
        )
        samples = _bootstrap_f1(pairs)
        if reference is None:
            reference = samples
            baseline = score

        low, high = np.quantile(samples - reference, [0.025, 0.975])
        rows.append(
            {
                "Метод": name,
                "Macro-F1": round(score, 5),
                "Разница": round(score - baseline, 5),
                "Нижняя граница": round(float(low), 5),
                "Верхняя граница": round(float(high), 5),
                "Время, с": round(timing["median_seconds"][key], 2),
            }
        )
    return pl.DataFrame(rows)
