from dataclasses import dataclass
from math import inf

import polars as pl

from price_extraction.metrics import evaluate

SIGNALS = ("distance", "gap", "combined")
BUDGETS = (5, 10, 20)


def confidence(scores: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Меньшее значение означает меньше уверенности в ответе первой модели."""
    distance = (pl.col("margin") - threshold).abs()
    gap = pl.when(pl.col("margin") >= threshold).then("gap").otherwise(inf)
    return scores.select(
        "chat_id", distance=distance, gap=gap, combined=pl.min_horizontal(distance, gap)
    )


@dataclass(frozen=True)
class RoutingRule:
    signal: str
    cutoff: float

    def select(self, rows: pl.DataFrame) -> pl.Series:
        return rows[self.signal] <= self.cutoff


def _cutoff(values: pl.Series, budget: int) -> float:
    """Целиком оставляем группу одинаковых оценок за границей бюджета, если она не помещается."""
    ordered = values.filter(values.is_finite()).sort()
    count = min(len(ordered), len(values) * budget // 100)
    while 0 < count < len(ordered) and ordered[count - 1] == ordered[count]:
        count -= 1
    return ordered[count - 1] if count else -1.0


def route_stats(rows: pl.DataFrame, selected: pl.Series | bool) -> dict:
    """Считает качество при замене выбранных ответов прогнозом трёх моделей."""
    if isinstance(selected, bool):
        selected = pl.repeat(selected, len(rows), eager=True)

    answers = rows.select(
        "chat_id", target_price=pl.when(selected).then("trio").otherwise("single")
    )
    wrong = rows["single"] != rows["target"]
    correct = answers["target_price"] == rows["target"]
    return {
        "size": len(rows),
        "routed": selected.sum(),
        "errors": wrong.sum(),
        "routed_errors": (selected & wrong).sum(),
        "fixed": (wrong & correct).sum(),
        "new_errors": (~wrong & ~correct).sum(),
        "macro_f1": evaluate(rows, answers).macro_f1,
    }


def tune_rule(rows: pl.DataFrame) -> tuple[RoutingRule, pl.DataFrame]:
    """При равном Macro-F1 предпочитаем меньший бюджет, затем первый сигнал по порядку."""
    trials = []
    for budget in BUDGETS:
        for signal in SIGNALS:
            rule = RoutingRule(signal, _cutoff(rows[signal], budget))
            stats = route_stats(rows, rule.select(rows))
            trials.append(dict(budget=budget, signal=signal, cutoff=rule.cutoff, **stats))

    best = max(trials, key=lambda row: row["macro_f1"])
    return RoutingRule(best["signal"], best["cutoff"]), pl.DataFrame(trials)
