import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import polars as pl
import torch

from price_extraction.data import fold_id, load_dialogues, training_data
from price_extraction.experiments.confidence import RoutingRule, confidence, route_stats, tune_rule
from price_extraction.experiments.cross_validation import EPOCHS, fit_model, fold_model
from price_extraction.metrics import evaluate_run
from price_extraction.span.model import (
    SpanExtractor,
    decode,
    score_windows,
    select_prices,
    token_logits,
)
from price_extraction.span.windows import build_windows

HOLDOUT = 1
SEEDS = (42, 2026)
OUTPUT = Path("artifacts/05_confidence")


def replica(root: Path, train: pl.DataFrame, seed: int, *, full: bool) -> SpanExtractor:
    """Повторяет обучение основной модели с другим seed на том же наборе диалогов."""
    group = "full" if full else f"fold_{HOLDOUT}"
    path = root / OUTPUT / group / f"seed_{seed}"
    fit = train if full else train.filter(fold_id() != HOLDOUT)
    return fit_model(root, fit, path, seed=seed, max_tokens=None if full else 2048)


@dataclass
class Cascade:
    models: list[SpanExtractor]
    threshold: float

    def __post_init__(self) -> None:
        if len(self.models) != 3:
            raise ValueError("Для каскада нужны основная модель и две дополнительные")
        vocab = self.models[0].tokenizer.get_vocab()
        if any(model.tokenizer.get_vocab() != vocab for model in self.models[1:]):
            raise ValueError("Для усреднения логитов нужен общий токенизатор")

    def score(self, inputs: pl.DataFrame, rule: RoutingRule | None = None) -> pl.DataFrame:
        """Без правила оценивает все диалоги тройкой для подбора границы на train."""
        windows = build_windows(inputs, self.models[0].tokenizer)
        first = token_logits(self.models[:1], windows)
        scores = decode(windows, first)
        single = select_prices(scores, self.threshold)["target_price"]
        rows = confidence(scores, self.threshold).with_columns(single=single)

        selected = rows if rule is None else rows.filter(rule.select(rows))
        ids = set(selected["chat_id"])
        retry = [w for w in windows if w.chat_id in ids]
        logits = token_logits(self.models[1:], retry, first_pass=first)
        scores = decode(retry, logits)
        trio = confidence(scores, self.threshold).select(
            "chat_id",
            trio=select_prices(scores, self.threshold)["target_price"],
            trio_distance="distance",
            trio_gap="gap",
        )
        return rows.join(trio, on="chat_id", how="left", maintain_order="left")

    def predict(self, inputs: pl.DataFrame, rule: RoutingRule) -> pl.DataFrame:
        rows = self.score(inputs, rule)
        return rows.select(
            "chat_id",
            target_price=pl.coalesce("trio", "single"),
            routed=pl.col("trio").is_not_null(),
        )


def _calibration(root: Path, train: pl.DataFrame, threshold: float) -> tuple[RoutingRule, dict]:
    """Делит общий отложенный фолд по содержимому до подбора правила."""
    holdout = train.filter(fold_id() == HOLDOUT)
    split = holdout.select(
        "chat_id", "vertical", "target", check=pl.col("payload").hash(seed=2026) % 2
    )
    main = SpanExtractor(fold_model(root, HOLDOUT))
    models = [main, *(replica(root, train, seed, full=False) for seed in SEEDS)]
    scores = Cascade(models, threshold).score(holdout.drop("target"))
    rows = split.join(scores, on="chat_id", validate="1:1", maintain_order="left")

    tune, check = rows.filter(pl.col("check") == 0), rows.filter(pl.col("check") == 1)
    rule, trials = tune_rule(tune)
    trials.write_csv(root / OUTPUT / "trials.csv")
    rows.write_csv(root / OUTPUT / "holdout.csv")

    report = {
        "rule": asdict(rule),
        "threshold": threshold,
        "tune": route_stats(tune, False),
        "check": {
            "single": route_stats(check, False),
            "cascade": route_stats(check, rule.select(check)),
            "trio": route_stats(check, True),
        },
    }
    return rule, report


def _benchmark(cascade: Cascade, rule: RoutingRule, val: pl.DataFrame, output: Path) -> dict:
    """Замеряет реальные проходы по val с токенизацией, включая выбор диалогов в каскаде."""
    inputs = val.drop("target")
    models, threshold = cascade.models, cascade.threshold

    def trio(data: pl.DataFrame) -> pl.DataFrame:
        windows = build_windows(data, models[0].tokenizer)
        return select_prices(score_windows(models, windows), threshold)

    methods = {
        "single": lambda data: models[0].predict(data, threshold),
        "cascade": lambda data: cascade.predict(data, rule),
        "trio": trio,
    }
    times = {key: [] for key in methods}
    names = list(methods)
    cascade.predict(inputs.head(128), rule)
    trio(inputs.head(128))
    for repeat in range(3):
        for key in names[repeat:] + names[:repeat]:
            start = perf_counter()
            answers = methods[key](inputs)
            times[key].append(perf_counter() - start)
            if repeat == 0:
                result = evaluate_run(val, answers, output / key, threshold=threshold)
                print(f"{key} Macro-F1 {result.macro_f1:.5f}", flush=True)
                if key == "cascade":
                    routed = answers["routed"].sum()
                    answers.select("chat_id", "routed").write_csv(output / "routing.csv")

    return {
        "routed": routed,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "seconds": times,
        "median_seconds": {key: median(runs) for key, runs in times.items()},
    }


def compare_cascade(root: Path) -> None:
    """Фиксирует правило на train и переносит его на три модели, обученные на всём train."""
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    previous = root / "artifacts/03_modernbert"
    training = json.loads((previous / "training.json").read_text(encoding="utf-8"))
    if training["epochs"] != EPOCHS:
        raise ValueError("Для сравнения нужно одинаковое число эпох во всех запусках")

    train = training_data(root)
    rule, report = _calibration(root, train, training["threshold"])
    print(f"Выбрано правило {rule}", flush=True)

    main = SpanExtractor(previous / "model")
    models = [main, *(replica(root, train, seed, full=True) for seed in SEEDS)]
    cascade = Cascade(models, training["threshold"])
    val = load_dialogues(root / "data/val.csv")
    report.update(_benchmark(cascade, rule, val, output))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare_cascade(Path.cwd())
