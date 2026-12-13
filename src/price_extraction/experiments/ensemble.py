import json
from pathlib import Path
from statistics import median
from time import perf_counter

import polars as pl
import torch

from price_extraction.data import N_FOLDS, load_dialogues
from price_extraction.experiments.cross_validation import evaluate_folds, fold_model
from price_extraction.metrics import evaluate_run
from price_extraction.span.model import SpanExtractor, score_windows, select_prices
from price_extraction.span.windows import build_windows


def _measure(
    models: list[SpanExtractor], inputs: pl.DataFrame, threshold: float
) -> tuple[pl.DataFrame, pl.DataFrame, float]:
    """Замер от токенизации до готовых ответов, без чтения весов и записи CSV."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = perf_counter()
    windows = build_windows(inputs, models[0].tokenizer)
    scores = score_windows(models, windows)
    answers = select_prices(scores, threshold)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return scores, answers, perf_counter() - start


def compare_ensembles(root: Path) -> None:
    """Сравнивает заранее заданные группы моделей с единым порогом из OOF."""
    output = root / "artifacts/04_ensemble"
    oof_f1, threshold = evaluate_folds(root)
    print(f"OOF Macro-F1 {oof_f1:.5f}, порог для val {threshold}", flush=True)

    val = load_dialogues(root / "data/val.csv")
    inputs = val.drop("target")
    full = SpanExtractor(root / "artifacts/03_modernbert/model")
    folds = [SpanExtractor(fold_model(root, i)) for i in range(N_FOLDS)]
    vocab = full.tokenizer.get_vocab()
    if any(model.tokenizer.get_vocab() != vocab for model in folds):
        raise ValueError("Для усреднения логитов нужен общий токенизатор")

    groups = {"full": [full], "fold_0": [folds[0]]}
    for size in (2, 3, N_FOLDS):
        groups[f"mean_{size}"] = folds[:size]

    # Прогреваем GPU и меняем порядок замеров, чтобы один метод не шёл всегда первым.
    _measure([full, *folds], inputs.head(128), threshold)
    times = {key: [] for key in groups}
    names = list(groups)
    for repeat in range(3):
        for key in names[repeat:] + names[:repeat]:
            scores, answers, seconds = _measure(groups[key], inputs, threshold)
            times[key].append(seconds)
            if repeat == 0:
                result = evaluate_run(val, answers, output / key, threshold=threshold)
                scores.write_csv(output / key / "val_scores.csv")
                print(f"{key} Macro-F1 {result.macro_f1:.5f}", flush=True)

    for i, model in enumerate(folds[1:], 1):
        answers = model.predict(inputs, threshold)
        evaluate_run(val, answers, output / f"fold_{i}", threshold=threshold)

    report = {
        "oof_macro_f1": oof_f1,
        "threshold": threshold,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "seconds": times,
        "median_seconds": {key: median(runs) for key, runs in times.items()},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare_ensembles(Path.cwd())
