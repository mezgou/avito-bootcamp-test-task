import json
from pathlib import Path
from statistics import median
from time import perf_counter

import polars as pl
import torch

from price_extraction.data import load_dialogues
from price_extraction.experiments.cascade import SEEDS, Cascade
from price_extraction.experiments.confidence import RoutingRule
from price_extraction.experiments.selector import AnswerSelector
from price_extraction.experiments.verifier import fit_verifier
from price_extraction.span.model import SpanExtractor
from price_extraction.span.windows import build_windows


def benchmark(root: Path) -> None:
    """Запускает финалистов в одном процессе и сверяет ответы с результатами экспериментов."""
    base = root / "artifacts"
    previous = base / "05_confidence"
    report = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    rule = RoutingRule(**report["rule"])
    inputs = load_dialogues(root / "data/val.csv").drop("target")
    main = SpanExtractor(base / "03_modernbert/model")
    models = [main, *(SpanExtractor(previous / f"full/seed_{seed}") for seed in SEEDS)]
    cascade = Cascade(models, report["threshold"])

    strings = dict.fromkeys(("chat_id", "single", "trio", "target"), pl.String)
    oof = pl.read_csv(base / "07_selector/oof.csv", schema_overrides=strings)
    selector = AnswerSelector().fit(oof)
    verifier = fit_verifier(root, inputs)

    def select(data: pl.DataFrame) -> pl.DataFrame:
        rows = cascade.score(data, rule)
        return selector.predict(rows.join(data.select("chat_id", "vertical"), on="chat_id"))

    def verify(data: pl.DataFrame) -> pl.DataFrame:
        scores = main.score(build_windows(data, main.tokenizer))
        return verifier.predict(scores.join(data.select("chat_id", "vertical"), on="chat_id"))

    methods = {
        "03_modernbert": lambda data: main.predict(data, cascade.threshold),
        "05_confidence/cascade": lambda data: cascade.predict(data, rule),
        "07_selector": select,
        "08_verifier": verify,
    }
    times = {key: [] for key in methods}
    for predict in methods.values():
        predict(inputs.head(128))

    names = list(methods)
    for repeat in range(len(names)):
        for key in names[repeat:] + names[:repeat]:
            start = perf_counter()
            answers = methods[key](inputs)
            times[key].append(perf_counter() - start)
            expected = pl.read_csv(base / key / "val.csv", infer_schema=False)
            actual = answers.select("chat_id", "target_price")
            if not actual.sort("chat_id").equals(expected.sort("chat_id")):
                raise ValueError(f"Ответы {key} отличаются от сохранённых")
        print(f"Завершён круг {repeat + 1} из {len(names)}", flush=True)

    output = base / "10_final"
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "seconds": times,
        "median_seconds": {key: median(runs) for key, runs in times.items()},
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    benchmark(Path.cwd())
