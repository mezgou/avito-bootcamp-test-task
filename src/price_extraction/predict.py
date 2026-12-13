import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from price_extraction.data import NO_PRICE, load_dialogues
from price_extraction.span.model import SpanExtractor, select_prices
from price_extraction.span.windows import build_windows


def validate_answer(test: pl.DataFrame, answers: pl.DataFrame) -> None:
    """Проверяет схему, соответствие ID и дословное присутствие цены в реплике покупателя."""
    if answers.columns != ["chat_id", "target_price"] or answers.dtypes != [pl.String, pl.String]:
        raise ValueError("Ожидаются два строковых столбца chat_id и target_price")

    ids = answers["chat_id"]
    if ids.has_nulls() or ids.n_unique() != len(test) or not ids.equals(test["chat_id"]):
        raise ValueError("Нужен один ответ на каждый chat_id в порядке test.csv")

    for messages, price in zip(test["payload"], answers["target_price"], strict=True):
        if price == NO_PRICE:
            continue
        if not price or not price.strip() or price.strip() != price:
            raise ValueError("Пустая цена или пробелы по краям")
        if not any(msg["is_buyer"] and price in msg["text"] for msg in messages):
            raise ValueError("Цена не встречается в репликах покупателя")


def generate_answer(root: Path, *, from_scores: bool = False) -> None:
    source = root / "data/test.csv"
    test = load_dialogues(source).drop("target")
    directory = root / "artifacts/03_modernbert"
    weights = directory / "model"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = directory / f"test_scores_{digest}.csv"

    if from_scores:
        scores = pl.read_csv(cache, schema_overrides={"chat_id": pl.String, "text": pl.String})
    else:
        if not (weights / "model.safetensors").exists():
            from price_extraction.span.training import run_experiment

            run_experiment(root)
        model = SpanExtractor(weights)
        scores = model.score(build_windows(test, model.tokenizer))
        scores.write_csv(cache)

    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    answers = select_prices(scores, training["threshold"])
    validate_answer(test, answers)
    path = root / "answer.csv"
    answers.write_csv(path)
    saved = pl.read_csv(path, infer_schema=False)
    if not saved.equals(answers):
        raise ValueError("При записи CSV изменились идентификаторы или ответы")
    print(f"{path.name} ({len(saved)} rows) OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка answer.csv для тестовых диалогов")
    parser.add_argument(
        "--from-scores", action="store_true", help="Использовать сохранённые оценки"
    )
    generate_answer(Path.cwd(), from_scores=parser.parse_args().from_scores)
