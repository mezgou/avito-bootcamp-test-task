from pathlib import Path

import polars as pl

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"
N_FOLDS = 5
PAYLOAD_DTYPE = pl.List(pl.Struct({"side": pl.Boolean, "text": pl.String}))


def fold_id() -> pl.Expr:
    """Сохраняет одинаковые диалоги в одном фолде для всех экспериментов."""
    return pl.col("payload").hash(seed=42) % N_FOLDS


def _parse_payload() -> pl.Expr:
    messages = pl.col("payload").str.json_decode(PAYLOAD_DTYPE)
    message = pl.element().struct

    return messages.list.eval(
        pl.struct(is_buyer=~message.field("side"), text=message.field("text"))
    )


def load_dialogues(path: str | Path) -> pl.DataFrame:
    """Читает диалоги в исходном порядке, сохраняя дубликаты и текст реплик.

    В target значение null означает отсутствие разметки, строка NONE — отсутствие цены.
    """
    rows = pl.read_csv(path, infer_schema=False)
    target = pl.col("target") if "target" in rows else pl.lit(None, dtype=pl.String)

    return rows.select(
        "chat_id",
        pl.col("vertical").cast(pl.Enum(VERTICALS)),
        payload=_parse_payload(),
        target=target,
    )


def clean_train(train: pl.DataFrame, *, validation: pl.DataFrame | None = None) -> pl.DataFrame:
    """Удаляет дубли и конфликтующие ID. Если передана validation, исключает общие диалоги."""
    if train["target"].has_nulls():
        raise ValueError("Для обучения нужны размеченные диалоги")

    unique_rows = train.unique(
        subset=["chat_id", "vertical", "payload", "target"], keep="first", maintain_order=True
    )
    # После удаления точных дублей повторный ID означает конфликт версий.
    clean = unique_rows.filter(pl.col("chat_id").is_unique())

    if validation is None:
        return clean

    return clean.join(validation.select("payload"), on="payload", how="anti", maintain_order="left")


def training_data(root: Path) -> pl.DataFrame:
    val = load_dialogues(root / "data/val.csv").drop("target")
    return clean_train(load_dialogues(root / "data/train.csv"), validation=val)
