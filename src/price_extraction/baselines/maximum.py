import polars as pl

from price_extraction.data import NO_PRICE


def predict_max(dialogues: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """При равных суммах выбирает более длинную запись, затем более позднее упоминание."""
    best = candidates.group_by("chat_id").agg(
        pl.col("text")
        .sort_by("amount", pl.col("text").str.len_chars(), "message_index", "start")
        .last()
        .alias("target_price")
    )

    return (
        dialogues.select("chat_id")
        .join(best, on="chat_id", how="left", maintain_order="left")
        .with_columns(pl.col("target_price").fill_null(NO_PRICE))
    )
