import math
import random
from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path

import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from price_extraction.data import NO_PRICE
from price_extraction.span.windows import MARKERS, SpanRanking, Window, build_windows

MODEL = "deepvk/RuModernBERT-base"
REVISION = "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f"
SEED = 1348


def _batches(
    windows: list[Window], size: int, rng: random.Random | None = None
) -> list[tuple[Window, ...]]:
    """Группирует окна по длине, чтобы сократить количество токенов заполнения."""
    ordered = windows.copy()
    if rng:
        rng.shuffle(ordered)
    ordered.sort(key=lambda w: len(w.ids))
    groups = list(batched(ordered, size))
    if rng:
        rng.shuffle(groups)
    return groups


def _span_loss(start: torch.Tensor, end: torch.Tensor, batch: tuple[Window, ...]) -> torch.Tensor:
    """Суммирует вероятности всех правильных пар границ, включая повторения цены."""
    pairs = pad_sequence(
        [torch.tensor(w.answers) for w in batch], batch_first=True, padding_value=-1
    ).to(start.device)
    left, right = pairs.clamp_min(0).unbind(-1)
    scores = start.log_softmax(1).gather(1, left) + end.log_softmax(1).gather(1, right)
    scores = scores.masked_fill(pairs[:, :, 0] < 0, -torch.inf)
    return -scores.logsumexp(1).mean() / 2


def select_prices(scores: pl.DataFrame, threshold: float) -> pl.DataFrame:
    price = pl.when(pl.col("margin") >= threshold).then("text").otherwise(pl.lit(NO_PRICE))
    return scores.select("chat_id", target_price=price)


class SpanExtractor:
    """Ищет границы цены в репликах покупателя с учётом всего диалога."""

    def __init__(self, source: str | Path = MODEL, *, seed: int = SEED) -> None:
        self.seed = seed
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        revision = REVISION if source == MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
        self.tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})

        model = AutoModelForQuestionAnswering.from_pretrained(
            source, revision=revision, reference_compile=False, attn_implementation="sdpa"
        )
        model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        self.model = model.to(self.device)

    def _forward(self, batch: tuple[Window, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        length = math.ceil(max(len(w.ids) for w in batch) / 8) * 8
        pad = self.tokenizer.pad_token_id
        ids = [w.ids + [pad] * (length - len(w.ids)) for w in batch]
        tokens = torch.tensor(ids, device=self.device)
        turns = torch.tensor(
            [w.turns + [-1] * (length - len(w.ids)) for w in batch], device=self.device
        )
        allowed = turns >= 0
        allowed[:, 0] = True

        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            output = self.model(input_ids=tokens, attention_mask=tokens.ne(pad))
        start = output.start_logits.float().masked_fill(~allowed, -torch.inf)
        end = output.end_logits.float().masked_fill(~allowed, -torch.inf)
        return start, end

    def fit(
        self,
        windows: list[Window],
        epochs: int,
        batch_size: int = 20,
        *,
        max_tokens: int | None = None,
    ) -> Iterator[float]:
        """После каждой эпохи возвращает среднюю ошибку для проверки на отложенной части."""
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=2.2e-5, weight_decay=0.01, fused=self.device.type == "cuda"
        )
        steps = math.ceil(len(windows) / (batch_size * 2)) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, round(steps * 0.08), steps)

        for epoch in range(epochs):
            self.model.train()
            batches = _batches(windows, batch_size, random.Random(self.seed + epoch))
            total = torch.zeros((), device=self.device)

            for step, group in enumerate(batched(batches, 2), 1):
                optimizer.zero_grad(set_to_none=True)
                for batch in group:
                    # Длинный батч делим по памяти, сохраняя вклад каждого окна в шаг.
                    length = math.ceil(len(batch[-1].ids) / 8) * 8
                    size = max(1, max_tokens // length) if max_tokens else len(batch)
                    for part in batched(batch, size):
                        loss = _span_loss(*self._forward(part), part)
                        total += loss.detach() * len(part)
                        (loss * (len(part) / len(batch) / len(group))).backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if step % 100 == 0:
                    print(f"Эпоха {epoch + 1}, шаг {step}/{steps // epochs}", flush=True)

            yield total.item() / len(windows)

    def score(self, windows: list[Window]) -> pl.DataFrame:
        return score_windows([self], windows)

    def predict(self, dialogues: pl.DataFrame, threshold: float) -> pl.DataFrame:
        windows = build_windows(dialogues, self.tokenizer)
        return select_prices(self.score(windows), threshold)

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


type Logits = dict[Window, torch.Tensor]


@torch.inference_mode()
def token_logits(
    models: Sequence[SpanExtractor], windows: list[Window], *, first_pass: Logits | None = None
) -> Logits:
    """Усредняет оценки границ. В каскаде переиспользует первый проход для выбранных окон."""
    if not models:
        raise ValueError("Нужна хотя бы одна модель")
    for extractor in models:
        extractor.model.eval()

    result = {}
    for batch in _batches(windows, 28):
        starts, ends = models[0]._forward(batch)
        if first_pass is not None:
            cached = pad_sequence([first_pass[w] for w in batch], batch_first=True).to(
                starts.device
            )
            length = cached.size(1)
            starts[:, :length] += cached[:, :, 0]
            ends[:, :length] += cached[:, :, 1]

        for model in models[1:]:
            left, right = model._forward(batch)
            starts += left
            ends += right

        scores = torch.stack((starts, ends), dim=2) / (len(models) + int(first_pass is not None))
        for window, pair in zip(batch, scores.cpu(), strict=True):
            result[window] = pair[: len(window.ids)]
    return result


def decode(windows: list[Window], logits: Logits) -> pl.DataFrame:
    """Выбирает лучший фрагмент и измеряет его отрыв от другого варианта ответа."""
    best = {w.chat_id: SpanRanking() for w in windows}
    for window, scores in logits.items():
        start, end = scores.T.tolist()
        window.rank_spans(start, end, best[window.chat_id])

    return pl.DataFrame(
        [(key, item.text, item.margin, item.gap) for key, item in best.items()],
        schema={"chat_id": pl.String, "text": pl.String, "margin": pl.Float64, "gap": pl.Float64},
        orient="row",
    )


def score_windows(models: Sequence[SpanExtractor], windows: list[Window]) -> pl.DataFrame:
    """Усредняет логиты моделей с общим токенизатором до выбора границ и лучшего окна."""
    return decode(windows, token_logits(models, windows)).drop("gap")
