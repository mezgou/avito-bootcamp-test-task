from bisect import bisect_right
from dataclasses import dataclass
from itertools import batched
from math import inf

import polars as pl
from transformers import PreTrainedTokenizerFast

from price_extraction.data import NO_PRICE, VERTICALS

MARKERS = ["[BUYER]", "[SELLER]", *(f"[{name.upper()}]" for name in VERTICALS)]
type Span = tuple[int, int]


@dataclass(slots=True)
class SpanRanking:
    """Два лучших результата с разным текстом во всех окнах одного диалога."""

    text: str = NO_PRICE
    margin: float = -inf
    second: float = -inf

    def add(self, text: str, score: float) -> None:
        if score > self.margin:
            if text != self.text:
                self.second = self.margin
            self.text, self.margin = text, score
        elif text != self.text and score > self.second:
            self.second = score

    @property
    def gap(self) -> float:
        return self.margin - self.second if self.second > -inf else inf


@dataclass(slots=True, eq=False)
class Window:
    chat_id: str
    text: str
    ids: list[int]
    offsets: list[Span]
    turns: list[int]
    answers: list[Span]

    def rank_spans(self, starts: list[float], ends: list[float], ranking: SpanRanking) -> None:
        """Для каждого конца достаточно двух лучших разных начал в той же реплике."""
        first, second = 0, None
        for right, turn in enumerate(self.turns):
            if turn < 0:
                continue
            if self.turns[first] != turn:
                first, second = right, None
            elif self.offsets[right][0] == self.offsets[first][0]:
                if starts[right] > starts[first]:
                    first = right
            elif starts[right] > starts[first]:
                first, second = right, first
            elif second is None or starts[right] > starts[second]:
                second = right

            for left in (first, second):
                if left is None:
                    continue
                score = starts[left] + ends[right] - starts[0] - ends[0]
                if score > ranking.second:
                    text = self.text[self.offsets[left][0] : self.offsets[right][1]]
                    ranking.add(text, score)


def _dialogue(vertical: str, payload: list[dict]) -> tuple[str, list[Span]]:
    parts = [f"[{vertical.upper()}]"]
    position = len(parts[0])
    buyers = []
    for message in payload:
        marker = "\n[BUYER] " if message["is_buyer"] else "\n[SELLER] "
        text = message["text"]
        parts.extend((marker, text))
        start = position + len(marker)
        position = start + len(text)
        if message["is_buyer"]:
            buyers.append((start, position))

    return "".join(parts), buyers


def _align(
    text: str, buyers: list[Span], offsets: list[Span], target: str | None
) -> tuple[list[int], list[Span]]:
    """Привязывает токены к репликам. Позиция 0 соответствует [CLS] и ответу NONE."""
    turns = [-1] * len(offsets)
    ends = [end for _, end in buyers]
    first, last = {}, {}
    for i, (start, end) in enumerate(offsets):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1

        turn = bisect_right(ends, start)
        if turn == len(buyers) or not (buyers[turn][0] <= start < end <= ends[turn]):
            continue

        offsets[i] = start, end
        turns[i] = turn
        first.setdefault(start, i)
        last[end] = i

    if target is None or target == NO_PRICE:
        return turns, [(0, 0)] if target == NO_PRICE else []

    answers = []
    for start, left in first.items():
        end = start + len(target)
        right = last.get(end)
        if right is None or turns[left] != turns[right] or not text.startswith(target, start):
            continue
        if target[0].isdigit() and start > 0 and text[start - 1].isdigit():
            continue
        if target[-1].isdigit() and end < len(text) and text[end].isdigit():
            continue
        answers.append((left, right))

    return turns, answers


def build_windows(
    dialogues: pl.DataFrame, tokenizer: PreTrainedTokenizerFast, *, training: bool = False
) -> list[Window]:
    """Делит диалоги на перекрывающиеся окна с координатами в исходном тексте."""
    windows = []
    columns = ["chat_id", "vertical", "payload"]
    if training:
        columns.append("target")

    for rows in batched(dialogues.select(columns).iter_rows(named=True), 256):
        chats = [_dialogue(row["vertical"], row["payload"]) for row in rows]
        encoded = tokenizer(
            [text for text, _ in chats],
            max_length=512,
            stride=128,
            truncation=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        for i, source in enumerate(encoded["overflow_to_sample_mapping"]):
            ids = encoded["input_ids"][i]
            if ids[0] != tokenizer.cls_token_id:
                raise ValueError("Ожидался [CLS] в начале окна")

            text, buyers = chats[source]
            offsets = encoded["offset_mapping"][i]
            turns, answers = _align(text, buyers, offsets, rows[source].get("target"))

            # Окно положительного диалога без точного фрагмента не размечаем как NONE.
            if training and not answers:
                continue
            windows.append(Window(rows[source]["chat_id"], text, ids, offsets, turns, answers))

    return windows
