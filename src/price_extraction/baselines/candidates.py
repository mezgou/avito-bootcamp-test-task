import re
from collections.abc import Iterator

import polars as pl

_SMALL = (
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать "
    "тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"
)
_TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто"
_HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот"

_NUMBERS = {
    **{word: n for n, word in enumerate(_SMALL.split())},
    **{word: n * 10 for n, word in enumerate(_TENS.split(), 2)},
    **{word: n * 100 for n, word in enumerate(_HUNDREDS.split(), 1)},
    "одна": 1,
    "одну": 1,
    "две": 2,
    "полтора": 1.5,
    "полторы": 1.5,
    "полтинник": 50,
    "сотку": 100,
    "сотню": 100,
    "сотня": 100,
    "полмиллиона": 500_000,
}
_SCALES = {
    **dict.fromkeys(["сотни", "сотен"], 100),
    **dict.fromkeys(
        ["тысяч", "тысяча", "тысячи", "тысячу", "тыщ", "тыща", "тыщи", "тыщу", "косарь"], 1_000
    ),
    **dict.fromkeys(["миллион", "миллиона", "миллионов", "лям", "ляма", "лямов"], 1_000_000),
}

_SPACE = r"[ \u00a0\u202f]"
_DIGITS = rf"(?<!\d)\d+(?:(?:{_SPACE}+|[.,'’])\d{{3}})*(?:[.,]\d+)?(?!\d)"
_WORD = "(?:" + "|".join(sorted(_NUMBERS | _SCALES, key=len, reverse=True)) + ")"
_WORDS = rf"(?<!\w){_WORD}(?:{_SPACE}+{_WORD})*(?!\w)"
_MILLION = r"миллион(?:а|ов)?|млн\.?|мил|мл|лям(?:а|ов)?|м"
_THOUSAND = rf"тысяч[аиу]?|тыщ[аиу]?|тыс\.?|т(?:\.?{_SPACE}*р)?\.?|[кk]|штук[аи]?"
_CURRENCY = r"руб(?:лей|ля|ль|\.)?|[рp]\.?|[₽$€]"


def _price_pattern(value: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:[₽$€]{_SPACE}*)?(?P<value>{value})"
        rf"(?:{_SPACE}*(?:(?P<million>{_MILLION})|(?P<thousand>{_THOUSAND}))(?![а-яёa-z]))?"
        rf"(?:{_SPACE}*(?P<currency>{_CURRENCY})(?![а-яёa-z]))?",
        re.IGNORECASE,
    )


_PRICE = _price_pattern(rf"{_DIGITS}|{_WORDS}")
_NUMERIC_PRICE = _price_pattern(_DIGITS)


def _parse_digits(value: str) -> float:
    value = re.sub(r"[\s'’]", "", value).replace(",", ".")
    if re.fullmatch(r"\d+(?:\.\d{3})+", value):
        return float(value.replace(".", ""))

    if value.count(".") > 1:
        integer, _, fraction = value.rpartition(".")
        value = integer.replace(".", "") + "." + fraction

    return float(value)


def _parse_words(value: str) -> float:
    total = group = 0
    for word in value.lower().split():
        if word in _NUMBERS:
            group += _NUMBERS[word]
        elif _SCALES[word] == 100:
            group = (group or 1) * 100
        else:
            total += (group or 1) * _SCALES[word]
            group = 0

    return total + group


def _spans(text: str, pattern: re.Pattern[str]) -> Iterator[tuple[int, int, float]]:
    for match in pattern.finditer(text):
        value = match["value"]
        amount = _parse_digits(value) if value[0].isdigit() else _parse_words(value)
        start, end = match.span("value")
        yield start, end, amount

        if match.start() < start:
            start = match.start()
            yield start, end, amount

        # У одной суммы могут быть разные границы, например «12», «12 тыс.» и «12 тыс. ₽».
        for suffix, factor in (("million", 1_000_000), ("thousand", 1_000), ("currency", 1)):
            if not match[suffix]:
                continue

            amount *= factor
            end = match.end(suffix)
            if text[end - 1] == ".":
                yield start, end - 1, amount
            yield start, end, amount


def extract_candidates(dialogues: pl.DataFrame, *, include_words: bool = True) -> pl.DataFrame:
    """Находит суммы покупателя с границами [start, end) внутри реплики.

    При include_words=False оставляет записи с цифрами, включая «12 тысяч» и «12к».
    """
    if dialogues["chat_id"].n_unique() != dialogues.height:
        raise ValueError("Для поиска кандидатов нужен уникальный chat_id")

    pattern = _PRICE if include_words else _NUMERIC_PRICE
    rows = []
    for chat_id, messages in dialogues.select("chat_id", "payload").iter_rows():
        for index, message in enumerate(messages):
            if not message["is_buyer"]:
                continue

            text = message["text"]
            for start, end, amount in _spans(text, pattern):
                rows.append((chat_id, index, start, end, text[start:end], amount))

    return pl.DataFrame(
        rows,
        schema={
            "chat_id": pl.String,
            "message_index": pl.UInt32,
            "start": pl.UInt32,
            "end": pl.UInt32,
            "text": pl.String,
            "amount": pl.Float64,
        },
        orient="row",
    )
