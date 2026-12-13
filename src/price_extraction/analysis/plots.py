import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

from price_extraction.data import VERTICALS
from price_extraction.metrics import EvaluationResult


def plot_candidate_results(result: EvaluationResult, analysis: pl.DataFrame) -> None:
    """Сопоставляет F1 и причины ошибок в одном порядке категорий."""
    causes = ["false_positive", "wrong_choice", "missing"]
    errors = analysis.select(pl.col("vertical").cast(pl.String), *causes)
    rows = result.by_vertical.join(errors, on="vertical", how="left", maintain_order="left")

    _, (scores, counts) = plt.subplots(1, 2, figsize=(9, 3.1), dpi=120, layout="constrained")
    centers = [i + 0.5 for i in range(rows.height)]
    bars = scores.barh(centers, rows["f1"], height=0.56, color="#007ABA")
    scores.bar_label(bars, labels=[f"{x:.3f}".replace(".", ",") for x in rows["f1"]], padding=5)
    scores.set(xticks=[], xlim=(0, 1.16), ylim=(rows.height, 0))
    scores.set_yticks(centers, rows["vertical"].to_list())
    sns.despine(ax=scores, left=True, bottom=True)

    sns.heatmap(
        rows.select(causes).fill_null(0).to_numpy(),
        ax=counts,
        cmap=sns.light_palette("#A995EE", as_cmap=True),
        vmin=0,
        annot=True,
        annot_kws={"color": "#182E49", "fontsize": 11},
        fmt="d",
        cbar=False,
        linewidths=3,
        yticklabels=False,
        xticklabels=["Лишняя\nцена", "Ошибка\nвыбора", "Цена не\nнайдена"],
    )

    for ax, title in ((scores, "F1 по категориям"), (counts, "Ошибки в диалогах")):
        ax.set_title(title, loc="left", color="#182E49", fontweight="bold", pad=12)
        ax.tick_params(length=0, colors="#182E49", rotation=0, labelsize=10, pad=7)

    plt.show()


def plot_f1_comparison(results: dict[str, EvaluationResult]) -> None:
    """Сравнивает методы в порядке, заданном в словаре результатов."""
    if not results:
        raise ValueError("Для сравнения нужен хотя бы один результат")

    count = len(results)
    _, ax = plt.subplots(figsize=(max(9, 3.4 * count), 4.2), dpi=120, layout="constrained")
    labels = [*VERTICALS, "Macro-F1"]
    x = range(len(labels))
    ax.axvspan(x[-1] - 0.5, x[-1] + 0.5, color="#EFF6FB")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EE", linewidth=0.8)

    colors = ["#998BC0", "#007ABA", "#159579", "#D58930"]
    if count > len(colors):
        colors = sns.color_palette("husl", n_colors=count)
    step = 0.76 / count
    for index, (name, result) in enumerate(results.items()):
        offset = (index - (count - 1) / 2) * step
        scores = dict(result.by_vertical.select("vertical", "f1").iter_rows())
        values = [scores[vertical] for vertical in VERTICALS] + [result.macro_f1]
        bars = ax.bar(
            [i + offset for i in x], values, width=step * 0.88, color=colors[index], label=name
        )
        numbers = [f"{value:.3f}".replace(".", ",") for value in values]
        texts = ax.bar_label(bars, labels=numbers, padding=4, color="#182E49")
        texts[-1].set_fontweight("bold")

    ax.set(xlim=(-0.5, x[-1] + 0.5), ylim=(0, 1.05))
    ax.set_xticks(x, labels)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_yticks([i / 5 for i in range(6)])
    ax.get_ygridlines()[-1].set_visible(False)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}".replace(".", ","))
    ax.tick_params(length=0, colors="#182E49", pad=7)
    ax.set_title("F1 на валидации", loc="left", fontweight="bold", color="#182E49", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=count, handlelength=1.2)
    sns.despine(ax=ax, left=True, bottom=True)
    plt.show()


def plot_ensemble_results(summary: pl.DataFrame) -> None:
    """Сопоставляет время прогноза и число изменившихся ошибок на тех же диалогах."""
    _, (speed, errors) = plt.subplots(1, 2, figsize=(9, 3.7), dpi=120, layout="constrained")
    y = range(summary.height)
    bars = speed.barh(y, summary["Время, с"], height=0.52, color="#007ABA")
    times = [f"{value:.2f}".replace(".", ",") for value in summary["Время, с"]]
    speed.bar_label(bars, labels=times, padding=5, color="#182E49")
    speed.set_yticks(y, summary["Модель"].to_list())
    speed.set_title("Время на val, с", loc="left", fontweight="bold", color="#182E49", pad=12)

    for column, color, offset in (
        ("Исправлено", "#159579", -0.17),
        ("Новых ошибок", "#D58930", 0.17),
    ):
        positions = [i + offset for i in y[1:]]
        bars = errors.barh(positions, summary[column][1:], height=0.29, color=color, label=column)
        errors.bar_label(bars, padding=5, color="#182E49")

    errors.text(0, 0, "Точка сравнения", va="center", color="#52677D")
    errors.set_yticks([])
    errors.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, handlelength=1)
    for ax in (speed, errors):
        ax.set(xticks=[], ylim=(summary.height - 0.5, -0.5))
        ax.margins(x=0.22)
        ax.tick_params(length=0, colors="#182E49", pad=8)
        ax.axhline(0.5, color="#E5EBF1", linewidth=1)
        sns.despine(ax=ax, left=True, bottom=True)
    plt.show()


def plot_confidence(trials: pl.DataFrame, baseline_f1: float) -> None:
    """Показывает, как часто правило находит ошибку и меняет ли её перепроверка качество."""
    names = {"distance": "До порога NONE", "gap": "Отрыв фрагмента", "combined": "Оба сигнала"}
    budgets = sorted(trials["budget"].unique())
    signals = trials["signal"].unique(maintain_order=True)
    labels = [names[key] for key in signals]
    columns = [str(value) for value in budgets]
    counts = trials.pivot(on="budget", index="signal", values="routed_errors").select(columns)
    scores = trials.pivot(on="budget", index="signal", values="macro_f1").select(columns)
    delta = scores.to_numpy() - baseline_f1
    annotations = [[f"{x:+.5f}".replace(".", ",") for x in row] for row in delta]

    _, axes = plt.subplots(
        1, 2, figsize=(9.2, 2.8), dpi=120, layout="constrained", gridspec_kw={"wspace": 0.06}
    )
    total = trials["errors"][0]
    limit = abs(delta).max() or 1
    blue = sns.light_palette("#79B3E1", as_cmap=True)
    for ax, values, numbers, title, colors, low, high in (
        (axes[0], counts.to_numpy(), True, f"Найдено ошибок из {total}", blue, 0, total),
        (axes[1], delta, annotations, "Изменение Macro-F1", "BrBG", -limit, limit),
    ):
        sns.heatmap(
            values,
            ax=ax,
            annot=numbers,
            fmt="",
            cmap=colors,
            vmin=low,
            vmax=high,
            linewidths=3,
            cbar=False,
            xticklabels=[f"{b}%" for b in budgets],
            yticklabels=labels if ax is axes[0] else False,
        )
        ax.tick_params(length=0, colors="#182E49", rotation=0, pad=6)
        ax.set_title(title, loc="left", fontweight="bold", color="#182E49", pad=12)

    plt.show()


def plot_f1_gain(reference: dict[str, float], result: dict[str, float], *, title: str) -> None:
    """Показывает изменение F1 в каждой категории на одной шкале."""
    gain = {name: result[name] - reference[name] for name in VERTICALS}
    labels = sorted(gain, key=gain.get, reverse=True)
    values = [gain[name] for name in labels]

    _, ax = plt.subplots(figsize=(8, 2.8), dpi=120, layout="constrained")
    colors = ["#087C68" if value >= 0 else "#BA5729" for value in values]
    bars = ax.barh(labels, values, height=0.56, color=colors)
    numbers = [f"{value:+.3f}".replace(".", ",") for value in values]
    ax.bar_label(bars, labels=numbers, padding=6, color="#182E49")

    ax.set_title(title, loc="left", fontweight="bold", color="#182E49", pad=12)
    ax.set(xticks=[], ylim=(len(labels) - 0.5, -0.5))
    ax.margins(x=0.16)
    ax.tick_params(length=0, pad=8, colors="#182E49")
    sns.despine(ax=ax, left=True, bottom=True)
    plt.show()


def plot_experiments(scores: dict[str, float], selected: str) -> None:
    """Сравнивает все этапы на общей шкале и выделяет выбранную модель."""
    _, ax = plt.subplots(figsize=(9, 0.5 * len(scores) + 0.8), dpi=120, layout="constrained")
    positions = range(len(scores))
    colors = ["#087C68" if name == selected else "#80BADD" for name in scores]
    bars = ax.barh(positions, list(scores.values()), height=0.56, color=colors)
    labels = [f"{value:.5f}".replace(".", ",") for value in scores.values()]
    values = ax.bar_label(bars, labels=labels, padding=6, color="#182E49")
    ax.set_yticks(positions, list(scores))
    index = list(scores).index(selected)
    for label in (ax.get_yticklabels()[index], values[index]):
        label.set_fontweight("bold")
        label.set_color("#087C68")
    ax.set(xlim=(0, 1.08), xticks=[], ylim=(len(scores) - 0.5, -0.5))
    ax.tick_params(length=0, pad=8)
    ax.set_title("Macro-F1 на val", loc="left", fontweight="bold", color="#182E49", pad=10)
    sns.despine(ax=ax, left=True, bottom=True)
    plt.show()
