from collections.abc import Mapping

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..core.config import DISTANT_SERVERS, Model, Variable

CLIENT_COLORS = ("tab:blue", "tab:red")
NEARBY_COLOR, DISTANT_COLOR = "tab:green", "tab:purple"
PRIMARY_TEXT_COLOR = "black"
SECONDARY_TEXT_COLOR = "dimgray"
MODEL_COLOR = PRIMARY_TEXT_COLOR
REFERENCE_COLOR = "darkgray"
HEATMAP_CMAP = "YlGnBu"

# Histograms show the central 99% of each sample: a handful of extreme tests
# would otherwise squeeze the bulk of the distribution into one or two bins.
# The number of observations left out is written on the panel.
DISPLAY_QUANTILES = (0.005, 0.995)
HISTOGRAM_BINS = 50


class DecimalCommaFormatter(ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", "{,}")


def apply_style() -> None:
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": SECONDARY_TEXT_COLOR,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "axes.formatter.use_mathtext": True,
            "mathtext.default": "regular",
        }
    )


def _use_decimal_comma(ax: Axes) -> None:
    for axis in (ax.xaxis, ax.yaxis):
        if isinstance(axis.get_major_formatter(), ticker.ScalarFormatter):
            axis.set_major_formatter(DecimalCommaFormatter())


def _finish(fig: Figure) -> Figure:
    for ax in fig.axes:
        _use_decimal_comma(ax)
    fig.tight_layout()
    return fig


def _histogram(ax: Axes, values: np.ndarray, color: str, density: bool, integer: bool = False) -> np.ndarray:
    low, high = np.quantile(values, DISPLAY_QUANTILES)
    if integer:
        low, high = np.floor(low), np.ceil(high)
        # Each bar represents the empirical probability of one packet count.
        edges = np.arange(low, high + 2) - 0.5
    else:
        edges = np.linspace(low, high, HISTOGRAM_BINS + 1)

    inside = values[(values >= edges[0]) & (values <= edges[-1])]
    weights = np.full(len(inside), 1 / (len(values) * np.diff(edges)[0]) if density else 1.0)
    ax.hist(
        inside,
        bins=edges,
        weights=weights,
        color=color,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.1 if integer else 0.3,
    )

    left_out = len(values) - len(inside)
    if left_out:
        ax.text(
            0.98,
            0.95,
            f"{left_out} obs. fora do eixo",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color=SECONDARY_TEXT_COLOR,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1},
        )
    return edges


# Exploratory analysis


def median_heatmaps(medians: Mapping[Variable, pd.DataFrame]) -> Figure:
    fig, axes = plt.subplots(1, len(medians), figsize=(7.2, 3.9))
    for ax, (variable, matrix) in zip(axes, medians.items()):
        image = ax.imshow(matrix.to_numpy(), cmap=HEATMAP_CMAP, aspect="auto")
        ax.set_xticks(range(matrix.shape[1]), [s.replace("server", "S") for s in matrix.columns])
        ax.set_yticks(range(matrix.shape[0]), [c.replace("client", "C") for c in matrix.index])
        ax.grid(False)
        ax.set_title(f"Mediana: {variable.axis_label}")
        threshold = np.nanmean(matrix.to_numpy())
        for (row, col), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(
                col,
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > threshold else PRIMARY_TEXT_COLOR,
            )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    return _finish(fig)


def histogram_grid(samples: Mapping[str, Mapping[Variable, np.ndarray]]) -> Figure:
    clients = list(samples)
    variables = list(next(iter(samples.values())))
    fig, axes = plt.subplots(len(variables), len(clients), figsize=(7.2, 1.85 * len(variables)))
    for col, client in enumerate(clients):
        for row, variable in enumerate(variables):
            ax = axes[row, col]
            _histogram(ax, samples[client][variable], CLIENT_COLORS[col], density=False)
            ax.set_xlabel(variable.axis_label)
            ax.set_ylabel("Frequência")
            if row == 0:
                ax.set_title(client, fontweight="bold")
    return _finish(fig)


def boxplot_row(samples: Mapping[str, Mapping[Variable, np.ndarray]]) -> Figure:
    clients = list(samples)
    variables = list(next(iter(samples.values())))
    fig, axes = plt.subplots(1, len(variables), figsize=(7.2, 2.8))
    for ax, variable in zip(axes, variables):
        boxes = ax.boxplot(
            [samples[client][variable] for client in clients],
            patch_artist=True,
            widths=0.55,
            flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.4, "markeredgewidth": 0},
            medianprops={"color": MODEL_COLOR, "linewidth": 1.2},
        )
        for patch, color, flier in zip(boxes["boxes"], CLIENT_COLORS, boxes["fliers"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            flier.set_markerfacecolor(color)
        ax.set_xticks(range(1, len(clients) + 1), [c.replace("client", "C") for c in clients])
        ax.set_title(f"{variable.label}\n({variable.unit})", fontsize=8)
    return _finish(fig)


def scatter_by_server_distance(
    measurements: pd.DataFrame, clients: tuple[str, ...], x: Variable, y: Variable
) -> Figure:
    fig, axes = plt.subplots(1, len(clients), figsize=(7.2, 3.0), sharey=True)
    for ax, client in zip(axes, clients):
        rows = measurements[measurements["client"] == client]
        distant = rows["server"].isin(DISTANT_SERVERS)
        for mask, color, marker, label in (
            (~distant, NEARBY_COLOR, "o", "Servidores 01-03 e 07"),
            (distant, DISTANT_COLOR, "^", "Servidores 04-06"),
        ):
            ax.scatter(
                rows.loc[mask, x.key],
                rows.loc[mask, y.key],
                s=9,
                color=color,
                marker=marker,
                alpha=0.6,
                linewidths=0,
                label=label,
            )
        ax.set_xscale("log")
        ax.set_xlabel(f"{x.axis_label}, escala log")
        ax.set_title(client, fontweight="bold")
    axes[0].set_ylabel(y.axis_label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, markerscale=1.6, bbox_to_anchor=(0.5, 1.04))
    return _finish(fig)


# Model diagnostics


def _label_model_axes(ax: Axes, variable: Variable) -> None:
    if variable.model is Model.BINOMIAL:
        ax.set_xlabel("Pacotes perdidos em 1000")
        ax.set_ylabel("Probabilidade")
    else:
        ax.set_xlabel(variable.axis_label)
        ax.set_ylabel("Densidade")


def _plot_model_over_histogram(ax: Axes, values: np.ndarray, variable: Variable, model, color: str) -> None:
    discrete = variable.model is Model.BINOMIAL
    edges = _histogram(ax, values, color, density=True, integer=discrete)
    if discrete:
        support = np.arange(max(0, edges[0] + 0.5), edges[-1] + 0.5)
        ax.plot(support, model.pmf(support), color=MODEL_COLOR, linewidth=1.2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.16)  # Leave space for the off-axis count.
    else:
        grid = np.linspace(edges[0], edges[-1], 600)
        ax.plot(grid, model.pdf(grid), color=MODEL_COLOR, linewidth=1.2)


def _plot_qq(ax: Axes, values: np.ndarray, model, color: str) -> None:
    ordered = np.sort(values)
    positions = (np.arange(1, len(ordered) + 1) - 0.5) / len(ordered)
    theoretical = model.ppf(positions)
    ax.scatter(theoretical, ordered, s=7, color=color, alpha=0.7, linewidths=0)
    limits = [min(theoretical.min(), ordered.min()), max(theoretical.max(), ordered.max())]
    ax.plot(limits, limits, color=REFERENCE_COLOR, linewidth=1, linestyle="--")
    ax.set_xlabel("Quantis teóricos")
    ax.set_ylabel("Quantis observados")


def fit_diagnostics(
    variable: Variable,
    samples: Mapping[str, np.ndarray],
    models: Mapping[str, object],
    model_label: str,
) -> Figure:
    fig, axes = plt.subplots(len(samples), 2, figsize=(7.2, 2.7 * len(samples)))
    for row, (client, values) in enumerate(samples.items()):
        color = CLIENT_COLORS[row]
        hist_ax, qq_ax = axes[row]
        _plot_model_over_histogram(hist_ax, values, variable, models[client], color)
        _label_model_axes(hist_ax, variable)
        hist_ax.set_title(f"{client}: dados e {model_label} ajustada", fontweight="bold")
        _plot_qq(qq_ax, values, models[client], color)
        qq_ax.set_title(f"{client}: QQ plot", fontweight="bold")
    return _finish(fig)


def predictive_grid(
    variables: tuple[Variable, ...],
    clients: tuple[str, ...],
    test_samples: Mapping[tuple[str, Variable], np.ndarray],
    predictives: Mapping[tuple[str, Variable], object],
) -> Figure:
    fig, axes = plt.subplots(len(variables), len(clients), figsize=(7.2, 1.95 * len(variables)))
    for col, client in enumerate(clients):
        for row, variable in enumerate(variables):
            ax = axes[row, col]
            key = (client, variable)
            _plot_model_over_histogram(ax, test_samples[key], variable, predictives[key], CLIENT_COLORS[col])
            _label_model_axes(ax, variable)
            if row == 0:
                ax.set_title(f"{client} (dados de teste)", fontweight="bold")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REFERENCE_COLOR, alpha=0.75),
        plt.Line2D([], [], color=MODEL_COLOR, linewidth=1.2),
    ]
    labels = ["Teste (30% finais)", "Preditiva a posteriori"]
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    fig = _finish(fig)
    fig.subplots_adjust(top=0.955)
    return fig
