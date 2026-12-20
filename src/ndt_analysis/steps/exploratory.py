import pandas as pd

from ..core.config import DOWNLOAD, RTT_DOWNLOAD, SELECTED_CLIENTS, VARIABLES, GroupColumn, Variable
from ..core.data import count_invalid_readings, observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import num, write_csv, write_latex
from ..stats.descriptive import median_matrix, summary_table

GROUP_LABELS: dict[GroupColumn, str] = {"client": "Cliente", "server": "Servidor"}


def _quantile_header(q: float) -> str:
    return rf"$q_{{{q:g}}}$".replace(".", "{,}")


def _write_summary_table(table: pd.DataFrame, variable: Variable, group_column: GroupColumn) -> None:
    name = f"eda_{variable.key}_{group_column}"
    table = table.rename_axis(group_column).reset_index()
    table["n"] = table["n"].astype(int)
    write_csv(name, table)

    header = [GROUP_LABELS[group_column], "$n$", "Média", "Mediana", "Variância", "Desvio padrão"]
    header += [_quantile_header(q) for q in variable.tail_quantiles]
    statistics = [column for column in table.columns if column not in (group_column, "n")]
    rows = [
        [row[group_column].replace(group_column, ""), str(row["n"])]
        + [num(row[column]) for column in statistics]
        for _, row in table.iterrows()
    ]
    write_latex(name, header, rows, "l" + "r" * (len(header) - 1))


def run(measurements: pd.DataFrame) -> dict:
    for variable in VARIABLES:
        for group_column in GROUP_LABELS:
            _write_summary_table(summary_table(measurements, variable, group_column), variable, group_column)

    medians = {variable: median_matrix(measurements, variable) for variable in (RTT_DOWNLOAD, DOWNLOAD)}
    save_figure(plotting.median_heatmaps(medians), "eda_median_heatmaps")

    samples = {
        client: {variable: observations(measurements, variable, client=client) for variable in VARIABLES}
        for client in SELECTED_CLIENTS
    }
    save_figure(plotting.histogram_grid(samples), "eda_histograms")
    save_figure(plotting.boxplot_row(samples), "eda_boxplots")
    save_figure(
        plotting.scatter_by_server_distance(measurements, SELECTED_CLIENTS, x=RTT_DOWNLOAD, y=DOWNLOAD),
        "eda_scatter_rtt_throughput",
    )

    return {
        "n_tests": len(measurements),
        "n_clients": measurements["client"].nunique(),
        "n_servers": measurements["server"].nunique(),
        "first_test": str(measurements["timestamp"].min()),
        "last_test": str(measurements["timestamp"].max()),
        "invalid_readings": count_invalid_readings(),
        "tests_per_client": measurements["client"].value_counts().sort_index().to_dict(),
        "tests_per_server": measurements["server"].value_counts().sort_index().to_dict(),
    }
