from pathlib import Path

import matplotlib
import pandas as pd
from pandera.typing import DataFrame

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from items.shared.data_modelling.loader import load_data  # noqa: E402
from items.shared.data_modelling.project_data import ProjectData  # noqa: E402

_RESULTS_DIR = Path(__file__).parent / "results"
_CSV_DIR = _RESULTS_DIR / "csv"
_IMAGES_DIR = _RESULTS_DIR / "images"

_METRICS = [
    ProjectData.download_throughput_bps,
    ProjectData.rtt_download_sec,
    ProjectData.upload_throughput_bps,
    ProjectData.rtt_upload_sec,
    ProjectData.packet_loss_percent,
]


def calculate_descriptive_statistics(data: DataFrame[ProjectData]) -> pd.DataFrame:
    """Uma linha por métrica; colunas: mean, median, var, std, 1%, 10%, 90%, 99%."""
    metrics = data[_METRICS]
    table = metrics.describe(percentiles=[0.01, 0.1, 0.9, 0.99]).T
    table["var"] = metrics.var()
    table["median"] = metrics.median()
    return table[["mean", "median", "var", "std", "1%", "10%", "90%", "99%"]]


def calculate_statistics_by_group(data: DataFrame[ProjectData], variable: str, group_column: str) -> pd.DataFrame:
    """Uma linha por servidor/cliente, para uma única variável; mesmas colunas de calculate_descriptive_statistics."""
    return pd.DataFrame({
        str(group): calculate_descriptive_statistics(group_data).loc[variable]
        for group, group_data in data.groupby(group_column)
    }).T


def save_table_image(table: pd.DataFrame, title: str, path: Path) -> None:
    cells = table.apply(lambda column: column.map("{:.4g}".format))
    fig, ax = plt.subplots(figsize=(1.5 * (len(table.columns) + 1), 0.4 * (len(table) + 1)))
    ax.axis("off")
    ax.set_title(title, pad=10)
    ax.table(cellText=cells.values, rowLabels=table.index, colLabels=table.columns, bbox=[0, 0, 1, 1])
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def save_table(table: pd.DataFrame, name: str) -> None:
    table.to_csv(_CSV_DIR / f"{name}.csv")
    save_table_image(table, title=name, path=_IMAGES_DIR / f"{name}.png")


def generate_results() -> None:
    _CSV_DIR.mkdir(parents=True, exist_ok=True)
    _IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    # Visão por filtro: linhas = variáveis, colunas = estatísticas
    save_table(calculate_descriptive_statistics(data), "general")

    for server, server_data in data.groupby(ProjectData.server):
        save_table(calculate_descriptive_statistics(server_data), str(server))

    for client, client_data in data.groupby(ProjectData.client):
        save_table(calculate_descriptive_statistics(client_data), str(client))

    # Visão por variável: linhas = servidores ou clientes, colunas = estatísticas
    for variable in _METRICS:
        for group_column in (ProjectData.server, ProjectData.client):
            table = calculate_statistics_by_group(data, variable, group_column)
            save_table(table, f"{variable}_by_{group_column}")


if __name__ == "__main__":
    generate_results()
