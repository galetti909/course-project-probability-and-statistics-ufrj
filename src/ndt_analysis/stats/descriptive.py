import numpy as np
import pandas as pd

from ..core.config import GroupColumn, Variable


def describe(values: np.ndarray, quantiles: tuple[float, ...]) -> dict[str, float]:
    summary = {
        "n": float(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "variance": float(np.var(values, ddof=1)),
        "std": float(np.std(values, ddof=1)),
    }
    for q in quantiles:
        summary[f"q{q:g}"] = float(np.quantile(values, q))
    return summary


def summary_table(measurements: pd.DataFrame, variable: Variable, group_column: GroupColumn) -> pd.DataFrame:
    rows = {
        group: describe(values.dropna().to_numpy(), variable.tail_quantiles)
        for group, values in measurements.groupby(group_column)[variable.key]
    }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def median_matrix(measurements: pd.DataFrame, variable: Variable) -> pd.DataFrame:
    return measurements.pivot_table(index="client", columns="server", values=variable.key, aggfunc="median")
