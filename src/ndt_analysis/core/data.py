from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_PATH, PACKETS_PER_TEST, TRAIN_FRACTION, VARIABLES, Variable


def load_measurements(path: Path = DATA_PATH) -> pd.DataFrame:
    raw = pd.read_csv(path)

    measurements = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["timestamp"], utc=True),
            "client": raw["client"],
            "server": raw["server"],
        }
    )
    # Negative values (-1 for throughput and loss, -0.001 s for RTT) mark a test
    # direction that did not complete. Only that cell becomes NaN: a failed
    # upload does not invalidate the download measured in the same test.
    for variable in VARIABLES:
        values = raw[variable.raw_column] * variable.scale
        measurements[variable.key] = values.where(values >= 0)

    # The chronological train/test split relies on this order.
    return measurements.sort_values("timestamp", ignore_index=True)


def count_invalid_readings(path: Path = DATA_PATH) -> dict[str, int]:
    raw = pd.read_csv(path)
    return {variable.raw_column: int((raw[variable.raw_column] < 0).sum()) for variable in VARIABLES}


def observations(
    measurements: pd.DataFrame,
    variable: Variable,
    client: str | None = None,
    server: str | None = None,
) -> np.ndarray:
    selected = measurements
    if client is not None:
        selected = selected[selected["client"] == client]
    if server is not None:
        selected = selected[selected["server"] == server]
    return selected[variable.key].dropna().to_numpy()


def chronological_split(
    values: np.ndarray, train_fraction: float = TRAIN_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    # Split by time instead of at random: the posterior is learned from the
    # past and judged on what came after.
    cut = round(train_fraction * len(values))
    return values[:cut], values[cut:]


def loss_percent_to_counts(loss_percent: np.ndarray, packets: int = PACKETS_PER_TEST) -> np.ndarray:
    return np.rint(loss_percent / 100 * packets).astype(int)
