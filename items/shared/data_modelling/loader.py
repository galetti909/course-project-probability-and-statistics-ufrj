from pathlib import Path

import pandas as pd
from pandera.typing import DataFrame

from items.shared.data_modelling.project_data import ProjectData

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CSV_FILE_PATH = _PROJECT_ROOT / "raw_data" / "ndt_tests_corrigido.csv"


_NUMERIC_COLUMNS = [
    ProjectData.download_throughput_bps,
    ProjectData.rtt_download_sec,
    ProjectData.upload_throughput_bps,
    ProjectData.rtt_upload_sec,
    ProjectData.packet_loss_percent,
]


def load_data() -> DataFrame[ProjectData]:
    data = pd.read_csv(_CSV_FILE_PATH, parse_dates=["timestamp"])
    # O CSV usa valores negativos (-1, -0.001) como marcador de teste não realizado.
    data[_NUMERIC_COLUMNS] = data[_NUMERIC_COLUMNS].where(data[_NUMERIC_COLUMNS] >= 0)
    return ProjectData.validate(data)
