import datetime as dt

import pandera.pandas as pa

from items.shared.data_modelling.enums.client import Client
from items.shared.data_modelling.enums.server import Server


class ProjectData(pa.DataFrameModel):
    timestamp: dt.datetime
    download_throughput_bps: float = pa.Field(ge=0, nullable=True)
    rtt_download_sec: float = pa.Field(ge=0, nullable=True)
    upload_throughput_bps: float = pa.Field(ge=0, nullable=True)
    rtt_upload_sec: float = pa.Field(ge=0, nullable=True)
    packet_loss_percent: float = pa.Field(ge=0, le=100, nullable=True)
    client: Client
    server: Server

    class Config:
        coerce = True
        strict = True

