"""
provenance.py

Explicit data and pricing provenance tracking so simulated, catalog-estimated,
manual-override, historical-NAB, and live AWS values are never conflated.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path


class SourceKind(str, Enum):
    AWS_LIVE = "aws_live"
    AWS_PRICE_LIST_API = "aws_price_list_api"
    STATIC_CATALOG_ESTIMATE = "static_catalog_estimate"
    MANUAL_OVERRIDE = "manual_override"
    MOCK_SIMULATED = "mock_simulated"
    NAB_HISTORICAL = "nab_historical"
    PERSISTED_ESTIMATE = "persisted_estimate"

    @property
    def is_live_aws(self) -> bool:
        return self in (SourceKind.AWS_LIVE, SourceKind.AWS_PRICE_LIST_API)

    @property
    def label(self) -> str:
        labels = {
            SourceKind.AWS_LIVE: "Live AWS API",
            SourceKind.AWS_PRICE_LIST_API: "Live AWS Price List API",
            SourceKind.STATIC_CATALOG_ESTIMATE: "Static Catalog Estimate",
            SourceKind.MANUAL_OVERRIDE: "Manual Override",
            SourceKind.MOCK_SIMULATED: "Simulated (Mock)",
            SourceKind.NAB_HISTORICAL: "Historical NAB Trace",
            SourceKind.PERSISTED_ESTIMATE: "Persisted Estimate",
        }
        return labels[self]


@dataclass(frozen=True)
class DataProvenance:
    cpu_source: SourceKind
    spot_source: SourceKind
    on_demand_source: SourceKind = SourceKind.STATIC_CATALOG_ESTIMATE
    region: str = "us-east-1"

    @property
    def is_simulated(self) -> bool:
        return not (
            self.cpu_source.is_live_aws
            and self.spot_source.is_live_aws
            and self.on_demand_source.is_live_aws
        )

    def to_dict(self) -> dict:
        return {
            "cpu_source": self.cpu_source.value,
            "spot_source": self.spot_source.value,
            "on_demand_source": self.on_demand_source.value,
            "region": self.region,
            "is_simulated": self.is_simulated,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> DataProvenance:
        return cls(
            cpu_source=SourceKind(payload["cpu_source"]),
            spot_source=SourceKind(payload["spot_source"]),
            on_demand_source=SourceKind(
                payload.get("on_demand_source", SourceKind.STATIC_CATALOG_ESTIMATE.value)
            ),
            region=payload.get("region", "us-east-1"),
        )

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> DataProvenance:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
