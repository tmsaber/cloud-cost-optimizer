"""
Tests for src/pricing/aws_pricing.py (static catalog, manual override, and mocked AWS Price List API).
Run with: pytest tests/test_pricing.py -v
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.data.provenance import SourceKind
from src.pricing.aws_pricing import (
    fetch_on_demand_price_from_aws,
    resolve_on_demand_price,
    supported_instance_types,
    supported_regions,
)


def _mock_price_list_response(usd: str = "0.1920000000") -> dict:
    doc = {
        "terms": {
            "OnDemand": {
                "SKU1.JRTCKXETXF": {
                    "priceDimensions": {
                        "SKU1.JRTCKXETXF.6YS6EN2CT7": {
                            "pricePerUnit": {"USD": usd}
                        }
                    }
                }
            }
        }
    }
    return {"PriceList": [json.dumps(doc)]}


def test_static_catalog_varies_by_instance_and_region():
    c5 = resolve_on_demand_price("c5.xlarge", region="us-east-1")
    m5 = resolve_on_demand_price("m5.xlarge", region="us-east-1")
    eu = resolve_on_demand_price("c5.xlarge", region="eu-central-1")

    assert c5.source == SourceKind.STATIC_CATALOG_ESTIMATE
    assert c5.is_estimated is True
    assert m5.price_per_hour > c5.price_per_hour
    assert eu.price_per_hour > c5.price_per_hour
    assert "c5.xlarge" in supported_instance_types()
    assert "us-east-1" in supported_regions()


def test_manual_override_takes_precedence_and_is_tagged():
    quote = resolve_on_demand_price("c5.xlarge", region="us-east-1", manual_override=0.25)
    assert quote.price_per_hour == pytest.approx(0.25)
    assert quote.source == SourceKind.MANUAL_OVERRIDE
    assert quote.is_estimated is True


def test_mocked_aws_price_list_api_returns_live_source():
    client = MagicMock()
    client.get_products.return_value = _mock_price_list_response("0.185")

    quote = resolve_on_demand_price("m5.xlarge", region="us-east-1", pricing_client=client)
    assert quote.price_per_hour == pytest.approx(0.185)
    assert quote.source == SourceKind.AWS_PRICE_LIST_API
    assert quote.is_estimated is False
    client.get_products.assert_called_once()


def test_aws_price_list_failure_falls_back_to_static_catalog():
    client = MagicMock()
    client.get_products.side_effect = RuntimeError("No network")

    quote = resolve_on_demand_price("c5.xlarge", region="us-east-1", pricing_client=client)
    assert quote.source == SourceKind.STATIC_CATALOG_ESTIMATE
    assert quote.price_per_hour == pytest.approx(0.17)


def test_unlisted_instance_type_raises_without_fallback():
    with pytest.raises(KeyError):
        resolve_on_demand_price("z99.gigantic", region="us-east-1")
    fallback = resolve_on_demand_price("z99.gigantic", region="us-east-1", fallback_price=0.50)
    assert fallback.price_per_hour == pytest.approx(0.50)
    assert fallback.source == SourceKind.STATIC_CATALOG_ESTIMATE
