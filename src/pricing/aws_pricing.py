"""
aws_pricing.py

Dynamic On-Demand EC2 pricing resolver with explicit provenance tracking.

Resolution order in `resolve_on_demand_price()`:
  1. `manual_override` -> tagged `SourceKind.MANUAL_OVERRIDE`
  2. Live/mocked AWS Price List API (`pricing:GetProducts` in `us-east-1`) ->
     tagged `SourceKind.AWS_PRICE_LIST_API`
  3. Curated regional catalog (`STATIC_ON_DEMAND_CATALOG`) ->
     tagged `SourceKind.STATIC_CATALOG_ESTIMATE`
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.data.provenance import SourceKind

log = logging.getLogger(__name__)

REGION_LOCATION_MAP: dict[str, str] = {
    "us-east-1": "US East (N. Virginia)",
    "us-east-2": "US East (Ohio)",
    "us-west-1": "US West (N. California)",
    "us-west-2": "US West (Oregon)",
    "eu-west-1": "EU (Ireland)",
    "eu-central-1": "EU (Frankfurt)",
    "ap-southeast-1": "Asia Pacific (Singapore)",
}

# Reference Linux/UNIX Shared Tenancy On-Demand hourly USD rates (us-east-1 base)
_US_EAST_1_BASE_RATES: dict[str, float] = {
    "t3.medium": 0.0416,
    "t3.large": 0.0832,
    "t3.xlarge": 0.1664,
    "c5.large": 0.085,
    "c5.xlarge": 0.170,
    "c5.2xlarge": 0.340,
    "c6i.large": 0.085,
    "c6i.xlarge": 0.170,
    "m5.large": 0.096,
    "m5.xlarge": 0.192,
    "m5.2xlarge": 0.384,
    "m6i.large": 0.096,
    "m6i.xlarge": 0.192,
    "r5.large": 0.126,
    "r5.xlarge": 0.252,
}

# Typical regional uplift factors relative to us-east-1
_REGION_MULTIPLIER: dict[str, float] = {
    "us-east-1": 1.00,
    "us-east-2": 1.00,
    "us-west-2": 1.00,
    "us-west-1": 1.12,
    "eu-west-1": 1.12,
    "eu-central-1": 1.16,
    "ap-southeast-1": 1.14,
}

STATIC_ON_DEMAND_CATALOG: dict[tuple[str, str], float] = {
    (region, itype): round(base * mult, 4)
    for region, mult in _REGION_MULTIPLIER.items()
    for itype, base in _US_EAST_1_BASE_RATES.items()
}


@dataclass(frozen=True)
class OnDemandQuote:
    instance_type: str
    region: str
    price_per_hour: float
    source: SourceKind
    notes: str = ""

    @property
    def is_estimated(self) -> bool:
        return not self.source.is_live_aws


def supported_instance_types() -> list[str]:
    return sorted(_US_EAST_1_BASE_RATES.keys())


def supported_regions() -> list[str]:
    return sorted(_REGION_MULTIPLIER.keys())


def _is_retryable_pricing_error(exc: BaseException) -> bool:
    from botocore.exceptions import ClientError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError

    if isinstance(exc, (EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code in {"Throttling", "ThrottlingException", "RequestLimitExceeded", "ServiceUnavailable"}
    return False


def _parse_aws_price_list_product(product_json: str) -> float:
    payload = json.loads(product_json)
    on_demand_terms = payload.get("terms", {}).get("OnDemand", {})
    for term in on_demand_terms.values():
        for dim in term.get("priceDimensions", {}).values():
            usd = dim.get("pricePerUnit", {}).get("USD")
            if usd is not None and float(usd) > 0:
                return float(usd)
    raise ValueError("No positive USD On-Demand price found in AWS Price List response.")


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_is_retryable_pricing_error),
)
def fetch_on_demand_price_from_aws(
    instance_type: str,
    region: str = "us-east-1",
    pricing_client=None,
) -> OnDemandQuote:
    """
    Queries the AWS Price List Query API (`pricing:GetProducts` on `us-east-1`)
    for Linux/UNIX Shared Tenancy On-Demand hourly USD pricing.
    """
    location = REGION_LOCATION_MAP.get(region)
    if not location:
        raise ValueError(f"Unsupported region {region!r} for AWS Price List location mapping.")

    if pricing_client is None:
        import boto3

        pricing_client = boto3.client("pricing", region_name="us-east-1")

    resp = pricing_client.get_products(
        ServiceCode="AmazonEC2",
        Filters=[
            {"Type": "TERM_MATCH", "Field": "instanceType", "Value": instance_type},
            {"Type": "TERM_MATCH", "Field": "location", "Value": location},
            {"Type": "TERM_MATCH", "Field": "operatingSystem", "Value": "Linux"},
            {"Type": "TERM_MATCH", "Field": "tenancy", "Value": "Shared"},
            {"Type": "TERM_MATCH", "Field": "preInstalledSw", "Value": "NA"},
            {"Type": "TERM_MATCH", "Field": "capacitystatus", "Value": "Used"},
        ],
        MaxResults=5,
    )

    price_list = resp.get("PriceList", [])
    if not price_list:
        raise LookupError(f"No AWS Price List entry for ({region}, {instance_type}).")

    price = _parse_aws_price_list_product(price_list[0])
    return OnDemandQuote(
        instance_type=instance_type,
        region=region,
        price_per_hour=price,
        source=SourceKind.AWS_PRICE_LIST_API,
        notes=f"Fetched via pricing:GetProducts for {location}.",
    )


def resolve_on_demand_price(
    instance_type: str,
    region: str = "us-east-1",
    manual_override: float | None = None,
    use_live_aws: bool = False,
    pricing_client=None,
    fallback_price: float | None = None,
) -> OnDemandQuote:
    """
    Resolves On-Demand hourly USD pricing with explicit source provenance.
    """
    if manual_override is not None:
        if manual_override < 0:
            raise ValueError("manual_override price must be >= 0.")
        return OnDemandQuote(
            instance_type=instance_type,
            region=region,
            price_per_hour=float(manual_override),
            source=SourceKind.MANUAL_OVERRIDE,
            notes="User-supplied manual On-Demand rate.",
        )

    if use_live_aws or pricing_client is not None:
        try:
            return fetch_on_demand_price_from_aws(
                instance_type=instance_type,
                region=region,
                pricing_client=pricing_client,
            )
        except Exception as exc:
            log.warning(
                "AWS Price List lookup failed for (%s, %s): %s — falling back to static catalog.",
                region,
                instance_type,
                exc,
            )

    key = (region, instance_type)
    if key in STATIC_ON_DEMAND_CATALOG:
        return OnDemandQuote(
            instance_type=instance_type,
            region=region,
            price_per_hour=STATIC_ON_DEMAND_CATALOG[key],
            source=SourceKind.STATIC_CATALOG_ESTIMATE,
            notes=f"Offline regional catalog estimate for ({region}, {instance_type}).",
        )

    if instance_type in _US_EAST_1_BASE_RATES:
        return OnDemandQuote(
            instance_type=instance_type,
            region=region,
            price_per_hour=_US_EAST_1_BASE_RATES[instance_type],
            source=SourceKind.STATIC_CATALOG_ESTIMATE,
            notes=f"Offline catalog fallback using us-east-1 base rate for {instance_type}.",
        )

    if fallback_price is not None:
        return OnDemandQuote(
            instance_type=instance_type,
            region=region,
            price_per_hour=float(fallback_price),
            source=SourceKind.STATIC_CATALOG_ESTIMATE,
            notes=f"Fallback default rate for unlisted instance type {instance_type}.",
        )

    raise KeyError(
        f"Instance type {instance_type!r} not found in static catalog and no manual/fallback price supplied."
    )
