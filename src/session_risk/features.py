"""Shared session feature extraction, scaling, and categorical encoding."""

import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from math import cos, isfinite, nan, sin, tau

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

Session = Mapping[str, str | None]

# These names form the supported feature schema. Unknown names still count toward totals.
SENSORS = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
PERMISSIONS = (
    "accounts", "camera", "contacts", "loc.coarse", "loc.fine", "net.state",
    "phone.state", "sms", "storage.read", "wifi.state",
)
SENSOR_STATS = ("mean", "var", "n")
RAW_NUMERIC_FIELDS = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level", "storage_free_ratio",
    "ram_used_ratio", "process_count", "step_ratio",
)
RAW_CATEGORIES = ("connection_type", "os_family", "app_build_channel")
RAW_FEATURE_FIELDS = (
    "event_ts", "sensor_payload", "granted_permissions", "client_ua",
    *RAW_NUMERIC_FIELDS, *RAW_CATEGORIES,
)
APP_MAJOR_VERSION = re.compile(r"\bgcapp(?:\s*[/\-]\s*|\s+v\s*)(\d+)\.\d+\.\d+\b", re.IGNORECASE)

BASE_NUMERIC_FEATURES = (
    *RAW_NUMERIC_FIELDS, "utc_hour_sin", "utc_hour_cos", "sensor_count", "permission_count",
)
NUMERIC_FEATURES = (
    *BASE_NUMERIC_FEATURES,
    *(f"sensor_{name}_{stat}" for name in SENSORS for stat in SENSOR_STATS),
)
PRESENCE_FEATURES = (
    *(f"sensor_{name}_present" for name in SENSORS),
    *(f"permission_{name}_present" for name in PERMISSIONS),
)
MISSING_INDICATOR_FIELDS = ("sensor_consistency", "battery_level")


def _text(value: str | None) -> str | None:
    return (value or "").strip().casefold() or None


def parse_number(value: object) -> float:
    """Return a finite number or NaN for missing and invalid values."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return nan
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return nan
    return number if isfinite(number) else nan


def parse_utc_timestamp(value: str | None) -> datetime | None:
    """Parse a timezone-aware timestamp and convert it to UTC."""
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value.strip())
        return timestamp.astimezone(UTC) if timestamp.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def parse_sensor_payload(value: str | None) -> dict[str, object] | None:
    """Parse the sensor JSON object without validating individual readings."""
    if not value:
        return None
    try:
        payload = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _permissions(value: str | None) -> set[str] | None:
    normalized = _text(value)
    if normalized is None:
        return None
    return {name for token in normalized.split(";") if (name := token.strip())}


def extract_session_features(
    session: Session, *, include_major_version: bool = False, add_missing_indicators: bool = False,
) -> dict[str, float | int | str | None]:
    """Extract model inputs while preserving missing numbers and categories."""
    features: dict[str, float | int | str | None] = {
        field: parse_number(session.get(field)) for field in RAW_NUMERIC_FIELDS
    }
    features.update({field: _text(session.get(field)) for field in RAW_CATEGORIES})
    if add_missing_indicators:
        for field in MISSING_INDICATOR_FIELDS:
            features[f"{field}_missing"] = int(not isfinite(features[field]))

    timestamp = parse_utc_timestamp(session.get("event_ts"))
    angle = tau * timestamp.hour / 24 if timestamp is not None else nan
    features["utc_hour_sin"] = sin(angle)
    features["utc_hour_cos"] = cos(angle)
    features["utc_weekday"] = str(timestamp.weekday()) if timestamp is not None else None

    payload = parse_sensor_payload(session.get("sensor_payload"))
    if payload is not None:
        payload = {name.strip().casefold(): stats for name, stats in payload.items() if name.strip()}
    readings_by_sensor = payload or {}
    features["sensor_count"] = len(payload) if payload is not None else nan
    for name in SENSORS:
        features[f"sensor_{name}_present"] = int(name in payload) if payload is not None else nan
        readings = readings_by_sensor.get(name)
        for stat in SENSOR_STATS:
            value = readings.get(stat) if isinstance(readings, dict) else None
            features[f"sensor_{name}_{stat}"] = parse_number(value)

    permissions = _permissions(session.get("granted_permissions"))
    features["permission_count"] = len(permissions) if permissions is not None else nan
    for name in PERMISSIONS:
        features[f"permission_{name}_present"] = int(name in permissions) if permissions is not None else nan

    if include_major_version:
        version = APP_MAJOR_VERSION.search(session.get("client_ua") or "")
        features["app_major_version"] = version.group(1) if version else None

    return features


def _feature_matrix(
    sessions: Iterable[Session], *, columns: tuple[str, ...], include_major_version: bool,
    add_missing_indicators: bool = False, extra_numeric_features: tuple[str, ...] = (),
    require_extra_features: bool = False,
) -> np.ndarray:
    rows = []
    for session in sessions:
        if require_extra_features and any(name not in session for name in extra_numeric_features):
            raise ValueError("Telemetry features are required; use the shared account-history extractor before scoring.")
        features = extract_session_features(
            session, include_major_version=include_major_version, add_missing_indicators=add_missing_indicators,
        )
        features.update({name: parse_number(session.get(name)) for name in extra_numeric_features})
        rows.append([features[column] for column in columns])
    return np.asarray(rows, dtype=object).reshape(len(rows), len(columns))


def _feature_names(transformer: FunctionTransformer, _input_features: object) -> tuple[str, ...]:
    return transformer.kw_args["columns"]


def build_preprocessor(
    *, include_major_version: bool = False, include_sensor_details: bool = True,
    add_missing_indicators: bool = False, include_sensor_count: bool = True,
    extra_numeric_features: tuple[str, ...] = (),
    structured_only: bool = False,
    require_extra_features: bool = False,
) -> Pipeline:
    """Build an unfitted transformer that learns fill values from its training rows."""
    if structured_only and extra_numeric_features:
        raise ValueError("Structured-only baseline cannot include additional engineered features.")
    categories = RAW_CATEGORIES if structured_only else (*RAW_CATEGORIES, "utc_weekday")
    if include_major_version and not structured_only:
        categories += ("app_major_version",)
    numeric_features = NUMERIC_FEATURES if include_sensor_details else BASE_NUMERIC_FEATURES
    if not include_sensor_count:
        numeric_features = tuple(name for name in numeric_features if name != "sensor_count")
    if structured_only:
        numeric_features = RAW_NUMERIC_FIELDS
    if len(set(extra_numeric_features)) != len(extra_numeric_features) or set(extra_numeric_features) & set(
        (*NUMERIC_FEATURES, *PRESENCE_FEATURES, *categories)
    ):
        raise ValueError("Additional numeric features must be unique and distinct from existing features.")
    numeric_features = (*numeric_features, *extra_numeric_features)
    presence_features = () if structured_only else PRESENCE_FEATURES
    if not include_sensor_details and not structured_only:
        presence_features = tuple(f"permission_{name}_present" for name in PERMISSIONS)
    if add_missing_indicators:
        presence_features += tuple(f"{field}_missing" for field in MISSING_INDICATOR_FIELDS)
    columns = (*numeric_features, *presence_features, *categories)
    numeric_end = len(numeric_features)
    presence_end = numeric_end + len(presence_features)

    extract = FunctionTransformer(
        _feature_matrix,
        kw_args={"columns": columns, "include_major_version": include_major_version,
                 "add_missing_indicators": add_missing_indicators, "extra_numeric_features": extra_numeric_features,
                 "require_extra_features": require_extra_features},
        feature_names_out=_feature_names,
    )
    as_float = FunctionTransformer(np.asarray, kw_args={"dtype": float}, feature_names_out="one-to-one")
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    presence = Pipeline([
        ("as_float", as_float),
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
    ])
    transform = ColumnTransformer([
        ("numeric", numeric, slice(0, numeric_end)),
        ("presence", presence if presence_features else "drop", slice(numeric_end, presence_end)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         slice(presence_end, len(columns))),
    ])
    return Pipeline([("extract", extract), ("transform", transform)])
