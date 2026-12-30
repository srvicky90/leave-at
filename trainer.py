from datetime import datetime, timezone
from math import cos, isfinite, pi, sin
from typing import Any

from psycopg import Connection
from psycopg.types.json import Jsonb


FEATURE_SPEC = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos")
MODE_VALUES = ("car", "bike", "cycle", "transit", "walk")


def _route_component(
    place_id: Any,
    label: str | None,
    latitude: float | None,
    longitude: float | None,
) -> str | None:
    if place_id is not None:
        return str(place_id)
    if label and label.strip():
        return label.strip()
    if latitude is not None and longitude is not None:
        if isfinite(latitude) and isfinite(longitude):
            return f"{latitude:.3f},{longitude:.3f}"
    return None


def _normalize_mode(raw_mode: Any) -> str:
    if not raw_mode:
        return "car"
    cleaned = str(raw_mode).strip().lower()
    return cleaned if cleaned in MODE_VALUES else "car"


def train_models(
    conn: Connection[Any],
    user_id: str | None = None,
    min_samples: int = 5,
) -> dict[str, Any]:
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")

    import numpy as np
    from sklearn.linear_model import HuberRegressor

    query = """
        SELECT user_id, origin_place_id, dest_place_id, start_ts, end_ts,
               api_eta_sec, origin_label, dest_label, start_lat, start_lon,
               end_lat, end_lon, mode
        FROM trips
        WHERE end_ts IS NOT NULL
          AND start_ts IS NOT NULL
          AND api_eta_sec IS NOT NULL
          AND is_detour IS NOT TRUE
    """
    params: tuple[str, ...] = ()
    if user_id is not None:
        query += " AND user_id = %s"
        params = (user_id,)

    with conn.cursor() as cursor:
        cursor.execute(query, params)
        rows = cursor.fetchall()

    grouped: dict[
        tuple[str, str, str, str],
        list[tuple[tuple[float, float, float, float], float]],
    ] = {}
    skipped_routes = 0

    for row in rows:
        (
            row_user_id,
            origin_place_id,
            dest_place_id,
            start_ts,
            end_ts,
            api_eta_sec,
            origin_label,
            dest_label,
            start_lat,
            start_lon,
            end_lat,
            end_lon,
            mode,
        ) = row

        origin_key = _route_component(
            origin_place_id, origin_label, start_lat, start_lon
        )
        dest_key = _route_component(dest_place_id, dest_label, end_lat, end_lon)
        if origin_key is None or dest_key is None:
            skipped_routes += 1
            continue

        actual_duration_sec = (end_ts - start_ts).total_seconds()
        eta_sec = float(api_eta_sec)
        if (
            not isfinite(actual_duration_sec)
            or actual_duration_sec <= 0
            or not isfinite(eta_sec)
        ):
            continue
        residual_sec = actual_duration_sec - eta_sec

        hour = start_ts.hour + start_ts.minute / 60 + start_ts.second / 3600
        weekday = start_ts.weekday()
        features = (
            sin(2 * pi * hour / 24),
            cos(2 * pi * hour / 24),
            sin(2 * pi * weekday / 7),
            cos(2 * pi * weekday / 7),
        )
        route_key = (
            str(row_user_id),
            origin_key,
            dest_key,
            _normalize_mode(mode),
        )
        grouped.setdefault(route_key, []).append((features, residual_sec))

    trained_routes = 0
    artifacts: list[dict[str, Any]] = []

    with conn.cursor() as cursor:
        for route_key, samples in grouped.items():
            if len(samples) < min_samples:
                skipped_routes += 1
                continue

            features = np.asarray([sample[0] for sample in samples], dtype=float)
            residuals = np.asarray([sample[1] for sample in samples], dtype=float)

            if len(samples) < 2:
                intercept = float(residuals[0])
                weights = [0.0] * int(features.shape[1])
                p80_spread_sec = 0.0
            else:
                try:
                    model = HuberRegressor()
                    model.fit(features, residuals)
                    intercept = float(model.intercept_)
                    weights = [float(weight) for weight in model.coef_]
                    errors = np.abs(residuals - model.predict(features))
                    p80_spread_sec = (
                        float(np.percentile(errors, 80)) if errors.size else 0.0
                    )
                except ValueError:
                    intercept = float(np.median(residuals))
                    weights = [0.0] * int(features.shape[1])
                    errors = np.abs(residuals - intercept)
                    p80_spread_sec = (
                        float(np.percentile(errors, 80)) if errors.size else 0.0
                    )

            artifact_user_id, origin_key, dest_key, mode = route_key

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM model_artifacts
                WHERE user_id = %s AND origin_key = %s AND dest_key = %s
                  AND mode = %s
                """,
                route_key,
            )
            version = cursor.fetchone()[0] + 1
            trained_at = datetime.now(timezone.utc)
            coef_json = Jsonb(
                {
                    "version": version,
                    "feature_spec": list(FEATURE_SPEC),
                    "weights": weights,
                    "sample_count": len(samples),
                    "p80_spread_sec": p80_spread_sec,
                    "trained_at": trained_at.isoformat(),
                }
            )

            cursor.execute(
                """
                UPDATE model_artifacts
                SET is_active = false
                WHERE user_id = %s AND origin_key = %s AND dest_key = %s
                  AND mode = %s AND is_active IS TRUE
                """,
                route_key,
            )
            cursor.execute(
                """
                INSERT INTO model_artifacts (
                    user_id, origin_key, dest_key, mode, coef_json, intercept,
                    p80_spread_sec, sample_count, is_active, trained_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, true, %s)
                RETURNING id
                """,
                (
                    artifact_user_id,
                    origin_key,
                    dest_key,
                    mode,
                    coef_json,
                    intercept,
                    p80_spread_sec,
                    len(samples),
                    trained_at,
                ),
            )
            artifacts.append(
                {
                    "route_key": {
                        "user_id": artifact_user_id,
                        "origin_key": origin_key,
                        "dest_key": dest_key,
                        "mode": mode,
                    },
                    "version": version,
                    "sample_count": len(samples),
                    "p80_spread_sec": p80_spread_sec,
                }
            )
            trained_routes += 1

    return {
        "trained_routes": trained_routes,
        "skipped_routes": skipped_routes,
        "artifacts": artifacts,
    }
