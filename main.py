import os
import re
from datetime import datetime
from functools import lru_cache
from typing import Annotated
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from psycopg.rows import dict_row
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWTError

from db import get_conn
from trainer import _normalize_mode, _route_component

app = FastAPI()
bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, cache_keys=True, timeout=5)


def get_user_id(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
    ],
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth_base_url = os.environ.get("NEON_AUTH_BASE_URL")
    if not auth_base_url:
        raise HTTPException(status_code=503, detail="Authentication is not configured")

    parsed_auth_url = urlsplit(auth_base_url)
    if parsed_auth_url.scheme != "https" or not parsed_auth_url.netloc:
        raise HTTPException(status_code=503, detail="Authentication is misconfigured")

    issuer = f"{parsed_auth_url.scheme}://{parsed_auth_url.netloc}"
    jwks_url = os.environ.get("NEON_AUTH_JWKS_URL") or (
        f"{auth_base_url.rstrip('/')}/.well-known/jwks.json"
    )
    parsed_jwks_url = urlsplit(jwks_url)
    if parsed_jwks_url.scheme != "https" or not parsed_jwks_url.netloc:
        raise HTTPException(status_code=503, detail="Authentication is misconfigured")

    try:
        signing_key = _get_jwks_client(jwks_url).get_signing_key_from_jwt(
            credentials.credentials
        )
        claims = jwt.decode(
            credentials.credentials,
            signing_key.key,
            algorithms=["EdDSA"],
            issuer=issuer,
            audience=issuer,
            options={"require": ["sub", "exp", "iat", "iss", "aud"]},
        )
    except PyJWKClientConnectionError as error:
        raise HTTPException(
            status_code=503, detail="Authentication service is unavailable"
        ) from error
    except (PyJWTError, ValueError, TypeError) as error:
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return subject


class PlaceCreate(BaseModel):
    label: str
    lat: float
    lng: float
    radius_m: int = Field(default=200, gt=0)
    category: str = "commute"


class TripCreate(BaseModel):
    trip_id: str
    origin_place_id: UUID | None = None
    dest_place_id: UUID | None = None
    start_lat: float | None = None
    start_lon: float | None = None
    end_lat: float | None = None
    end_lon: float | None = None
    origin_label: str | None = None
    dest_label: str | None = None
    mode: str | None = None
    trip_kind: str = "general"
    start_ts: datetime
    end_ts: datetime
    api_eta_sec: int | None = None
    is_detour: bool = False
    source: str = "geofence"


class TripUpdate(BaseModel):
    origin_place_id: UUID | None = None
    dest_place_id: UUID | None = None
    start_lat: float | None = None
    start_lon: float | None = None
    end_lat: float | None = None
    end_lon: float | None = None
    origin_label: str | None = None
    dest_label: str | None = None
    mode: str | None = None
    trip_kind: str | None = None
    start_ts: datetime | None = None
    end_ts: datetime | None = None
    api_eta_sec: int | None = None
    is_detour: bool | None = None
    source: str | None = None


class DetourUpdate(BaseModel):
    is_detour: bool


@app.get("/health")
def health() -> dict[str, str]:
    with get_conn() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/v1/places")
def create_place(
    place: PlaceCreate,
    user_id: Annotated[str, Depends(get_user_id)],
) -> dict:
    place_id = uuid4()
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                INSERT INTO places (place_id, user_id, label, lat, lng, radius_m, category)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING place_id, user_id, label, lat, lng, radius_m, category
                """,
                (
                    place_id,
                    user_id,
                    place.label,
                    place.lat,
                    place.lng,
                    place.radius_m,
                    place.category,
                ),
            )
            return cursor.fetchone()


@app.get("/v1/places")
def list_places(
    user_id: Annotated[str, Depends(get_user_id)],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT place_id, label, lat, lng, radius_m, category
                FROM places
                WHERE user_id = %s
                ORDER BY label, place_id
                LIMIT %s OFFSET %s
                """,
                (user_id, limit, offset),
            )
            return cursor.fetchall()


@app.post("/v1/trips")
def upsert_trip(
    trip: TripCreate,
    user_id: Annotated[str, Depends(get_user_id)],
) -> dict:
    if trip.start_ts.tzinfo is None or trip.start_ts.utcoffset() is None:
        raise HTTPException(status_code=422, detail="start_ts must include a timezone")
    if trip.end_ts.tzinfo is None or trip.end_ts.utcoffset() is None:
        raise HTTPException(status_code=422, detail="end_ts must include a timezone")

    duration_sec = int((trip.end_ts - trip.start_ts).total_seconds())
    if duration_sec <= 0:
        raise HTTPException(status_code=422, detail="end_ts must be after start_ts")

    mode = _normalize_mode(trip.mode)

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                INSERT INTO trips (
                    trip_id, user_id, origin_place_id, dest_place_id, trip_kind,
                    start_ts, end_ts, duration_sec, api_eta_sec, is_detour, source,
                    start_lat, start_lon, end_lat, end_lon, origin_label, dest_label, mode
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (trip_id) DO UPDATE SET
                    origin_place_id = EXCLUDED.origin_place_id,
                    dest_place_id = EXCLUDED.dest_place_id,
                    trip_kind = EXCLUDED.trip_kind,
                    start_ts = EXCLUDED.start_ts,
                    end_ts = EXCLUDED.end_ts,
                    duration_sec = EXCLUDED.duration_sec,
                    api_eta_sec = EXCLUDED.api_eta_sec,
                    is_detour = EXCLUDED.is_detour,
                    source = EXCLUDED.source,
                    start_lat = EXCLUDED.start_lat,
                    start_lon = EXCLUDED.start_lon,
                    end_lat = EXCLUDED.end_lat,
                    end_lon = EXCLUDED.end_lon,
                    origin_label = EXCLUDED.origin_label,
                    dest_label = EXCLUDED.dest_label,
                    mode = EXCLUDED.mode
                WHERE trips.user_id = EXCLUDED.user_id
                RETURNING trip_id, user_id, origin_place_id, dest_place_id,
                          trip_kind, start_ts, end_ts, duration_sec, api_eta_sec,
                          is_detour, source, start_lat, start_lon, end_lat, end_lon,
                          origin_label, dest_label, mode
                """,
                (
                    trip.trip_id,
                    user_id,
                    trip.origin_place_id,
                    trip.dest_place_id,
                    trip.trip_kind,
                    trip.start_ts,
                    trip.end_ts,
                    duration_sec,
                    trip.api_eta_sec,
                    trip.is_detour,
                    trip.source,
                    trip.start_lat,
                    trip.start_lon,
                    trip.end_lat,
                    trip.end_lon,
                    trip.origin_label,
                    trip.dest_label,
                    mode,
                ),
            )
            result = cursor.fetchone()
            if result is None:
                raise HTTPException(status_code=409, detail="trip_id belongs to another user")
            return result


@app.get("/v1/trips")
def list_trips(
    user_id: Annotated[str, Depends(get_user_id)],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT trip_id, origin_place_id, dest_place_id, trip_kind,
                       start_ts, end_ts, duration_sec, api_eta_sec, is_detour,
                       source, start_lat, start_lon, end_lat, end_lon,
                       origin_label, dest_label, mode
                FROM trips
                WHERE user_id = %s
                ORDER BY start_ts DESC, trip_id
                LIMIT %s OFFSET %s
                """,
                (user_id, limit, offset),
            )
            return cursor.fetchall()


@app.patch("/v1/trips/{trip_id}")
def update_trip(
    trip_id: str,
    update: TripUpdate,
    user_id: Annotated[str, Depends(get_user_id)],
) -> dict:
    updates = update.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=422, detail="at least one field is required")

    for field in ("trip_kind", "start_ts", "end_ts", "is_detour", "source"):
        if field in updates and updates[field] is None:
            raise HTTPException(status_code=422, detail=f"{field} cannot be null")

    if "mode" in updates:
        updates["mode"] = _normalize_mode(updates["mode"])

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT start_ts, end_ts
                FROM trips
                WHERE trip_id = %s AND user_id = %s
                FOR UPDATE
                """,
                (trip_id, user_id),
            )
            existing = cursor.fetchone()
            if existing is None:
                raise HTTPException(status_code=404, detail="trip not found")

            start_ts = updates.get("start_ts", existing["start_ts"])
            end_ts = updates.get("end_ts", existing["end_ts"])
            if start_ts.tzinfo is None or start_ts.utcoffset() is None:
                raise HTTPException(
                    status_code=422, detail="start_ts must include a timezone"
                )
            if end_ts.tzinfo is None or end_ts.utcoffset() is None:
                raise HTTPException(
                    status_code=422, detail="end_ts must include a timezone"
                )
            duration_sec = int((end_ts - start_ts).total_seconds())
            if duration_sec <= 0:
                raise HTTPException(
                    status_code=422, detail="end_ts must be after start_ts"
                )
            updates["duration_sec"] = duration_sec

            assignments = ", ".join(f"{field} = %s" for field in updates)
            values = (*updates.values(), trip_id, user_id)
            cursor.execute(
                f"""
                UPDATE trips
                SET {assignments}
                WHERE trip_id = %s AND user_id = %s
                RETURNING trip_id, user_id, origin_place_id, dest_place_id,
                          trip_kind, start_ts, end_ts, duration_sec, api_eta_sec,
                          is_detour, source, start_lat, start_lon, end_lat, end_lon,
                          origin_label, dest_label, mode
                """,
                values,
            )
            return cursor.fetchone()


@app.delete("/v1/trips/{trip_id}")
def delete_trip(
    trip_id: str,
    user_id: Annotated[str, Depends(get_user_id)],
) -> dict:
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT origin_place_id, dest_place_id, origin_label, dest_label,
                       start_lat, start_lon, end_lat, end_lon, mode
                FROM trips
                WHERE trip_id = %s AND user_id = %s
                FOR UPDATE
                """,
                (trip_id, user_id),
            )
            trip = cursor.fetchone()
            if trip is None:
                raise HTTPException(status_code=404, detail="trip not found")

            origin_key = _route_component(
                trip["origin_place_id"],
                trip["origin_label"],
                trip["start_lat"],
                trip["start_lon"],
            )
            dest_key = _route_component(
                trip["dest_place_id"],
                trip["dest_label"],
                trip["end_lat"],
                trip["end_lon"],
            )
            mode = _normalize_mode(trip["mode"])

            cursor.execute(
                """
                DELETE FROM trips
                WHERE trip_id = %s AND user_id = %s
                RETURNING trip_id
                """,
                (trip_id, user_id),
            )
            deleted_trip_id = cursor.fetchone()["trip_id"]

        from trainer import train_models

        training = train_models(conn, user_id=user_id, min_samples=5)
        route_retrained = any(
            artifact["route_key"]["origin_key"] == origin_key
            and artifact["route_key"]["dest_key"] == dest_key
            and artifact["route_key"]["mode"] == mode
            for artifact in training["artifacts"]
        )
        if origin_key is not None and dest_key is not None and not route_retrained:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE model_artifacts
                    SET is_active = false
                    WHERE user_id = %s AND origin_key = %s AND dest_key = %s
                      AND mode = %s AND is_active IS TRUE
                    """,
                    (user_id, origin_key, dest_key, mode),
                )

        return {
            "trip_id": deleted_trip_id,
            "deleted": True,
            "training": training,
            "route_retrained": route_retrained,
        }


@app.get("/v1/places/visited")
def get_visited_places(
    user_id: Annotated[str, Depends(get_user_id)],
) -> list[dict]:
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT
                    COALESCE(
                        dest_label,
                        ROUND(end_lat::numeric, 3)::text || ',' ||
                            ROUND(end_lon::numeric, 3)::text
                    ) AS label,
                    (ARRAY_AGG(end_lat ORDER BY end_ts DESC)
                        FILTER (WHERE end_lat IS NOT NULL))[1] AS end_lat,
                    (ARRAY_AGG(end_lon ORDER BY end_ts DESC)
                        FILTER (WHERE end_lon IS NOT NULL))[1] AS end_lon,
                    COUNT(*) AS visit_count,
                    MAX(end_ts) AS last_visited_ts
                FROM trips
                WHERE user_id = %s
                  AND (
                      dest_label IS NOT NULL
                      OR (end_lat IS NOT NULL AND end_lon IS NOT NULL)
                  )
                GROUP BY COALESCE(
                    dest_label,
                    ROUND(end_lat::numeric, 3)::text || ',' ||
                        ROUND(end_lon::numeric, 3)::text
                )
                ORDER BY last_visited_ts DESC
                """,
                (user_id,),
            )
            return cursor.fetchall()


@app.post("/v1/train")
def train(
    user_id: Annotated[str, Depends(get_user_id)],
    min_samples: int = Query(default=5, ge=1),
    all_users: bool = False,
) -> dict:
    from trainer import train_models

    if all_users:
        admin_user_ids = {
            configured_id.strip()
            for configured_id in os.environ.get("TRAINING_ADMIN_USER_IDS", "").split(",")
            if configured_id.strip()
        }
        if user_id not in admin_user_ids:
            raise HTTPException(
                status_code=403,
                detail="Only configured training administrators can train all users",
            )

    with get_conn() as conn:
        summary = train_models(
            conn,
            user_id=None if all_users else user_id,
            min_samples=min_samples,
        )
        conn.commit()
        return summary


@app.patch("/v1/trips/{trip_id}/detour")
def set_trip_detour(
    trip_id: str,
    update: DetourUpdate,
    user_id: Annotated[str, Depends(get_user_id)],
) -> dict:
    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                UPDATE trips
                SET is_detour = %s
                WHERE trip_id = %s AND user_id = %s
                RETURNING trip_id, is_detour
                """,
                (update.is_detour, trip_id, user_id),
            )
            result = cursor.fetchone()
            if result is None:
                raise HTTPException(status_code=404, detail="trip not found")
            return result


@app.get("/v1/recommendations")
def get_recommendation(
    origin_key: str,
    dest_key: str,
    target_arrival: Annotated[str, Query()],
    user_id: Annotated[str, Depends(get_user_id)],
    base_eta_sec: Annotated[int | None, Query(ge=0)] = None,
    mode: Annotated[str | None, Query()] = None,
) -> dict:
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", target_arrival) is None:
        raise HTTPException(
            status_code=422,
            detail="target_arrival must use HH:MM in 24-hour time",
        )

    normalized_mode = _normalize_mode(mode) if mode is not None else None
    artifact = None
    source = "model"
    baseline_sample_count = 0

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            if normalized_mode is not None:
                cursor.execute(
                    """
                    SELECT intercept, p80_spread_sec, sample_count, mode
                    FROM model_artifacts
                    WHERE user_id = %s AND origin_key = %s AND dest_key = %s
                      AND mode = %s AND is_active = true
                    ORDER BY trained_at DESC, id DESC
                    LIMIT 1
                    """,
                    (user_id, origin_key, dest_key, normalized_mode),
                )
                artifact = cursor.fetchone()
                if artifact is not None:
                    source = "model"

            if artifact is None:
                # Warm fallback to the latest active artifact on this route across modes
                cursor.execute(
                    """
                    SELECT intercept, p80_spread_sec, sample_count, mode
                    FROM model_artifacts
                    WHERE user_id = %s AND origin_key = %s AND dest_key = %s
                      AND is_active = true
                    ORDER BY trained_at DESC, id DESC
                    LIMIT 1
                    """,
                    (user_id, origin_key, dest_key),
                )
                artifact = cursor.fetchone()
                if artifact is not None:
                    source = "model_fallback"

            if artifact is None:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Insufficient trip history: no active route model is "
                        "available; at least 5 eligible trips are required"
                    ),
                )
            if artifact["sample_count"] < 5:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Insufficient trip history: the route model has "
                        f"{artifact['sample_count']} trips; at least 5 are required"
                    ),
                )

            baseline_source = "request"
            if base_eta_sec is None:
                baseline_source = "trip_median"
                baseline_mode = normalized_mode or (
                    artifact["mode"] if artifact else "car"
                )
                cursor.execute(
                    """
                    SELECT
                        percentile_cont(0.5) WITHIN GROUP (
                            ORDER BY api_eta_sec
                        ) AS base_eta_sec,
                        COUNT(*) AS sample_count
                    FROM trips
                    WHERE user_id = %s
                      AND COALESCE(
                            origin_place_id::text,
                            NULLIF(BTRIM(origin_label), ''),
                            CASE
                                WHEN start_lat IS NOT NULL AND start_lon IS NOT NULL
                                THEN ROUND(start_lat::numeric, 3)::text || ',' ||
                                     ROUND(start_lon::numeric, 3)::text
                            END
                          ) = %s
                      AND COALESCE(
                            dest_place_id::text,
                            NULLIF(BTRIM(dest_label), ''),
                            CASE
                                WHEN end_lat IS NOT NULL AND end_lon IS NOT NULL
                                THEN ROUND(end_lat::numeric, 3)::text || ',' ||
                                     ROUND(end_lon::numeric, 3)::text
                            END
                          ) = %s
                      AND mode = %s
                      AND end_ts IS NOT NULL
                      AND api_eta_sec > 0
                      AND is_detour IS NOT TRUE
                    """,
                    (user_id, origin_key, dest_key, baseline_mode),
                )
                baseline = cursor.fetchone()
                baseline_sample_count = baseline["sample_count"]
                if baseline["base_eta_sec"] is None:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "No stored ETA is available for this route and mode; "
                            "provide base_eta_sec"
                        ),
                    )
                base_eta_sec = round(float(baseline["base_eta_sec"]))

    residual_sec = float(artifact["intercept"])
    predicted_eta_sec = max(0, round(base_eta_sec + residual_sec))
    p80_spread_sec = float(artifact["p80_spread_sec"])
    p80_eta_sec = max(0, round(predicted_eta_sec + p80_spread_sec))
    arrival_minutes = int(target_arrival[:2]) * 60 + int(target_arrival[3:])
    departure_minutes = (arrival_minutes - (p80_eta_sec + 59) // 60) % (24 * 60)
    recommendation = {
        "origin_key": origin_key,
        "dest_key": dest_key,
        "mode": normalized_mode or artifact["mode"],
        "matched_mode": artifact["mode"],
        "target_arrival": target_arrival,
        "recommended_departure": (
            f"{departure_minutes // 60:02d}:{departure_minutes % 60:02d}"
        ),
        "base_eta_sec": base_eta_sec,
        "residual_sec": residual_sec,
        "predicted_eta_sec": predicted_eta_sec,
        "p80_eta_sec": p80_eta_sec,
        "base_eta_source": baseline_source,
        "baseline_sample_count": baseline_sample_count,
        "sample_count": artifact["sample_count"],
        "source": source,
    }
    return recommendation
