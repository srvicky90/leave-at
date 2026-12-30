CREATE TABLE places (
    place_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    label TEXT NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    lng DOUBLE PRECISION NOT NULL,
    radius_m INT NOT NULL DEFAULT 200,
    category TEXT NOT NULL DEFAULT 'commute'
);

CREATE TABLE trips (
    trip_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    origin_place_id UUID NULL,
    dest_place_id UUID NULL,
    trip_kind TEXT NOT NULL DEFAULT 'general',
    start_ts TIMESTAMPTZ NOT NULL,
    end_ts TIMESTAMPTZ NOT NULL,
    duration_sec INT NOT NULL,
    api_eta_sec INT NULL,
    is_detour BOOLEAN NOT NULL DEFAULT false,
    source TEXT NOT NULL DEFAULT 'geofence',
    start_lat DOUBLE PRECISION NULL,
    start_lon DOUBLE PRECISION NULL,
    end_lat DOUBLE PRECISION NULL,
    end_lon DOUBLE PRECISION NULL,
    origin_label TEXT NULL,
    dest_label TEXT NULL,
    mode TEXT NOT NULL DEFAULT 'car'
);

CREATE TABLE model_artifacts (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    origin_key TEXT NOT NULL,
    dest_key TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'car',
    coef_json JSONB NOT NULL,
    intercept DOUBLE PRECISION NOT NULL,
    p80_spread_sec DOUBLE PRECISION NOT NULL,
    sample_count INT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT true,
    trained_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_trips_user_places_start
    ON trips (user_id, origin_place_id, dest_place_id, start_ts);

CREATE INDEX idx_model_artifacts_user_route_active
    ON model_artifacts (user_id, origin_key, dest_key, is_active);
