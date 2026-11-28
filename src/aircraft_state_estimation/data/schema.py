"""Canonical state-vector schema shared by all data sources."""

SCHEMA_VERSION = "1.0.0"

# OpenSky's archive and state_vectors_data4 currently use these names. Keeping
# aliases here makes source-specific differences explicit and easy to extend.
COLUMN_ALIASES = {
    "time": "timestamp_s",
    "timestamp": "timestamp_s",
    "lat": "latitude_deg",
    "latitude": "latitude_deg",
    "lon": "longitude_deg",
    "longitude": "longitude_deg",
    "baroaltitude": "baro_altitude_m",
    "baro_altitude": "baro_altitude_m",
    "geoaltitude": "geo_altitude_m",
    "geo_altitude": "geo_altitude_m",
    "velocity": "ground_speed_mps",
    "ground_speed": "ground_speed_mps",
    "heading": "heading_deg",
    "true_track": "heading_deg",
    "vertrate": "vertical_rate_mps",
    "vertical_rate": "vertical_rate_mps",
    "onground": "on_ground",
    "lastposupdate": "last_position_update_s",
    "last_position_update": "last_position_update_s",
    "lastcontact": "last_contact_s",
    "last_contact": "last_contact_s",
}

REQUIRED_INPUT_COLUMNS = {
    "timestamp_s",
    "icao24",
    "latitude_deg",
    "longitude_deg",
}

OPTIONAL_CANONICAL_COLUMNS = {
    "callsign",
    "baro_altitude_m",
    "geo_altitude_m",
    "ground_speed_mps",
    "heading_deg",
    "vertical_rate_mps",
    "on_ground",
    "alert",
    "spi",
    "squawk",
    "last_position_update_s",
    "last_contact_s",
}

NUMERIC_COLUMNS = (
    "timestamp_s",
    "latitude_deg",
    "longitude_deg",
    "baro_altitude_m",
    "geo_altitude_m",
    "ground_speed_mps",
    "heading_deg",
    "vertical_rate_mps",
    "last_position_update_s",
    "last_contact_s",
)

STRING_COLUMNS = ("icao24", "callsign", "squawk")
BOOLEAN_COLUMNS = ("on_ground", "alert", "spi")

CANONICAL_COLUMNS = (
    "timestamp_s",
    "datetime_utc",
    "icao24",
    "callsign",
    "latitude_deg",
    "longitude_deg",
    "baro_altitude_m",
    "geo_altitude_m",
    "ground_speed_mps",
    "heading_deg",
    "vertical_rate_mps",
    "on_ground",
    "alert",
    "spi",
    "squawk",
    "last_position_update_s",
    "last_contact_s",
    "position_age_s",
    "contact_age_s",
    "source",
    "source_file",
    "source_member",
    "schema_version",
)

QUALITY_FLAGS = (
    "flag_invalid_timestamp",
    "flag_invalid_icao24",
    "flag_invalid_coordinates",
    "flag_missing_position",
    "flag_invalid_heading",
    "flag_negative_speed",
    "flag_excessive_ground_speed",
    "flag_excessive_vertical_rate",
    "flag_future_position_update",
    "flag_future_contact",
    "flag_stale_position",
    "flag_stale_contact",
    "flag_duplicate_aircraft_timestamp",
)
