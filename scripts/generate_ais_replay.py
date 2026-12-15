"""Generate a deterministic, synthetic 24-hour Mombasa AIS replay dataset."""

from __future__ import annotations

import argparse
import math
import random
from datetime import UTC, datetime, timedelta
from functools import reduce
from operator import xor
from pathlib import Path

from pyais.encode import encode_dict

SAMPLE_INTERVAL_MINUTES = 15
SAMPLES_PER_VESSEL = 24 * 60 // SAMPLE_INTERVAL_MINUTES + 1

# Demonstration coordinates are constrained to the project's APPROACHES
# bounding box. They are not surveyed routes or navigational guidance.
VESSEL_TRACKS = [
    {
        "mmsi": 600000001,
        "route": [
            (39.82, -3.93),
            (39.79, -3.96),
            (39.75, -3.99),
            (39.70, -4.02),
            (39.66, -4.05),
        ],
        "mode": "arrival",
    },
    {
        "mmsi": 600000002,
        "route": [
            (39.84, -3.94),
            (39.80, -3.97),
            (39.76, -4.00),
            (39.71, -4.02),
            (39.66, -4.04),
        ],
        "mode": "arrival",
    },
    {
        "mmsi": 600000003,
        "route": [
            (39.81, -3.92),
            (39.78, -3.96),
            (39.74, -3.99),
            (39.70, -4.01),
            (39.67, -4.03),
        ],
        "mode": "arrival",
    },
    {
        "mmsi": 600000004,
        "route": [
            (39.83, -3.95),
            (39.79, -3.98),
            (39.75, -4.01),
            (39.70, -4.04),
            (39.65, -4.05),
        ],
        "mode": "arrival",
    },
    {"mmsi": 600000005, "route": [(39.74, -4.12)], "mode": "anchor"},
    {"mmsi": 600000006, "route": [(39.77, -4.08)], "mode": "anchor"},
    {"mmsi": 600000007, "route": [(39.73, -4.16)], "mode": "anchor"},
    {"mmsi": 600000008, "route": [(39.79, -4.02)], "mode": "anchor"},
    {
        "mmsi": 600000009,
        "route": [
            (39.58, -4.20),
            (39.64, -4.15),
            (39.70, -4.10),
            (39.76, -4.05),
            (39.82, -3.99),
        ],
        "mode": "transit",
    },
    {
        "mmsi": 600000010,
        "route": [
            (39.82, -4.20),
            (39.77, -4.15),
            (39.72, -4.10),
            (39.67, -4.05),
            (39.62, -4.00),
        ],
        "mode": "transit",
    },
    {
        "mmsi": 600000011,
        "route": [
            (39.60, -3.96),
            (39.65, -3.99),
            (39.70, -4.02),
            (39.75, -4.05),
            (39.80, -4.08),
        ],
        "mode": "transit",
    },
    {
        "mmsi": 600000012,
        "route": [
            (39.84, -4.16),
            (39.79, -4.12),
            (39.74, -4.08),
            (39.69, -4.04),
            (39.64, -4.00),
        ],
        "mode": "transit",
    },
]


def interpolate_route(
    route: list[tuple[float, float]],
    progress: float,
) -> tuple[float, float]:
    """Interpolate a position along a sequence of longitude/latitude points."""
    if len(route) == 1:
        return route[0]

    progress = min(max(progress, 0.0), 1.0)
    scaled = progress * (len(route) - 1)
    segment = min(int(scaled), len(route) - 2)
    fraction = scaled - segment

    start_lon, start_lat = route[segment]
    end_lon, end_lat = route[segment + 1]

    return (
        start_lon + (end_lon - start_lon) * fraction,
        start_lat + (end_lat - start_lat) * fraction,
    )


def distance_and_bearing(
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, float]:
    """Return approximate distance in nautical miles and bearing in degrees."""
    lon1, lat1 = map(math.radians, start)
    lon2, lat2 = map(math.radians, end)

    delta_lon = lon2 - lon1
    delta_lat = lat2 - lat1

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    distance_nm = 3440.065 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    y = math.sin(delta_lon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(
        delta_lon
    )
    bearing = (math.degrees(math.atan2(y, x)) + 360) % 360

    return distance_nm, bearing


def make_tagged_sentence(sentence: str, timestamp: datetime) -> str:
    """Attach an NMEA tag block carrying the receiver timestamp."""
    content = f"c:{int(timestamp.timestamp())}"
    checksum = reduce(xor, content.encode("ascii"), 0)
    return f"\\{content}*{checksum:02X}\\{sentence}"


def generate_records(
    start: datetime,
    seed: int,
) -> list[tuple[datetime, int, str]]:
    """Generate chronologically ordered AIS messages for the demo fleet."""
    rng = random.Random(seed)
    records = []

    for vessel in VESSEL_TRACKS:
        route = vessel["route"]
        mode = vessel["mode"]
        previous_position = route[0]

        for sample in range(SAMPLES_PER_VESSEL):
            timestamp = start + timedelta(minutes=sample * SAMPLE_INTERVAL_MINUTES)
            progress = sample / (SAMPLES_PER_VESSEL - 1)

            if mode == "anchor":
                position = route[0]
                speed = 0.0
                course = 0.0
                status = 1
            else:
                route_progress = (
                    min(progress / 0.8, 1.0) if mode == "arrival" else progress
                )
                position = interpolate_route(route, route_progress)

                distance_nm, course = distance_and_bearing(previous_position, position)
                elapsed_hours = SAMPLE_INTERVAL_MINUTES / 60
                speed = min(distance_nm / elapsed_hours, 20.0)
                if mode == "arrival" and route_progress >= 1.0:
                    speed = 0.0
                status = 0

            # Small deterministic variation avoids identical synthetic tracks.
            if mode != "anchor" and speed > 0:
                speed = max(0.0, speed + rng.uniform(-0.15, 0.15))

            message = encode_dict(
                {
                    "type": 1,
                    "mmsi": vessel["mmsi"],
                    "lat": position[1],
                    "lon": position[0],
                    "speed": speed,
                    "course": course,
                    "heading": int(round(course)) % 360,
                    "status": status,
                    "second": timestamp.second,
                }
            )

            for sentence in message:
                records.append(
                    (
                        timestamp,
                        vessel["mmsi"],
                        make_tagged_sentence(sentence, timestamp),
                    )
                )

            previous_position = position

    records.sort(key=lambda record: (record[0], record[1]))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/ais/mombasa_demo_replay.nmea"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start",
        default="2026-01-01T00:00:00Z",
        help="UTC start timestamp in ISO-8601 format.",
    )
    args = parser.parse_args()

    start = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    if start.tzinfo is None:
        parser.error("--start must include a timezone.")

    start = start.astimezone(UTC)
    records = generate_records(start, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(record[2] for record in records) + "\n",
        encoding="ascii",
    )

    print(f"Generated {len(records)} AIS messages.")
    print(f"Vessels: {len(VESSEL_TRACKS)}")
    print(
        f"Coverage: {start.isoformat()} to {(start + timedelta(hours=24)).isoformat()}"
    )
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
