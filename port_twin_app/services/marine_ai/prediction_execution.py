import logging
import math
import time
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from django.conf import settings
from django.contrib.gis.geos import Point
from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from port_twin_app.models import MarineCondition, MarinePrediction
from port_twin_app.services.marine_ai.contracts import (
    MarineForecastConfig,
    MarineGrid,
    MarinePredictionRequest,
)
from port_twin_app.services.marine_ai.django_service import (
    get_configured_marine_inference_service,
)

logger = logging.getLogger(__name__)

SAFE_ERROR_MESSAGE = "Marine prediction failed. Check server logs for details."

CONDITION_SOURCE = "ai_prediction"
CONDITION_SAMPLE_FRACTIONS = (
    (0.25, 0.25),
    (0.75, 0.25),
    (0.50, 0.50),
    (0.25, 0.75),
    (0.75, 0.75),
)


def _build_prediction_request(prediction):
    """Reconstruct and validate the stored inference request."""

    validated_inputs = prediction.input_data["validated_inputs"]

    grid_fields = (
        "west",
        "south",
        "east",
        "north",
        "nx",
        "ny",
        "crs",
    )

    grid_data = {
        field: prediction.grid[field]
        for field in grid_fields
        if field in prediction.grid
    }

    return MarinePredictionRequest(
        grid=MarineGrid(**grid_data),
        forecast=MarineForecastConfig(**prediction.forecast),
        **validated_inputs,
    )


def _decimal_value(value, decimal_places):
    """Convert a finite numeric value into a database-safe Decimal."""

    number = float(value)

    if not math.isfinite(number):
        raise ValueError("Cannot persist a non-finite marine condition value.")

    quantum = Decimal("1").scaleb(-decimal_places)

    return Decimal(str(number)).quantize(
        quantum,
        rounding=ROUND_HALF_UP,
    )


def _forecast_start_time(forecast):
    """Return the configured forecast start as an aware datetime."""

    value = forecast["start_time"]

    if isinstance(value, datetime):
        start_time = value
    else:
        start_time = parse_datetime(str(value))

    if start_time is None:
        raise ValueError("Prediction forecast has an invalid start_time.")

    if timezone.is_naive(start_time):
        raise ValueError("Prediction forecast start_time must include a timezone.")

    return start_time


def _representative_grid_indices(nx, ny):
    """Return up to five distinct representative (y, x) grid indices."""

    if nx < 1 or ny < 1:
        raise ValueError("Prediction grid dimensions must be positive.")

    indices = []

    for x_fraction, y_fraction in CONDITION_SAMPLE_FRACTIONS:
        x_index = round(x_fraction * (nx - 1))
        y_index = round(y_fraction * (ny - 1))
        index = (y_index, x_index)

        if index not in indices:
            indices.append(index)

    return indices


def _persist_prediction_conditions(prediction, result):
    """Persist representative grid conditions for every forecast step."""

    grid = prediction.grid
    forecast = prediction.forecast

    nx = int(grid["nx"])
    ny = int(grid["ny"])
    step_seconds = int(forecast["step_seconds"])
    start_time = _forecast_start_time(forecast)

    if step_seconds <= 0:
        raise ValueError("Forecast step_seconds must be positive.")

    indices = _representative_grid_indices(nx, ny)

    water_levels = result.water_level_m
    current_u = result.current_u_ms
    current_v = result.current_v_ms

    if not (len(water_levels) == len(current_u) == len(current_v)):
        raise ValueError("Prediction output arrays have different step counts.")

    records_persisted = 0

    for step_index, (water_frame, u_frame, v_frame) in enumerate(
        zip(water_levels, current_u, current_v)
    ):
        recorded_at = start_time + timezone.timedelta(seconds=step_index * step_seconds)

        for y_index, x_index in indices:
            try:
                water_level = float(water_frame[y_index][x_index])
                u_value = float(u_frame[y_index][x_index])
                v_value = float(v_frame[y_index][x_index])
            except (IndexError, TypeError) as exc:
                raise ValueError(
                    "Prediction output dimensions do not match the configured grid."
                ) from exc

            if not all(
                math.isfinite(value) for value in (water_level, u_value, v_value)
            ):
                continue

            longitude = float(grid["west"]) + x_index * (
                float(grid["east"]) - float(grid["west"])
            ) / max(nx - 1, 1)
            latitude = float(grid["south"]) + y_index * (
                float(grid["north"]) - float(grid["south"])
            ) / max(ny - 1, 1)

            current_speed = math.hypot(u_value, v_value)

            # Direction convention: clockwise from north, flow-towards.
            current_direction = math.degrees(math.atan2(u_value, v_value)) % 360.0

            MarineCondition.objects.update_or_create(
                source=CONDITION_SOURCE,
                recorded_at=recorded_at,
                location=Point(longitude, latitude, srid=4326),
                defaults={
                    "water_level": _decimal_value(water_level, 3),
                    "current_speed": _decimal_value(current_speed, 3),
                    "current_direction": _decimal_value(current_direction, 2),
                    "wind_speed": None,
                },
            )

            records_persisted += 1

    logger.info(
        "Persisted AI marine conditions: prediction_id=%s records=%s",
        prediction.pk,
        records_persisted,
    )

    return records_persisted


def execute_marine_prediction(prediction_id):
    """Execute a pending marine prediction and persist its outcome."""

    with transaction.atomic():
        prediction = MarinePrediction.objects.select_for_update().get(pk=prediction_id)

        if prediction.status != MarinePrediction.Status.PENDING:
            return prediction

        prediction.status = MarinePrediction.Status.RUNNING
        prediction.save(update_fields=["status"])

    try:
        request = _build_prediction_request(prediction)
        profile_snapshot = prediction.input_data.get("model_profile", {})
        profile_id = profile_snapshot.get("profile_id")

        if not profile_id:
            raise ValueError(
                "Prediction does not contain a pinned marine AI model profile."
            )

        service = get_configured_marine_inference_service(profile_id=profile_id)

        inference_started = time.perf_counter()
        result = service.predict(request)
        inference_seconds = time.perf_counter() - inference_started

        result.validate_against(request)

        result_data = {
            "water_level_m": result.water_level_m,
            "current_u_ms": result.current_u_ms,
            "current_v_ms": result.current_v_ms,
            "status": result.status,
        }

        with transaction.atomic():
            prediction = MarinePrediction.objects.select_for_update().get(
                pk=prediction_id
            )

            prediction.result_data = result_data
            prediction.model_version = result.model_version
            prediction.contract_version = result.contract_version
            prediction.prediction_mode = getattr(service, "prediction_mode", "residual")
            prediction.error_message = ""
            prediction.inference_seconds = inference_seconds
            prediction.inference_backend = settings.MARINE_AI_BACKEND

            _persist_prediction_conditions(prediction, result)

            prediction.status = MarinePrediction.Status.COMPLETED
            prediction.save(
                update_fields=[
                    "result_data",
                    "model_version",
                    "contract_version",
                    "prediction_mode",
                    "status",
                    "error_message",
                    "inference_seconds",
                    "inference_backend",
                ]
            )

        return prediction

    except Exception as exc:
        logger.error(
            "Marine prediction failed: prediction_id=%s exception_type=%s",
            prediction_id,
            type(exc).__name__,
        )

        with transaction.atomic():
            prediction = MarinePrediction.objects.select_for_update().get(
                pk=prediction_id
            )

            prediction.status = MarinePrediction.Status.FAILED
            prediction.error_message = SAFE_ERROR_MESSAGE
            prediction.save(update_fields=["status", "error_message"])

        raise
