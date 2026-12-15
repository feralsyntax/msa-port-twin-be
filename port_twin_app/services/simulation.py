import heapq
import math
from dataclasses import dataclass
from decimal import Decimal
from numbers import Real


@dataclass(frozen=True)
class SimulationVessel:
    """Minimal vessel data required by the simulation engine."""

    vessel_id: str
    length: float
    draft: float
    arrival_hour: float | None = None
    vessel_type: str = "unknown"
    service_time_hours: float | None = None


@dataclass(frozen=True)
class SimulationBerth:
    """A berth and the vessel dimensions it can accommodate."""

    berth_id: str
    max_vessel_length: float
    max_vessel_draft: float


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for one queueing simulation."""

    duration_hours: float
    expected_arrivals: int
    arrival_interval_hours: float | None
    service_time_hours: float
    vessel_type_priorities: dict[str, int] | None = None
    available_cranes: int = 4
    max_cranes_per_vessel: int = 2
    channel_capacity: int | None = None
    channel_length_nm: float | None = None
    nominal_piloting_speed_schedule: tuple | None = None


@dataclass(frozen=True)
class VesselSimulationResult:
    """Simulated outcome for an individual vessel."""

    vessel_id: str
    arrival_hour: float
    berth_id: str | None
    service_start_hour: float | None
    departure_hour: float | None
    waiting_hours: float | None
    status: str
    reason: str | None = None
    service_time_hours: float | None = None
    service_order: int | None = None
    allocated_cranes: int = 0
    allocated_crane_ids: tuple[int, ...] = ()
    channel_wait_hours: float | None = None
    channel_entry_hour: float | None = None
    channel_exit_hour: float | None = None


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregated results for a simulation run."""

    total_arrivals: int
    vessels_served: int
    vessels_waiting: int
    vessels_in_service: int
    average_waiting_hours: float
    average_turnaround_hours: float
    berth_utilization_percent: float


@dataclass(frozen=True)
class SimulationOutput:
    """Complete output from a simulation run."""

    vessel_results: tuple[VesselSimulationResult, ...]
    summary: SimulationSummary
    baseline_output: "SimulationOutput | None" = None
    channel_occupancy: tuple | None = None
    average_channel_wait_hours: float | None = None
    max_channel_wait_hours: float | None = None


def _is_finite_number(value: object) -> bool:
    """Return whether a value is a finite real number, excluding booleans."""

    return (
        isinstance(value, (Real, Decimal))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_identifier(value: object, entity: str) -> None:
    """Validate a vessel or berth identifier."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{entity} identifiers must be non-empty strings.")


def _validate_simulation_inputs(
    vessels: list[SimulationVessel],
    berths: list[SimulationBerth],
    config: SimulationConfig,
) -> None:
    """Validate shared simulation inputs."""

    positive_config_values = {
        "Simulation duration": config.duration_hours,
        "Service time": config.service_time_hours,
    }

    for name, value in positive_config_values.items():
        if not _is_finite_number(value) or value <= 0:
            raise ValueError(f"{name} must be a finite number greater than zero.")

    interval = config.arrival_interval_hours

    if interval is not None and (not _is_finite_number(interval) or interval < 0):
        raise ValueError(
            "Arrival interval must be a finite number greater than or equal to zero."
        )

    if interval is None and any(vessel.arrival_hour is None for vessel in vessels):
        raise ValueError(
            "Every vessel must have an explicit arrival hour when no arrival "
            "interval is configured."
        )

    for vessel in vessels:
        if vessel.arrival_hour is not None and (
            not _is_finite_number(vessel.arrival_hour) or vessel.arrival_hour < 0
        ):
            raise ValueError(
                "Vessel arrival hours must be finite numbers greater than "
                "or equal to zero."
            )

    if isinstance(config.expected_arrivals, bool) or not isinstance(
        config.expected_arrivals, int
    ):
        raise ValueError("Expected arrivals must be an integer.")  # noqa: TRY004

    if config.expected_arrivals < 0:
        raise ValueError("Expected arrivals cannot be negative.")

    if config.expected_arrivals > len(vessels):
        raise ValueError(
            "The number of expected arrivals cannot exceed the supplied vessels."
        )

    vessel_ids = [vessel.vessel_id for vessel in vessels]

    for vessel_id in vessel_ids:
        _validate_identifier(vessel_id, "Vessel")

    if len(vessel_ids) != len(set(vessel_ids)):
        raise ValueError("Vessel identifiers must be unique.")

    for vessel in vessels:
        if (
            not _is_finite_number(vessel.length)
            or not _is_finite_number(vessel.draft)
            or vessel.length <= 0
            or vessel.draft <= 0
        ):
            raise ValueError(
                "Vessel length and draft must be finite numbers greater than zero."
            )

        if not isinstance(vessel.vessel_type, str) or not vessel.vessel_type.strip():
            raise ValueError("Vessel types must be non-empty strings.")

        if vessel.service_time_hours is not None and (
            not _is_finite_number(vessel.service_time_hours)
            or vessel.service_time_hours <= 0
        ):
            raise ValueError(
                "Vessel service times must be finite numbers greater than zero."
            )

    priorities = config.vessel_type_priorities

    if priorities is not None:
        if not isinstance(priorities, dict):
            raise ValueError("Vessel type priorities must be a dictionary.")

        for vessel_type, priority in priorities.items():
            if not isinstance(vessel_type, str) or not vessel_type.strip():
                raise ValueError("Priority vessel types must be non-empty strings.")

            if (
                isinstance(priority, bool)
                or not isinstance(priority, int)
                or priority < 0
            ):
                raise ValueError(
                    "Vessel type priorities must be non-negative integers."
                )

    berth_ids = [berth.berth_id for berth in berths]

    for berth_id in berth_ids:
        _validate_identifier(berth_id, "Berth")

    if len(berth_ids) != len(set(berth_ids)):
        raise ValueError("Berth identifiers must be unique.")

    for berth in berths:
        if (
            not _is_finite_number(berth.max_vessel_length)
            or not _is_finite_number(berth.max_vessel_draft)
            or berth.max_vessel_length <= 0
            or berth.max_vessel_draft <= 0
        ):
            raise ValueError(
                "Berth capacity limits must be finite numbers greater than zero."
            )


_CHANNEL_FALLBACK_SPEED_KNOTS = 6.0


def _channel_enabled(config: SimulationConfig) -> bool:
    return config.channel_capacity is not None or config.channel_length_nm is not None


def _validate_channel_config(config: SimulationConfig) -> None:
    """Validate channel settings and the optional piloting speed schedule."""

    if config.channel_capacity is None and config.channel_length_nm is None:
        return

    if config.channel_capacity is None or config.channel_length_nm is None:
        raise ValueError(
            "Channel capacity and channel length must be configured together."
        )

    if (
        isinstance(config.channel_capacity, bool)
        or not isinstance(config.channel_capacity, int)
        or config.channel_capacity < 1
    ):
        raise ValueError("Channel capacity must be a positive integer.")

    if not _is_finite_number(config.channel_length_nm) or config.channel_length_nm <= 0:
        raise ValueError("Channel length must be a finite number greater than zero.")

    for period in config.nominal_piloting_speed_schedule or ():
        if isinstance(period, dict):
            start = period.get("start_hour")
            end = period.get("end_hour")
            speed = period.get("speed_knots")
        else:
            start = getattr(period, "start_hour", None)
            end = getattr(period, "end_hour", None)
            speed = getattr(period, "speed_knots", None)

        if (
            not _is_finite_number(start)
            or not _is_finite_number(end)
            or start < 0
            or end <= start
        ):
            raise ValueError(
                "Piloting speed schedule periods must have valid start and end hours."
            )

        if not _is_finite_number(speed) or speed <= 0:
            raise ValueError(
                "Piloting speed schedule speeds must be finite numbers greater than zero."
            )


def _channel_speed_at(hour: float, config: SimulationConfig) -> float:
    """Return the scheduled speed at entry time, or the fallback speed."""

    for period in config.nominal_piloting_speed_schedule or ():
        if isinstance(period, dict):
            start = period["start_hour"]
            end = period["end_hour"]
            speed = period["speed_knots"]
        else:
            start = period.start_hour
            end = period.end_hour
            speed = period.speed_knots

        if start <= hour < end:
            return float(speed)

    return _CHANNEL_FALLBACK_SPEED_KNOTS


def _channel_transit_duration(
    entry_hour: float,
    config: SimulationConfig,
) -> float:
    """Calculate transit duration in hours from nautical miles and knots."""

    return float(config.channel_length_nm) / _channel_speed_at(
        entry_hour,
        config,
    )


def _channel_occupancy_timeline(
    reservations: list[tuple[float, float]],
    duration_hours: float,
) -> tuple[dict[str, float | int], ...]:
    """Return channel occupancy at each whole simulation hour."""

    return tuple(
        {
            "hour": float(hour),
            "vessels_in_channel": sum(
                start <= hour < end for start, end in reservations
            ),
        }
        for hour in range(math.ceil(duration_hours))
    )


def _incompatibility_reason(
    vessel: SimulationVessel,
    berths: list[SimulationBerth],
) -> str:
    if not berths:
        return "No berths are configured."

    length_fits = any(vessel.length <= berth.max_vessel_length for berth in berths)
    draft_fits = any(vessel.draft <= berth.max_vessel_draft for berth in berths)

    if not length_fits:
        return "Vessel length exceeds all berth limits."

    if not draft_fits:
        return "Vessel draft exceeds all berth limits."

    return "No single berth can accommodate both the vessel's length and draft."


def _run_channel_simulation(
    vessels: list[SimulationVessel],
    berths: list[SimulationBerth],
    config: SimulationConfig,
    policy: str,
) -> SimulationOutput:
    """
    Run a chronological simulation with shared inbound/outbound channel capacity.

    The event queue ensures that outbound channel requests are not reserved
    before their service-completion events actually occur.
    """

    _validate_channel_config(config)

    priorities = config.vessel_type_priorities or {}
    horizon = float(config.duration_hours)
    capacity = int(config.channel_capacity)

    arrivals = []

    for index, vessel in enumerate(vessels[: config.expected_arrivals]):
        arrival = (
            float(vessel.arrival_hour)
            if vessel.arrival_hour is not None
            else index * float(config.arrival_interval_hours)
        )

        if arrival < horizon:
            arrivals.append((arrival, index, vessel))

    arrivals.sort(key=lambda item: (item[0], item[1]))

    # Events: (time, sequence, event_type, payload).
    events = []
    event_sequence = 0

    def schedule(time: float, event_type: str, payload: dict) -> None:
        nonlocal event_sequence
        event_sequence += 1
        heapq.heappush(
            events,
            (time, event_sequence, event_type, payload),
        )

    for arrival, index, vessel in arrivals:
        schedule(
            arrival,
            "arrival",
            {"index": index, "vessel": vessel, "arrival": arrival},
        )

    berth_available_at = {berth.berth_id: 0.0 for berth in berths}
    crane_available_at = {crane_id: 0.0 for crane_id in range(config.available_cranes)}

    # Channel requests are FIFO by request time, then insertion sequence.
    channel_queue = []
    channel_active = 0
    channel_reservations: list[tuple[float, float]] = []
    channel_waits = []

    # Vessels that have exited the inbound channel and await berth allocation.
    berth_queue = []

    results: dict[int, dict] = {}
    service_order = 0

    total_waiting = 0.0
    waiting_count = 0
    total_turnaround = 0.0
    completed_count = 0
    occupied_hours = 0.0

    def request_channel(
        index: int,
        vessel: SimulationVessel,
        requested_hour: float,
        direction: str,
        berth_id: str | None = None,
    ) -> None:
        channel_queue.append(
            {
                "index": index,
                "vessel": vessel,
                "requested": requested_hour,
                "direction": direction,
                "berth_id": berth_id,
                "sequence": len(channel_queue),
            }
        )
        channel_queue.sort(key=lambda item: (item["requested"], item["sequence"]))

    def dispatch_channel(now: float) -> None:
        """Start queued transits while capacity is available."""

        nonlocal channel_active

        while channel_queue and channel_active < capacity:
            request = channel_queue.pop(0)
            entry = max(now, request["requested"])
            duration = _channel_transit_duration(entry, config)
            exit_hour = entry + duration

            channel_active += 1
            channel_reservations.append((entry, exit_hour))

            wait = entry - request["requested"]
            channel_waits.append(wait)

            schedule(
                exit_hour,
                "channel_exit",
                {
                    **request,
                    "entry": entry,
                    "exit": exit_hour,
                    "wait": wait,
                },
            )

    def queue_berth_candidate(
        index: int,
        vessel: SimulationVessel,
        arrival: float,
        inbound_entry: float,
        inbound_exit: float,
        inbound_wait: float,
    ) -> None:
        berth_queue.append(
            {
                "index": index,
                "vessel": vessel,
                "arrival": arrival,
                "inbound_entry": inbound_entry,
                "inbound_exit": inbound_exit,
                "inbound_wait": inbound_wait,
            }
        )
        berth_queue.sort(
            key=lambda item: (
                priorities.get(item["vessel"].vessel_type, 0),
                item["arrival"],
                item["index"],
            )
        )

    def dispatch_berths(now: float) -> None:
        """Allocate free berths to eligible vessels in the waiting queue."""

        nonlocal service_order
        nonlocal total_waiting
        nonlocal waiting_count
        nonlocal occupied_hours

        for berth in sorted(berths, key=lambda item: item.berth_id):
            if berth_available_at[berth.berth_id] > now:
                continue

            candidates = [
                item
                for item in berth_queue
                if (
                    item["vessel"].length <= berth.max_vessel_length
                    and item["vessel"].draft <= berth.max_vessel_draft
                )
            ]

            if not candidates:
                continue

            candidate = min(
                candidates,
                key=lambda item: (
                    priorities.get(item["vessel"].vessel_type, 0),
                    item["arrival"],
                    item["index"],
                ),
            )

            vessel = candidate["vessel"]
            index = candidate["index"]
            arrival = candidate["arrival"]

            one_crane_service_time = (
                vessel.service_time_hours
                if vessel.service_time_hours is not None
                else config.service_time_hours
            )

            if policy == "optimised":
                allocation_candidates = []

                for crane_count in range(
                    1,
                    config.max_cranes_per_vessel + 1,
                ):
                    available = sorted(
                        crane_available_at.items(),
                        key=lambda item: (item[1], item[0]),
                    )[:crane_count]

                    crane_start = max(
                        available[-1][1],
                        now,
                    )
                    service_time = one_crane_service_time / crane_count
                    service_start = crane_start
                    completion = service_start + service_time

                    allocation_candidates.append(
                        (
                            completion,
                            service_start,
                            crane_count,
                            available,
                            service_time,
                        )
                    )

                (
                    completion,
                    service_start,
                    crane_count,
                    allocated_cranes,
                    service_time,
                ) = min(
                    allocation_candidates,
                    key=lambda item: item[:3],
                )

                crane_ids = tuple(crane_id for crane_id, _ in allocated_cranes)

                for crane_id in crane_ids:
                    crane_available_at[crane_id] = completion
            else:
                service_time = one_crane_service_time
                service_start = now
                completion = service_start + service_time
                crane_count = 0
                crane_ids = ()

            berth_queue.remove(candidate)

            # The berth remains occupied until the outbound transit exits.
            berth_available_at[berth.berth_id] = math.inf

            vessel_waiting = service_start - arrival
            if service_start < horizon:
                total_waiting += vessel_waiting
                waiting_count += 1

            occupied_hours += max(
                0.0,
                min(completion, horizon) - max(service_start, 0.0),
            )

            service_order += 1

            results[index] = {
                "vessel_id": vessel.vessel_id,
                "arrival_hour": arrival,
                "berth_id": berth.berth_id,
                "service_start_hour": service_start,
                "departure_hour": completion,
                "waiting_hours": vessel_waiting,
                "status": ("completed" if completion <= horizon else "in_service"),
                "reason": None,
                "service_time_hours": service_time,
                "service_order": service_order,
                "allocated_cranes": crane_count,
                "allocated_crane_ids": crane_ids,
                "channel_wait_hours": candidate["inbound_wait"],
                "channel_entry_hour": candidate["inbound_entry"],
                "channel_exit_hour": candidate["inbound_exit"],
            }

            schedule(
                completion,
                "service_complete",
                {
                    "index": index,
                    "vessel": vessel,
                    "berth_id": berth.berth_id,
                    "completion": completion,
                },
            )

    # Process the event queue chronologically.
    while events:
        now = events[0][0]

        # Process all events at this exact simulation time before dispatching.
        current_events = []
        while events and events[0][0] == now:
            current_events.append(heapq.heappop(events))

        for _, _, event_type, payload in current_events:
            if event_type == "arrival":
                index = payload["index"]
                vessel = payload["vessel"]
                arrival = payload["arrival"]

                if not any(
                    vessel.length <= berth.max_vessel_length
                    and vessel.draft <= berth.max_vessel_draft
                    for berth in berths
                ):
                    results[index] = {
                        "vessel_id": vessel.vessel_id,
                        "arrival_hour": arrival,
                        "berth_id": None,
                        "service_start_hour": None,
                        "departure_hour": None,
                        "waiting_hours": None,
                        "status": "incompatible_berth",
                        "reason": _incompatibility_reason(vessel, berths),
                        "service_time_hours": None,
                        "service_order": None,
                        "allocated_cranes": 0,
                        "allocated_crane_ids": (),
                        "channel_wait_hours": None,
                        "channel_entry_hour": None,
                        "channel_exit_hour": None,
                    }
                else:
                    request_channel(index, vessel, arrival, "inbound")

            elif event_type == "channel_exit":
                channel_active -= 1

                if payload["direction"] == "inbound":
                    queue_berth_candidate(
                        payload["index"],
                        payload["vessel"],
                        payload["requested"],
                        payload["entry"],
                        payload["exit"],
                        payload["wait"],
                    )
                else:
                    berth_available_at[payload["berth_id"]] = payload["exit"]

            elif event_type == "service_complete":
                request_channel(
                    payload["index"],
                    payload["vessel"],
                    payload["completion"],
                    "outbound",
                    berth_id=payload["berth_id"],
                )

        dispatch_channel(now)
        dispatch_berths(now)

    # Any vessels still waiting for channel entry or berth allocation at the
    # end of the event queue are recorded as waiting at the horizon.
    for request in channel_queue:
        index = request["index"]
        vessel = request["vessel"]
        arrival = request["requested"]

        results[index] = {
            "vessel_id": vessel.vessel_id,
            "arrival_hour": arrival,
            "berth_id": None,
            "service_start_hour": None,
            "departure_hour": None,
            "waiting_hours": max(0.0, horizon - arrival),
            "status": "waiting",
            "reason": None,
            "service_time_hours": None,
            "service_order": None,
            "allocated_cranes": 0,
            "allocated_crane_ids": (),
            "channel_wait_hours": None,
            "channel_entry_hour": None,
            "channel_exit_hour": None,
        }

    for candidate in berth_queue:
        index = candidate["index"]
        vessel = candidate["vessel"]
        arrival = candidate["arrival"]

        results[index] = {
            "vessel_id": vessel.vessel_id,
            "arrival_hour": arrival,
            "berth_id": None,
            "service_start_hour": None,
            "departure_hour": None,
            "waiting_hours": max(0.0, horizon - arrival),
            "status": "waiting",
            "reason": None,
            "service_time_hours": None,
            "service_order": None,
            "allocated_cranes": 0,
            "allocated_crane_ids": (),
            "channel_wait_hours": candidate["inbound_wait"],
            "channel_entry_hour": candidate["inbound_entry"],
            "channel_exit_hour": candidate["inbound_exit"],
        }

    # Complete service and turnaround metrics from the recorded results.
    for result in results.values():
        if result["status"] == "completed":
            completed_count += 1
            total_turnaround += result["departure_hour"] - result["arrival_hour"]

    ordered_results = tuple(
        VesselSimulationResult(**results[index]) for index in sorted(results)
    )

    total_berth_hours = horizon * len(berths)

    summary = SimulationSummary(
        total_arrivals=len(ordered_results),
        vessels_served=completed_count,
        vessels_waiting=sum(result.status == "waiting" for result in ordered_results),
        vessels_in_service=sum(
            result.status == "in_service" for result in ordered_results
        ),
        average_waiting_hours=(total_waiting / waiting_count if waiting_count else 0.0),
        average_turnaround_hours=(
            total_turnaround / completed_count if completed_count else 0.0
        ),
        berth_utilization_percent=(
            occupied_hours / total_berth_hours * 100 if total_berth_hours else 0.0
        ),
    )

    return SimulationOutput(
        vessel_results=ordered_results,
        summary=summary,
        channel_occupancy=_channel_occupancy_timeline(
            channel_reservations,
            horizon,
        ),
        average_channel_wait_hours=(
            sum(channel_waits) / len(channel_waits) if channel_waits else 0.0
        ),
        max_channel_wait_hours=max(channel_waits, default=0.0),
    )


def run_crane_aware_simulation(
    vessels: list[SimulationVessel],
    berths: list[SimulationBerth],
    config: SimulationConfig,
    policy: str = "optimised",
) -> SimulationOutput:
    """Simulate vessel allocation with limited, shared crane capacity."""

    if policy not in {"baseline", "optimised"}:
        raise ValueError("Policy must be 'baseline' or 'optimised'.")

    _validate_simulation_inputs(vessels, berths, config)

    for name, value in (
        ("Available cranes", config.available_cranes),
        ("Maximum cranes per vessel", config.max_cranes_per_vessel),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    if config.max_cranes_per_vessel > config.available_cranes:
        raise ValueError("Maximum cranes per vessel cannot exceed available cranes.")

    if _channel_enabled(config):
        return _run_channel_simulation(
            vessels,
            berths,
            config,
            policy,
        )

    # Preserve the original baseline policy when channel settings are absent.
    if policy == "baseline":
        return run_simulation(vessels, berths, config)

    berth_available_at = {berth.berth_id: 0.0 for berth in berths}
    crane_available_at = {crane_id: 0.0 for crane_id in range(config.available_cranes)}

    arrivals = []

    for index, vessel in enumerate(vessels[: config.expected_arrivals]):
        arrival_hour = (
            vessel.arrival_hour
            if vessel.arrival_hour is not None
            else index * config.arrival_interval_hours
        )

        if arrival_hour < config.duration_hours:
            arrivals.append((arrival_hour, index, vessel))

    arrivals.sort(key=lambda item: (item[0], item[1]))

    results = {}
    waiting = []
    arrival_position = 0
    service_order = 0

    total_waiting = 0.0
    waiting_count = 0
    total_turnaround = 0.0
    completed_count = 0
    occupied_hours = 0.0
    current_time = 0.0

    def compatible(vessel, berth):
        return (
            vessel.length <= berth.max_vessel_length
            and vessel.draft <= berth.max_vessel_draft
        )

    def incompatibility_reason(vessel):
        return _incompatibility_reason(vessel, berths)

    priorities = config.vessel_type_priorities or {}

    while arrival_position < len(arrivals) or waiting:
        if current_time >= config.duration_hours:
            break

        while (
            arrival_position < len(arrivals)
            and arrivals[arrival_position][0] <= current_time
        ):
            arrival_hour, index, vessel = arrivals[arrival_position]
            arrival_position += 1

            if not any(compatible(vessel, berth) for berth in berths):
                results[index] = VesselSimulationResult(
                    vessel_id=vessel.vessel_id,
                    arrival_hour=arrival_hour,
                    berth_id=None,
                    service_start_hour=None,
                    departure_hour=None,
                    waiting_hours=None,
                    status="incompatible_berth",
                    reason=incompatibility_reason(vessel),
                )
            else:
                waiting.append((arrival_hour, index, vessel))

        free_berths = sorted(
            (
                berth
                for berth in berths
                if berth_available_at[berth.berth_id] <= current_time
            ),
            key=lambda berth: berth.berth_id,
        )

        for berth in free_berths:
            candidates = [item for item in waiting if compatible(item[2], berth)]

            if not candidates:
                continue

            arrival_hour, index, vessel = min(
                candidates,
                key=lambda item: (
                    priorities.get(item[2].vessel_type, 0),
                    item[0],
                    item[1],
                ),
            )

            one_crane_service_time = (
                vessel.service_time_hours
                if vessel.service_time_hours is not None
                else config.service_time_hours
            )

            allocation_candidates = []

            for crane_count in range(1, config.max_cranes_per_vessel + 1):
                available_cranes = sorted(
                    crane_available_at.items(),
                    key=lambda item: (item[1], item[0]),
                )[:crane_count]

                crane_start = available_cranes[-1][1]

                service_start = max(
                    current_time,
                    arrival_hour,
                    berth_available_at[berth.berth_id],
                    crane_start,
                )

                service_time = one_crane_service_time / crane_count
                departure = service_start + service_time

                if service_start >= config.duration_hours:
                    continue

                allocation_candidates.append(
                    (
                        (departure, service_start, crane_count),
                        crane_count,
                        available_cranes,
                        service_start,
                        service_time,
                        departure,
                    )
                )

            if not allocation_candidates:
                continue

            (
                _,
                crane_count,
                allocated_cranes,
                service_start,
                service_time,
                departure,
            ) = min(
                allocation_candidates,
                key=lambda candidate: candidate[0],
            )

            waiting.remove((arrival_hour, index, vessel))
            berth_available_at[berth.berth_id] = departure

            for crane_id, _ in allocated_cranes:
                crane_available_at[crane_id] = departure

            vessel_waiting = service_start - arrival_hour

            occupied_hours += max(
                0.0,
                min(departure, config.duration_hours) - max(service_start, 0.0),
            )

            if service_start < config.duration_hours:
                total_waiting += vessel_waiting
                waiting_count += 1

            if departure <= config.duration_hours:
                status = "completed"
                total_turnaround += departure - arrival_hour
                completed_count += 1
            elif service_start < config.duration_hours:
                status = "in_service"
            else:
                status = "waiting"

            service_order += 1

            results[index] = VesselSimulationResult(
                vessel_id=vessel.vessel_id,
                arrival_hour=arrival_hour,
                berth_id=berth.berth_id,
                service_start_hour=service_start,
                departure_hour=departure,
                waiting_hours=vessel_waiting,
                status=status,
                service_time_hours=service_time,
                service_order=service_order,
                allocated_cranes=crane_count,
                allocated_crane_ids=tuple(crane_id for crane_id, _ in allocated_cranes),
            )

        next_events = []

        if arrival_position < len(arrivals):
            next_events.append(arrivals[arrival_position][0])

        if waiting:
            for berth in berths:
                if berth_available_at[berth.berth_id] > current_time and any(
                    compatible(item[2], berth) for item in waiting
                ):
                    next_events.append(berth_available_at[berth.berth_id])

            if any(
                available_at > current_time
                for available_at in crane_available_at.values()
            ):
                next_events.extend(
                    available_at
                    for available_at in crane_available_at.values()
                    if available_at > current_time
                )

        if not next_events:
            break

        current_time = min(next_events)

        if current_time >= config.duration_hours:
            break

    for arrival_hour, index, vessel in arrivals[arrival_position:]:
        if not any(compatible(vessel, berth) for berth in berths):
            results[index] = VesselSimulationResult(
                vessel_id=vessel.vessel_id,
                arrival_hour=arrival_hour,
                berth_id=None,
                service_start_hour=None,
                departure_hour=None,
                waiting_hours=None,
                status="incompatible_berth",
                reason=incompatibility_reason(vessel),
            )
        else:
            results[index] = VesselSimulationResult(
                vessel_id=vessel.vessel_id,
                arrival_hour=arrival_hour,
                berth_id=None,
                service_start_hour=None,
                departure_hour=None,
                waiting_hours=config.duration_hours - arrival_hour,
                status="waiting",
            )

    for arrival_hour, index, vessel in waiting:
        results[index] = VesselSimulationResult(
            vessel_id=vessel.vessel_id,
            arrival_hour=arrival_hour,
            berth_id=None,
            service_start_hour=None,
            departure_hour=None,
            waiting_hours=config.duration_hours - arrival_hour,
            status="waiting",
        )

    ordered_results = tuple(results[index] for index in sorted(results))
    total_berth_hours = config.duration_hours * len(berths)

    summary = SimulationSummary(
        total_arrivals=len(ordered_results),
        vessels_served=completed_count,
        vessels_waiting=sum(result.status == "waiting" for result in ordered_results),
        vessels_in_service=sum(
            result.status == "in_service" for result in ordered_results
        ),
        average_waiting_hours=(total_waiting / waiting_count if waiting_count else 0.0),
        average_turnaround_hours=(
            total_turnaround / completed_count if completed_count else 0.0
        ),
        berth_utilization_percent=(
            occupied_hours / total_berth_hours * 100 if total_berth_hours else 0.0
        ),
    )

    return SimulationOutput(
        vessel_results=ordered_results,
        summary=summary,
    )


def _run_priority_simulation(
    vessels: list[SimulationVessel],
    berths: list[SimulationBerth],
    config: SimulationConfig,
) -> SimulationOutput:
    """Run the simulation using vessel-type priorities."""

    priorities = config.vessel_type_priorities or {}
    arrivals = []

    for index, vessel in enumerate(vessels[: config.expected_arrivals]):
        arrival_hour = (
            vessel.arrival_hour
            if vessel.arrival_hour is not None
            else index * config.arrival_interval_hours
        )

        if arrival_hour < config.duration_hours:
            arrivals.append((arrival_hour, index, vessel))

    arrivals.sort(key=lambda item: (item[0], item[1]))

    results: dict[int, VesselSimulationResult] = {}
    waiting: list[tuple[float, int, SimulationVessel]] = []
    berth_available_at = {berth.berth_id: 0.0 for berth in berths}
    service_order = 0

    def compatible(
        vessel: SimulationVessel,
        berth: SimulationBerth,
    ) -> bool:
        return (
            vessel.length <= berth.max_vessel_length
            and vessel.draft <= berth.max_vessel_draft
        )

    def incompatibility_reason(vessel: SimulationVessel) -> str:
        return _incompatibility_reason(vessel, berths)

    total_waiting = 0.0
    waiting_count = 0
    total_turnaround = 0.0
    completed_count = 0
    occupied_hours = 0.0

    current_time = 0.0
    arrival_position = 0

    while arrival_position < len(arrivals) or waiting:
        while (
            arrival_position < len(arrivals)
            and arrivals[arrival_position][0] <= current_time
        ):
            arrival_hour, index, vessel = arrivals[arrival_position]
            arrival_position += 1

            if not any(compatible(vessel, berth) for berth in berths):
                results[index] = VesselSimulationResult(
                    vessel_id=vessel.vessel_id,
                    arrival_hour=arrival_hour,
                    berth_id=None,
                    service_start_hour=None,
                    departure_hour=None,
                    waiting_hours=None,
                    status="incompatible_berth",
                    reason=incompatibility_reason(vessel),
                )
            else:
                waiting.append((arrival_hour, index, vessel))

        free_berths = sorted(
            (
                berth
                for berth in berths
                if berth_available_at[berth.berth_id] <= current_time
            ),
            key=lambda berth: berth.berth_id,
        )

        for berth in free_berths:
            candidates = [item for item in waiting if compatible(item[2], berth)]

            if not candidates:
                continue

            arrival_hour, index, vessel = min(
                candidates,
                key=lambda item: (
                    priorities.get(item[2].vessel_type, 0),
                    item[0],
                    item[1],
                ),
            )

            waiting.remove((arrival_hour, index, vessel))

            service_time = (
                vessel.service_time_hours
                if vessel.service_time_hours is not None
                else config.service_time_hours
            )

            service_start = max(current_time, arrival_hour)
            departure = service_start + service_time
            vessel_waiting = service_start - arrival_hour

            service_order += 1
            berth_available_at[berth.berth_id] = departure

            occupied_hours += max(
                0.0,
                min(departure, config.duration_hours) - max(service_start, 0.0),
            )

            if service_start < config.duration_hours:
                total_waiting += vessel_waiting
                waiting_count += 1

            if departure <= config.duration_hours:
                status = "completed"
                total_turnaround += departure - arrival_hour
                completed_count += 1
            elif service_start < config.duration_hours:
                status = "in_service"
            else:
                status = "waiting"
                vessel_waiting = config.duration_hours - arrival_hour

            results[index] = VesselSimulationResult(
                vessel_id=vessel.vessel_id,
                arrival_hour=arrival_hour,
                berth_id=berth.berth_id,
                service_start_hour=service_start,
                departure_hour=departure,
                waiting_hours=vessel_waiting,
                status=status,
                service_time_hours=service_time,
                service_order=service_order,
            )

        next_events = []

        if arrival_position < len(arrivals):
            next_events.append(arrivals[arrival_position][0])

        if waiting:
            for berth in berths:
                if berth_available_at[berth.berth_id] > current_time and any(
                    compatible(item[2], berth) for item in waiting
                ):
                    next_events.append(berth_available_at[berth.berth_id])

        if not next_events:
            break

        current_time = min(next_events)

    for arrival_hour, index, vessel in waiting:
        results[index] = VesselSimulationResult(
            vessel_id=vessel.vessel_id,
            arrival_hour=arrival_hour,
            berth_id=None,
            service_start_hour=None,
            departure_hour=None,
            waiting_hours=config.duration_hours - arrival_hour,
            status="waiting",
        )

    ordered_results = tuple(results[index] for index in sorted(results))
    total_berth_hours = config.duration_hours * len(berths)

    summary = SimulationSummary(
        total_arrivals=len(ordered_results),
        vessels_served=completed_count,
        vessels_waiting=sum(result.status == "waiting" for result in ordered_results),
        vessels_in_service=sum(
            result.status == "in_service" for result in ordered_results
        ),
        average_waiting_hours=(total_waiting / waiting_count if waiting_count else 0.0),
        average_turnaround_hours=(
            total_turnaround / completed_count if completed_count else 0.0
        ),
        berth_utilization_percent=(
            occupied_hours / total_berth_hours * 100 if total_berth_hours else 0.0
        ),
    )

    return SimulationOutput(
        vessel_results=ordered_results,
        summary=summary,
    )


def run_simulation(
    vessels: list[SimulationVessel],
    berths: list[SimulationBerth],
    config: SimulationConfig,
) -> SimulationOutput:
    """Simulate vessel arrivals and allocation to compatible berths."""

    _validate_simulation_inputs(vessels, berths, config)

    if _channel_enabled(config):
        return _run_channel_simulation(
            vessels,
            berths,
            config,
            "baseline",
        )

    if config.vessel_type_priorities:
        return _run_priority_simulation(vessels, berths, config)

    berth_available_at = {berth.berth_id: 0.0 for berth in berths}

    results: list[VesselSimulationResult] = []

    total_waiting = 0.0
    waiting_count = 0
    total_turnaround = 0.0
    completed_count = 0
    occupied_hours = 0.0

    for index, vessel in enumerate(vessels[: config.expected_arrivals]):
        arrival_hour = (
            vessel.arrival_hour
            if vessel.arrival_hour is not None
            else index * config.arrival_interval_hours
        )

        if arrival_hour >= config.duration_hours:
            break

        compatible_berths = [
            berth
            for berth in berths
            if vessel.length <= berth.max_vessel_length
            and vessel.draft <= berth.max_vessel_draft
        ]

        if not compatible_berths:
            if not berths:
                reason = "No berths are configured."
            else:
                reasons = []

                length_fits_some_berth = any(
                    vessel.length <= berth.max_vessel_length for berth in berths
                )
                draft_fits_some_berth = any(
                    vessel.draft <= berth.max_vessel_draft for berth in berths
                )

                if not length_fits_some_berth:
                    reasons.append("Vessel length exceeds all berth limits.")

                if not draft_fits_some_berth:
                    reasons.append("Vessel draft exceeds all berth limits.")

                if length_fits_some_berth and draft_fits_some_berth:
                    reasons.append(
                        "No single berth can accommodate both the vessel's "
                        "length and draft."
                    )

                reason = " ".join(reasons)

            results.append(
                VesselSimulationResult(
                    vessel_id=vessel.vessel_id,
                    arrival_hour=arrival_hour,
                    berth_id=None,
                    service_start_hour=None,
                    departure_hour=None,
                    waiting_hours=None,
                    status="incompatible_berth",
                    reason=reason,
                )
            )
            continue

        berth = min(
            compatible_berths,
            key=lambda item: (
                max(
                    berth_available_at[item.berth_id],
                    arrival_hour,
                ),
                item.berth_id,
            ),
        )

        service_start = max(
            berth_available_at[berth.berth_id],
            arrival_hour,
        )

        service_time = (
            vessel.service_time_hours
            if vessel.service_time_hours is not None
            else config.service_time_hours
        )

        if not _is_finite_number(service_time) or service_time <= 0:
            raise ValueError(
                "Vessel service times must be finite numbers greater than zero."
            )

        departure = service_start + service_time
        waiting = service_start - arrival_hour

        if service_start >= config.duration_hours:
            waiting = config.duration_hours - arrival_hour

        berth_available_at[berth.berth_id] = departure

        occupied_hours += max(
            0.0,
            min(departure, config.duration_hours) - max(service_start, 0.0),
        )

        if service_start < config.duration_hours:
            total_waiting += waiting
            waiting_count += 1

        if departure <= config.duration_hours:
            status = "completed"
            total_turnaround += departure - arrival_hour
            completed_count += 1
        elif service_start < config.duration_hours:
            status = "in_service"
        else:
            status = "waiting"

        results.append(
            VesselSimulationResult(
                vessel_id=vessel.vessel_id,
                arrival_hour=arrival_hour,
                berth_id=berth.berth_id,
                service_start_hour=service_start,
                departure_hour=departure,
                waiting_hours=waiting,
                status=status,
                service_time_hours=service_time,
                service_order=index + 1,
            )
        )

    horizon = config.duration_hours
    total_berth_hours = horizon * len(berths)

    summary = SimulationSummary(
        total_arrivals=len(results),
        vessels_served=completed_count,
        vessels_waiting=sum(result.status == "waiting" for result in results),
        vessels_in_service=sum(result.status == "in_service" for result in results),
        average_waiting_hours=(total_waiting / waiting_count if waiting_count else 0.0),
        average_turnaround_hours=(
            total_turnaround / completed_count if completed_count else 0.0
        ),
        berth_utilization_percent=(
            occupied_hours / total_berth_hours * 100 if total_berth_hours else 0.0
        ),
    )

    return SimulationOutput(
        vessel_results=tuple(results),
        summary=summary,
    )
