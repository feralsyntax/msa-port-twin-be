# Simulation Engine

## Purpose

Simulate vessel arrivals, channel access, berth allocation, berth service, and departures to support port congestion analysis and operational decision-making.

The engine produces deterministic planning estimates. It is not an official navigation, pilotage, or maritime safety system.

## Inputs

### Vessel and berth inputs

- Simulation duration in hours.
- Expected vessel arrivals and arrival interval, or configured stochastic arrivals.
- Average service duration or configured service-time distribution.
- Available berths.
- Vessel length and draft.
- Berth maximum vessel length and draft.
- Vessel-type priorities, when configured.

### Crane inputs

- Available crane count.
- Maximum cranes allocated to an individual vessel.

### Optional channel inputs

- `channel_capacity`: maximum number of vessels simultaneously occupying the shared channel.
- `channel_length_nm`: assumed channel transit distance in nautical miles.
- `nominal_piloting_speed_schedule`: optional periods specifying nominal speed in knots.

Channel simulation is enabled only when the channel capacity and channel length are configured. Scenarios without these settings retain the legacy simulation behaviour.

## Processing

### Without channel constraints

1. Generate vessel arrival times.
2. Identify compatible berths.
3. Assign vessels to compatible berths according to availability.
4. Queue vessels when berths are unavailable.
5. Calculate service, waiting, departure, and turnaround times.
6. Aggregate the results.

### With channel constraints

1. Generate vessel arrivals.
2. Request access to the shared channel capacity pool.
3. Queue vessels when all channel slots are occupied.
4. Determine transit speed using the configured speed schedule at channel-entry time.
5. Use a fallback speed of 6 knots when no schedule period covers the entry time.
6. Calculate inbound transit duration from channel distance and selected speed.
7. After inbound transit, allocate a compatible berth and begin service when available.
8. After berth service completes, request the same shared channel capacity pool for outbound transit.
9. Release the berth after outbound channel transit completes.
10. Record channel occupancy and aggregate channel waiting metrics.

Inbound and outbound transits both consume channel capacity. They are scheduled chronologically in the same event simulation, not added as a post-processing adjustment.

The configured channel length is applied independently to each inbound and outbound transit.

## Outputs

### Vessel-level results

- Vessel identifier and arrival hour.
- Assigned berth, if any.
- Service start and service duration.
- Departure hour, representing berth service completion.
- Berth waiting time.
- Vessel status and reason when service cannot be completed.
- Allocated cranes and crane identifiers, when applicable.
- `channel_wait_hours`: inbound channel waiting time.
- `channel_entry_hour`: inbound channel entry time.
- `channel_exit_hour`: inbound channel exit time.

The three channel fields are nullable and are included in channel-enabled results. They are omitted from legacy results.

### Channel-level results

- Hourly `channel_occupancy` timeline, recording the number of vessels occupying the channel at each whole simulation hour.
- `average_channel_wait_hours`.
- `max_channel_wait_hours`.

Aggregate channel waiting metrics include both inbound and outbound channel waits. Vessel-level channel waiting fields describe inbound waiting only.

Baseline and optimised policies use the same configured channel capacity and channel assumptions. Their occupancy timelines and metrics are persisted separately.

### Simulation summary

- Total scheduled arrivals.
- Vessels served.
- Vessels waiting at the end.
- Vessels still in service at the end.
- Average berth waiting time.
- Average turnaround time.
- Berth utilization during the simulation horizon.

## Assumptions

- Simulation execution is deterministic for the same inputs and random seed.
- Configured arrival and service assumptions represent planning scenarios, not live operational measurements.
- Each berth serves one vessel at a time.
- Vessel length and draft determine berth compatibility.
- Berths are assumed available at simulation hour zero unless configuration states otherwise.
- Channel capacity is a shared limit for inbound and outbound transits.
- Channel transit duration is calculated as distance in nautical miles divided by nominal speed in knots.
- The fallback nominal speed is 6 knots.
- The configured speed schedule is selected using channel-entry time; gaps use the fallback speed.
- The same configured channel length is used for inbound and outbound transits.
- `departure_hour` retains its existing meaning: completion of berth service. Outbound transit completion is represented separately by channel occupancy and berth availability.

## Limitations and omissions

- The channel is represented as one shared capacity pool, not as separate directional lanes or spatial channel segments.
- The model does not represent vessel overtaking, passing restrictions, detailed traffic separation, or geometric vessel interactions.
- Channel distance and nominal speed are simplified assumptions; actual speed may vary with vessel characteristics, weather, currents, pilotage rules, and operational restrictions.
- The model does not calculate under-keel clearance or determine navigational safety.
- The hourly occupancy timeline is a sampled view of reservations, not a continuous tracking feed.
- The model does not ingest live channel-control instructions or guarantee real-world berth availability.
- Marine predictions are not automatically converted into safe piloting speeds.
- Results are decision-support estimates and require validation against port operational data and practitioner knowledge.

## Architecture

The simulation engine performs calculations independently of Django views and database queries. Django loads scenario data, calls the engine, and persists simulation runs and result records.

The engine can be tested independently from the API and persistence layers.
