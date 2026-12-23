import uuid

from django.contrib.gis.db import models as gis_models
from django.db import models


class Vessel(models.Model):
    """
    Defines vessel identity and physical characteristics
    """

    class VesselType(models.TextChoices):
        CONTAINER = "container", "Container Ship"
        TANKER = "tanker", "Tanker"
        BULK_CARRIER = "bulk_carrier", "Bulk Carrier"
        GENERAL_CARGO = "general_cargo", "General Cargo"
        PASSENGER = "passenger", "Passenger"
        OTHER = "other", "Other"
        UNKNOWN = "unknown", "Unknown"

    class Source(models.TextChoices):
        AIS = "ais", "AIS"
        FRONTEND = "frontend", "Frontend"
        DEMO = "demo", "Demo"

    id = models.UUIDField(
        primary_key=True, default=uuid.uuid4, unique=True, editable=False
    )
    berth = models.OneToOneField(
        "Berth",
        on_delete=models.SET_NULL,
        related_name="assigned_vessel",
        null=True,
        blank=True,
    )
    name = models.CharField(max_length=255)
    # International Maritime Organization number
    imo_number = models.CharField(max_length=12, unique=True, blank=True, null=True)
    # Maritime Mobile Service Identity
    mmsi = models.CharField(max_length=9, unique=True, blank=True, null=True)
    vessel_type = models.CharField(
        max_length=20, choices=VesselType.choices, default=VesselType.UNKNOWN
    )
    length_overall = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        blank=True,
        null=True,
        help_text="Vessel length in metres.",
    )
    width = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        blank=True,
        null=True,
        help_text="Vessel width in metres.",
    )
    # Vessel draft is the vertical distance between the waterline and the lowest point of the vessel's hull
    draft = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        blank=True,
        null=True,
        help_text="Vessel draft in metres.",
    )
    source = models.CharField(
        max_length=16,
        choices=Source.choices,
        default=Source.FRONTEND,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]  # noqa: RUF012

    def __str__(self):
        return self.name


class VesselPosition(models.Model):
    """
    Connects vessels to their geographical positions using PostGIS
    """

    class Source(models.TextChoices):
        MANUAL = "manual", "Manual"
        AIS = "ais", "AIS"
        DEMO = "demo", "Demo"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    vessel = models.ForeignKey(
        "Vessel", on_delete=models.CASCADE, related_name="position_history"
    )
    source = models.CharField(
        max_length=10,
        choices=Source.choices,
        default=Source.MANUAL,
        db_index=True,
    )
    position = gis_models.PointField(geography=True, srid=4326)
    speed_over_ground = models.DecimalField(
        max_digits=6,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Vessel speed in knots.",
    )
    course_over_ground = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Vessel course in degrees.",
    )
    recorded_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-recorded_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["vessel", "recorded_at"]),
        ]

    def __str__(self):
        return f"{self.vessel.name} at {self.recorded_at}"


class AISMessageReceipt(models.Model):
    """Tracks processed AIS messages to prevent duplicate ingestion."""

    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
    )
    source = models.CharField(max_length=50)
    fingerprint = models.CharField(max_length=64)
    received_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=["source", "fingerprint"],
                name="unique_ais_message_receipt",
            ),
        ]
        indexes = [  # noqa: RUF012
            models.Index(fields=["received_at"]),
        ]

    def __str__(self):
        return f"{self.source}: {self.fingerprint}"


class Berth(models.Model):
    """
    Stores port berths and their operational characteristics.

    A berth is a designated location in a port where a vessel can dock for loading, unloading, and other operations.

    Berth data will help simulate which vessels can be accommodated, assign vessels to suitable berths, and estimate waiting times.
    """

    class OperationalStatus(models.TextChoices):
        ACTIVE = "active", "Active"
        INACTIVE = "inactive", "Inactive"
        MAINTENANCE = "maintenance", "Under Maintenance"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=100, unique=True)
    location = gis_models.PointField(geography=True, srid=4326, null=True, blank=True)
    max_vessel_length = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        null=True,
        help_text="Maximum vessel length in metres.",
    )
    max_vessel_draft = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Maximum permitted vessel draft in metres.",
    )
    status = models.CharField(
        max_length=20,
        choices=OperationalStatus.choices,
        default=OperationalStatus.ACTIVE,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]  # noqa: RUF012

    def __str__(self):
        return self.name


class MarineCondition(models.Model):
    """
    Stores observed and predicted marine conditions
    """

    class DataSource(models.TextChoices):
        OBSERVED = "observed", "Observed"
        AI_PREDICTION = "ai_prediction", "AI Prediction"
        EXTERNAL = "external", "External Data Source"
        DEMO = "demo", "Demonstration Data"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    location = gis_models.PointField(geography=True, srid=4326)
    recorded_at = models.DateTimeField(
        help_text="Time the conditions apply to or were observed."
    )
    water_level = models.DecimalField(
        max_digits=7,
        decimal_places=3,
        null=True,
        blank=True,
        help_text="Water level relative to a documented reference datum, in metres.",
    )
    current_speed = models.DecimalField(
        max_digits=6,
        decimal_places=3,
        null=True,
        blank=True,
        help_text="Current speed in metres per second.",
    )
    current_direction = models.DecimalField(
        max_digits=6,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Current direction in degrees.",
    )
    wind_speed = models.DecimalField(
        max_digits=6,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Wind speed in metres per second.",
    )
    source = models.CharField(
        max_length=20, choices=DataSource.choices, default=DataSource.DEMO
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-recorded_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["recorded_at", "source"]),
        ]

    def __str__(self):
        return f"{self.source} marine condition at {self.recorded_at}"


class Scenario(models.Model):
    """
    Stores configuration for a port simulation scenario.

    A scenario represents a set of assumptions and parameters for a port simulation.

    It will help answer questions such as:
    - What happens to a vessel waiting times if arrivals increase?
    - How would congestion change if a berth becomes unavailable?
    - How might marine conditions affect vessel movement through the channel?
    """

    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        READY = "ready", "Ready"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    parameters = models.JSONField(
        default=dict, help_text="Configuration values used by the simulation."
    )
    status = models.CharField(
        max_length=10, choices=Status.choices, default=Status.DRAFT
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]  # noqa: RUF012

    def __str__(self):
        return self.name


class SimulationRun(models.Model):
    """
    Tracks an individual execution of a simulation scenario.

    While a Scenario stores the configuration for a simulation, a SimulationRun represents one actual execution of that configuration.
    """

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    scenario = models.ForeignKey(
        Scenario, on_delete=models.PROTECT, related_name="runs"
    )
    status = models.CharField(
        max_length=10, choices=Status.choices, default=Status.PENDING
    )
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    error_message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["status", "created_at"]),
        ]

    def __str__(self):
        return f"{self.scenario.name} - {self.status}"


class SimulationResult(models.Model):
    """
    Stores the outputs produced by a simulation run.

    It will give the front-end data to display vessel waiting times, queue lengths, berth allocations, and AI-generated marine predictions.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    simulation_run = models.ForeignKey(
        SimulationRun, on_delete=models.CASCADE, related_name="results"
    )
    result_type = models.CharField(
        max_length=50,
        help_text="Category of result, such as queue, berth allocation, or marine prediction.",
    )
    data = models.JSONField(
        default=dict, help_text="Structured output produced by the simulation."
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["simulation_run", "result_type"]),
        ]

    def __str__(self):
        return f"{self.result_type} - {self.simulation_run}"


class MarinePrediction(models.Model):
    """
    Stores a marine forecast, its validated inputs, and source provenance.
    """

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
    )
    grid = models.JSONField(
        help_text="Geographic bounds, resolution, and CRS.",
    )
    forecast = models.JSONField(
        help_text="Forecast start time, steps, and time interval.",
    )
    input_data = models.JSONField(
        help_text="Validated inputs used to generate the prediction.",
    )
    provenance = models.JSONField(
        default=dict,
        help_text="Source dataset provenance for the prediction.",
    )
    result_data = models.JSONField(
        null=True,
        blank=True,
        help_text="Predicted water levels and current components.",
    )
    model_version = models.CharField(max_length=100)
    contract_version = models.CharField(max_length=20)
    prediction_mode = models.CharField(max_length=30, default="residual")
    inference_seconds = models.FloatField(
        null=True,
        blank=True,
        help_text="Elapsed inference time in seconds.",
    )
    inference_backend = models.CharField(
        max_length=20,
        choices=[
            ("local", "Local"),
            ("modelarts", "ModelArts"),
        ],
        null=True,
        blank=True,
        help_text="Inference backend used for the completed prediction.",
    )
    model_status = models.CharField(max_length=30, default="experimental")
    forecast_horizon_hours = models.PositiveIntegerField(default=6)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    error_message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["status", "created_at"]),
        ]

    def __str__(self):
        return f"Marine prediction {self.id} ({self.status})"


class TransitAssessment(models.Model):
    """
    Tracks an experimental advisory transit-window assessment.
    """

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    class Domain(models.TextChoices):
        APPROACHES = "approaches", "Approaches"
        PORT_OPERATIONS = "port_operations", "Port Operations"

    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
    )
    scenario_name = models.CharField(max_length=100)
    domain_name = models.CharField(
        max_length=30,
        choices=Domain.choices,
        default=Domain.APPROACHES,
    )
    configuration = models.JSONField(
        default=dict,
        help_text="Snapshot of the assessment configuration used.",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    result_data = models.JSONField(
        null=True,
        blank=True,
        help_text="Completed experimental transit assessment results.",
    )
    error_message = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]  # noqa: RUF012
        indexes = [  # noqa: RUF012
            models.Index(fields=["status", "created_at"]),
        ]

    def __str__(self):
        return f"Transit assessment {self.id} ({self.status})"


class BathymetryDataset(models.Model):
    """Registers a bathymetry dataset and its geographic coverage."""

    class QualityStatus(models.TextChoices):
        PROVISIONAL = "provisional", "Provisional"
        AUTHORITATIVE = "authoritative", "Authoritative"

    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
    )
    provider = models.CharField(max_length=50)
    dataset_id = models.CharField(max_length=100)
    dataset_version = models.CharField(max_length=50)
    zone = models.CharField(max_length=50)

    data_file_path = models.CharField(max_length=500)
    provenance_file_path = models.CharField(max_length=500)

    footprint = gis_models.PolygonField(
        srid=4326,
        geography=False,
        help_text="Actual geographic coverage of the dataset.",
    )

    geographic_crs = models.CharField(max_length=30)
    projected_crs = models.CharField(max_length=30)
    target_resolution_m = models.PositiveIntegerField()
    source_longitude_spacing_arc_seconds = models.DecimalField(
        max_digits=10,
        decimal_places=4,
    )
    source_latitude_spacing_arc_seconds = models.DecimalField(
        max_digits=10,
        decimal_places=4,
    )

    vertical_reference = models.CharField(max_length=100)
    vertical_datum_correction_applied = models.BooleanField(default=False)
    vertical_datum_correction_m = models.DecimalField(
        max_digits=10,
        decimal_places=4,
        null=True,
        blank=True,
    )
    bathymetry_positive_direction = models.CharField(max_length=20)

    grid_width = models.PositiveIntegerField()
    grid_height = models.PositiveIntegerField()
    variables = models.JSONField(default=list)
    license = models.TextField(blank=True)

    quality_status = models.CharField(
        max_length=20,
        choices=QualityStatus.choices,
        default=QualityStatus.PROVISIONAL,
    )
    provenance = models.JSONField(default=dict)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["zone", "provider", "dataset_version"]  # noqa: RUF012
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=["provider", "dataset_id", "dataset_version", "zone"],
                name="unique_bathymetry_dataset_identity",
            ),
        ]
        indexes = [  # noqa: RUF012
            models.Index(fields=["zone", "quality_status"]),
        ]

    def __str__(self):
        return (
            f"{self.provider} {self.dataset_version} "
            f"({self.zone}, {self.quality_status})"
        )


class TerminalEDIMessage(models.Model):
    """Stores received terminal EDI messages and their processing status."""

    class MessageType(models.TextChoices):
        COPARN = "COPARN", "Container announcement"
        CODECO = "CODECO", "Container gate-in/gate-out report"
        COARRI = "COARRI", "Container discharge/loading report"

    class ProcessingStatus(models.TextChoices):
        RECEIVED = "received", "Received"
        PROCESSED = "processed", "Processed"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    source = models.CharField(max_length=100)
    message_type = models.CharField(max_length=10, choices=MessageType.choices)
    message_reference = models.CharField(max_length=100, blank=True)
    fingerprint = models.CharField(max_length=64)
    raw_message = models.TextField()
    status = models.CharField(
        max_length=20,
        choices=ProcessingStatus.choices,
        default=ProcessingStatus.RECEIVED,
    )
    error_message = models.TextField(blank=True)
    is_synthetic = models.BooleanField(default=False)
    received_at = models.DateTimeField()
    processed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-received_at"]  # noqa: RUF012
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=["source", "fingerprint"],
                name="unique_terminal_edi_message",
            ),
        ]
        indexes = [  # noqa: RUF012
            models.Index(fields=["message_type", "status"]),
            models.Index(fields=["received_at"]),
            models.Index(fields=["is_synthetic", "received_at"]),
        ]

    def __str__(self):
        return f"{self.message_type} from {self.source} ({self.status})"


class TerminalOperationalEvent(models.Model):
    """Stores normalized terminal activities extracted from EDI messages."""

    class EventType(models.TextChoices):
        PRE_ADVICE = "pre_advice", "Container pre-advice"
        GATE_IN = "gate_in", "Container gate-in"
        GATE_OUT = "gate_out", "Container gate-out"
        DISCHARGE = "discharge", "Container discharge"
        LOADING = "loading", "Container loading"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    edi_message = models.ForeignKey(
        TerminalEDIMessage,
        on_delete=models.CASCADE,
        related_name="operational_events",
    )
    event_fingerprint = models.CharField(max_length=64)
    event_type = models.CharField(max_length=20, choices=EventType.choices)
    vessel = models.ForeignKey(
        Vessel,
        on_delete=models.SET_NULL,
        related_name="terminal_events",
        null=True,
        blank=True,
    )
    berth = models.ForeignKey(
        Berth,
        on_delete=models.SET_NULL,
        related_name="terminal_events",
        null=True,
        blank=True,
    )
    container_reference = models.CharField(max_length=20, blank=True)
    crane_reference = models.CharField(max_length=100, blank=True)
    occurred_at = models.DateTimeField(null=True, blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-occurred_at", "-created_at"]  # noqa: RUF012
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=["edi_message", "event_fingerprint"],
                name="unique_terminal_edi_event",
            ),
        ]
        indexes = [  # noqa: RUF012
            models.Index(fields=["event_type", "occurred_at"]),
            models.Index(fields=["vessel", "occurred_at"]),
            models.Index(fields=["berth", "occurred_at"]),
        ]

    def __str__(self):
        return f"{self.event_type} from EDI message {self.edi_message_id}"
