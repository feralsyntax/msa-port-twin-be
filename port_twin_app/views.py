import logging
from pathlib import Path

from django.conf import settings
from django.db.models import Count, Max
from django.shortcuts import get_object_or_404
from django.utils import timezone
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import OpenApiResponse, extend_schema, extend_schema_view
from rest_framework import generics, status
from rest_framework.exceptions import APIException
from rest_framework.generics import GenericAPIView
from rest_framework.response import Response
from rest_framework.views import APIView

from port_twin_app.models import (
    Berth,
    MarineCondition,
    MarinePrediction,
    Scenario,
    SimulationRun,
    TransitAssessment,
    Vessel,
    VesselPosition,
)
from port_twin_app.serializers import (
    APIErrorResponseSerializer,
    BerthCreateRequestSerializer,
    BerthSerializer,
    DataStatusSerializer,
    MarineConditionQuerySerializer,
    MarineConditionSerializer,
    MarinePredictionPublicRequestSerializer,
    MarinePredictionSerializer,
    MarinePredictionStatusSerializer,
    OperationsOverviewSerializer,
    ScenarioCreateUpdateRequestSerializer,
    ScenarioResponseSerializer,
    ScenarioSimulationResponseSerializer,
    SimulationComparisonQuerySerializer,
    SimulationComparisonResponseSerializer,
    SimulationDetailResponseSerializer,
    SimulationErrorResponseSerializer,
    SimulationHistoryItemSerializer,
    SimulationSummarySerializer,
    TransitAssessmentCreateRequestSerializer,
    TransitAssessmentSerializer,
    VesselCreateRequestSerializer,
    VesselListQuerySerializer,
    VesselPositionQuerySerializer,
    VesselPositionSerializer,
    VesselResponseSerializer,
    safe_simulation_error_message,
)
from port_twin_app.services.marine_ai.django_service import (
    get_configured_marine_inference_service,
)
from port_twin_app.services.marine_ai.input_preparation import (
    MarineInputUnavailable,
    prepare_marine_prediction_inputs,
)
from port_twin_app.services.marine_ai.profiles import (
    get_serving_profile,
    profile_metadata,
)
from port_twin_app.tasks import (
    execute_marine_prediction_task,
    execute_simulation_task,
    execute_transit_assessment_task,
)

logger = logging.getLogger(__name__)


@extend_schema_view(
    get=extend_schema(
        parameters=[VesselListQuerySerializer],
        responses=VesselResponseSerializer(many=True),
        operation_id="vessels_list",
        description="Retrieve a paginated list of registered vessels.",
    ),
    post=extend_schema(
        request=VesselCreateRequestSerializer,
        responses={
            201: VesselResponseSerializer,
            400: APIErrorResponseSerializer,
        },
        operation_id="vessels_create",
        description="Register a new vessel.",
    ),
)
class VesselListAPIView(generics.ListCreateAPIView):
    """
    Get a list of operational vessels or register a new vessel.
    Demo vessels are excluded from the list.
    """

    serializer_class = VesselResponseSerializer

    def get_queryset(self):
        return Vessel.objects.filter(
            source__in=[
                Vessel.Source.AIS,
                Vessel.Source.FRONTEND,
            ]
        ).prefetch_related("position_history")

    def create(self, request, *args, **kwargs):
        request_serializer = VesselCreateRequestSerializer(
            data=request.data,
            context=self.get_serializer_context(),
        )
        request_serializer.is_valid(raise_exception=True)
        vessel = request_serializer.save(source=Vessel.Source.FRONTEND)

        response_serializer = VesselResponseSerializer(
            vessel,
            context=self.get_serializer_context(),
        )

        headers = self.get_success_headers(response_serializer.data)

        return Response(
            response_serializer.data,
            status=status.HTTP_201_CREATED,
            headers=headers,
        )


@extend_schema_view(
    get=extend_schema(
        responses=VesselResponseSerializer,
        operation_id="vessels_retrieve",
        description="Retrieve details of a registered vessel.",
    )
)
class VesselDetailAPIView(generics.RetrieveAPIView):
    """
    Retrieve details of a single vessel identified by its UUID
    """

    queryset = Vessel.objects.all()
    serializer_class = VesselResponseSerializer


@extend_schema_view(
    get=extend_schema(
        responses=BerthSerializer(many=True),
        operation_id="berths_list",
        description="Retrieve a paginated list of berths.",
    ),
    post=extend_schema(
        request=BerthCreateRequestSerializer,
        responses={
            201: BerthSerializer,
            400: APIErrorResponseSerializer,
        },
        operation_id="berths_create",
        description="Create a new berth.",
    ),
)
class BerthListAPIView(generics.ListCreateAPIView):
    """
    Get a list of all berths or create a new berth.
    """

    queryset = Berth.objects.select_related("assigned_vessel")
    serializer_class = BerthSerializer

    def create(self, request, *args, **kwargs):
        request_serializer = BerthCreateRequestSerializer(
            data=request.data,
            context=self.get_serializer_context(),
        )
        request_serializer.is_valid(raise_exception=True)
        berth = request_serializer.save()

        response_serializer = BerthSerializer(
            berth,
            context=self.get_serializer_context(),
        )

        headers = self.get_success_headers(response_serializer.data)

        return Response(
            response_serializer.data,
            status=status.HTTP_201_CREATED,
            headers=headers,
        )


class BerthDetailAPIView(generics.RetrieveAPIView):
    """
    Retrieve details of a single berth identified by its UUID
    """

    queryset = Berth.objects.select_related("assigned_vessel")
    serializer_class = BerthSerializer


class VesselPositionListAPIView(generics.ListAPIView):
    """
    Retrieve either all vessel positions or the position of one vessel
    """

    serializer_class = VesselPositionSerializer

    @extend_schema(
        parameters=[VesselPositionQuerySerializer],
    )
    def get(self, request, *args, **kwargs):
        return super().get(request, *args, **kwargs)

    def get_queryset(self):
        query_serializer = VesselPositionQuerySerializer(
            data=self.request.query_params,
        )
        query_serializer.is_valid(raise_exception=True)

        queryset = VesselPosition.objects.select_related("vessel")
        vessel_id = query_serializer.validated_data.get("vessel")

        if vessel_id:
            queryset = queryset.filter(vessel_id=vessel_id)

        source = query_serializer.validated_data.get("source")

        if source:
            queryset = queryset.filter(source=source)

        return queryset


class VesselPositionHistoryAPIView(generics.ListAPIView):
    """
    Retrieve the position history of a specific vessel.
    """

    serializer_class = VesselPositionSerializer

    def get_queryset(self):
        vessel = get_object_or_404(
            Vessel,
            pk=self.kwargs["vessel_id"],
        )

        return VesselPosition.objects.filter(
            vessel=vessel,
        ).select_related("vessel")


class MarineConditionListAPIView(generics.ListAPIView):
    """
    Retrieve all marine-condition records and records filtered by source.
    """

    serializer_class = MarineConditionSerializer

    @extend_schema(
        parameters=[MarineConditionQuerySerializer],
    )
    def get(self, request, *args, **kwargs):
        return super().get(request, *args, **kwargs)

    def get_queryset(self):
        query_serializer = MarineConditionQuerySerializer(
            data=self.request.query_params,
        )
        query_serializer.is_valid(raise_exception=True)

        queryset = MarineCondition.objects.all()
        source = query_serializer.validated_data.get("source")

        if source:
            queryset = queryset.filter(source=source)

        return queryset


@extend_schema_view(
    get=extend_schema(
        responses=ScenarioResponseSerializer(many=True),
    ),
    post=extend_schema(
        request=ScenarioCreateUpdateRequestSerializer,
        responses={
            201: ScenarioResponseSerializer,
            400: APIErrorResponseSerializer,
        },
    ),
)
class ScenarioListCreateAPIView(generics.ListCreateAPIView):
    """
    List saved scenarios or create a new scenario.
    """

    queryset = Scenario.objects.all()
    serializer_class = ScenarioResponseSerializer

    def create(self, request, *args, **kwargs):
        request_serializer = ScenarioCreateUpdateRequestSerializer(
            data=request.data,
            context=self.get_serializer_context(),
        )
        request_serializer.is_valid(raise_exception=True)
        scenario = request_serializer.save()

        response_serializer = ScenarioResponseSerializer(
            scenario,
            context=self.get_serializer_context(),
        )

        headers = self.get_success_headers(response_serializer.data)

        return Response(
            response_serializer.data,
            status=status.HTTP_201_CREATED,
            headers=headers,
        )


@extend_schema_view(
    get=extend_schema(
        responses=ScenarioResponseSerializer,
    ),
    put=extend_schema(
        request=ScenarioCreateUpdateRequestSerializer,
        responses={
            200: ScenarioResponseSerializer,
            400: APIErrorResponseSerializer,
        },
    ),
    patch=extend_schema(
        request=ScenarioCreateUpdateRequestSerializer,
        responses={
            200: ScenarioResponseSerializer,
            400: APIErrorResponseSerializer,
        },
    ),
)
class ScenarioDetailAPIView(generics.RetrieveUpdateAPIView):
    """
    Retrieve or update a scenario identified by its UUID.
    """

    queryset = Scenario.objects.all()
    serializer_class = ScenarioResponseSerializer

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", False)
        instance = self.get_object()

        request_serializer = ScenarioCreateUpdateRequestSerializer(
            instance,
            data=request.data,
            partial=partial,
            context=self.get_serializer_context(),
        )
        request_serializer.is_valid(raise_exception=True)
        scenario = request_serializer.save()

        response_serializer = ScenarioResponseSerializer(
            scenario,
            context=self.get_serializer_context(),
        )

        return Response(response_serializer.data)


class ScenarioSimulationView(GenericAPIView):
    """
    Queue a simulation for a saved scenario.
    """

    serializer_class = ScenarioSimulationResponseSerializer
    throttle_scope = "simulation"

    @extend_schema(
        request=None,
        responses={
            202: ScenarioSimulationResponseSerializer,
            404: APIErrorResponseSerializer,
            503: SimulationErrorResponseSerializer,
        },
    )
    def post(self, request, pk):
        scenario = get_object_or_404(Scenario, pk=pk)

        simulation_run = SimulationRun.objects.create(
            scenario=scenario,
        )

        try:
            execute_simulation_task.delay(str(simulation_run.pk))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to queue simulation: run_id=%s exception_type=%s",
                simulation_run.pk,
                type(exc).__name__,
            )

            simulation_run.status = SimulationRun.Status.FAILED
            simulation_run.completed_at = timezone.now()
            simulation_run.error_message = (
                "Simulation could not be queued. Please try again."
            )
            simulation_run.save(
                update_fields=["status", "completed_at", "error_message"]
            )

            return Response(
                {
                    "id": str(simulation_run.id),
                    "scenario_id": str(scenario.id),
                    "status": simulation_run.status,
                    "error": "Simulation could not be queued. Please try again.",
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            {
                "id": str(simulation_run.id),
                "scenario_id": str(scenario.id),
                "status": simulation_run.status,
                "started_at": simulation_run.started_at,
                "completed_at": simulation_run.completed_at,
                "summary": None,
            },
            status=status.HTTP_202_ACCEPTED,
        )


def build_queue_timeline(vessel_results, simulation_hours):
    """Build queue-length observations from persisted vessel outcomes."""

    events = [(0.0, 0)]

    for vessel in vessel_results.get("vessels", []):
        if vessel["status"] == "incompatible_berth":
            continue

        arrival_hour = vessel["arrival_hour"]
        service_start_hour = vessel["service_start_hour"]

        if service_start_hour is None:
            continue

        if arrival_hour >= simulation_hours:
            continue

        if service_start_hour > arrival_hour:
            events.append((arrival_hour, 1))
            events.append((min(service_start_hour, simulation_hours), -1))

    events.sort(key=lambda event: (event[0], event[1]))

    timeline = []
    queue_length = 0

    for hour, change in events:
        queue_length += change

        if timeline and timeline[-1]["hour"] == hour:
            timeline[-1]["vessels_waiting"] = queue_length
        else:
            timeline.append(
                {
                    "hour": hour,
                    "vessels_waiting": queue_length,
                }
            )

    if not timeline or timeline[-1]["hour"] < simulation_hours:
        timeline.append(
            {
                "hour": simulation_hours,
                "vessels_waiting": queue_length,
            }
        )

    return timeline


class SimulationDetailView(APIView):
    """
    Retrieve a simulation run and its persisted results.
    """

    serializer_class = SimulationDetailResponseSerializer

    @extend_schema(
        responses={200: SimulationDetailResponseSerializer},
    )
    def get(self, request, pk):
        simulation_run = get_object_or_404(
            SimulationRun.objects.select_related("scenario"),
            pk=pk,
        )

        results = {
            result.result_type: result.data for result in simulation_run.results.all()
        }

        return Response(
            {
                "id": str(simulation_run.id),
                "scenario_id": str(simulation_run.scenario_id),
                "scenario_name": simulation_run.scenario.name,
                "status": simulation_run.status,
                "started_at": simulation_run.started_at,
                "completed_at": simulation_run.completed_at,
                "error_message": safe_simulation_error_message(simulation_run),
                "created_at": simulation_run.created_at,
                "summary": results.get("summary"),
                "vessel_results": results.get("vessel_results"),
                "baseline_summary": results.get("baseline_summary"),
                "baseline_vessel_results": results.get("baseline_vessel_results"),
                "crane_schedule": results.get("crane_schedule"),
                "policy_comparison": results.get("policy_comparison"),
                "queue_timeline": (
                    build_queue_timeline(
                        results["vessel_results"],
                        simulation_run.scenario.parameters["simulation_hours"],
                    )
                    if results.get("vessel_results") is not None
                    else None
                ),
                "marine_conditions": results.get("marine_conditions"),
                "nominal_piloting_speed_schedule": results.get(
                    "nominal_piloting_speed_schedule"
                ),
                "channel_occupancy": results.get("channel_occupancy"),
                "channel_metrics": results.get("channel_metrics"),
                "baseline_channel_occupancy": results.get("baseline_channel_occupancy"),
                "baseline_channel_metrics": results.get("baseline_channel_metrics"),
            },
            status=status.HTTP_200_OK,
        )


class SimulationHistoryListAPIView(generics.ListAPIView):
    serializer_class = SimulationHistoryItemSerializer

    queryset = (
        SimulationRun.objects.select_related("scenario")
        .prefetch_related("results")
        .all()
    )


class SimulationComparisonView(APIView):
    @extend_schema(
        parameters=[SimulationComparisonQuerySerializer],
        responses={
            200: SimulationComparisonResponseSerializer,
            400: APIErrorResponseSerializer,
        },
    )
    def get(self, request):
        query_serializer = SimulationComparisonQuerySerializer(
            data=request.query_params,
        )
        query_serializer.is_valid(raise_exception=True)

        run_a_id = query_serializer.validated_data["run_a"]
        run_b_id = query_serializer.validated_data["run_b"]

        run_a = get_object_or_404(
            SimulationRun.objects.select_related("scenario"),
            pk=run_a_id,
        )
        run_b = get_object_or_404(
            SimulationRun.objects.select_related("scenario"),
            pk=run_b_id,
        )

        for simulation_run in (run_a, run_b):
            if simulation_run.status != SimulationRun.Status.COMPLETED:
                return Response(
                    {
                        "detail": (
                            f"Simulation run {simulation_run.id} has not completed."
                        )
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

        summary_a_result = run_a.results.filter(
            result_type="summary",
        ).first()
        summary_b_result = run_b.results.filter(
            result_type="summary",
        ).first()

        if summary_a_result is None or summary_b_result is None:
            return Response(
                {"detail": "Both runs must have stored summary results."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        summary_a = SimulationSummarySerializer(
            summary_a_result.data,
        ).data
        summary_b = SimulationSummarySerializer(
            summary_b_result.data,
        ).data

        differences = {
            metric: summary_b[metric] - summary_a[metric] for metric in summary_a
        }

        response_data = {
            "run_a": {
                "id": run_a.id,
                "scenario_name": run_a.scenario.name,
                "summary": summary_a,
            },
            "run_b": {
                "id": run_b.id,
                "scenario_name": run_b.scenario.name,
                "summary": summary_b,
            },
            "differences": differences,
        }

        response_serializer = SimulationComparisonResponseSerializer(
            data=response_data,
        )
        response_serializer.is_valid(raise_exception=True)

        return Response(
            response_serializer.data,
            status=status.HTTP_200_OK,
        )


class OperationsOverviewView(GenericAPIView):
    """
    Return a consolidated overview of port operations.
    """

    serializer_class = OperationsOverviewSerializer

    def get(self, request):
        berths = Berth.objects.all()
        marine_conditions = MarineCondition.objects.all()

        latest_simulation = (
            SimulationRun.objects.filter(status="completed")
            .order_by("-completed_at", "-created_at")
            .first()
        )

        operations = None

        if latest_simulation:
            summary = (
                latest_simulation.results.filter(result_type="summary")
                .values_list("data", flat=True)
                .first()
            )

            if summary is not None:
                operations = {
                    "vessels_waiting": summary["vessels_waiting"],
                    "vessels_in_service": summary["vessels_in_service"],
                    "vessels_served": summary["vessels_served"],
                    "average_waiting_hours": (summary["average_waiting_hours"]),
                    "berth_utilization_percent": (summary["berth_utilization_percent"]),
                }

        data = {
            "generated_at": timezone.now(),
            "total_vessels": Vessel.objects.count(),
            "berths": {
                "total": berths.count(),
                "active": berths.filter(status="active").count(),
                "inactive": berths.filter(status="inactive").count(),
                "maintenance": berths.filter(status="maintenance").count(),
            },
            "operations": operations,
            "latest_simulation_id": (
                latest_simulation.id if latest_simulation else None
            ),
            "latest_simulation_completed_at": (
                latest_simulation.completed_at if latest_simulation else None
            ),
            "data_status": {
                "marine_condition_sources": sorted(
                    set(marine_conditions.values_list("source", flat=True))
                ),
                "latest_marine_condition_at": marine_conditions.aggregate(
                    latest=Max("recorded_at")
                )["latest"],
            },
        }

        serializer = self.get_serializer(data)
        return Response(serializer.data)


class DataStatusAPIView(APIView):
    """Expose data provenance, freshness, and marine AI readiness."""

    serializer_class = DataStatusSerializer

    @extend_schema(
        responses={200: DataStatusSerializer},
        description=(
            "Returns marine data provenance, ingestion timestamps, "
            "vessel position freshness, and marine AI configuration status."
        ),
    )
    def get(self, request):
        marine_conditions = MarineCondition.objects.all()
        vessel_positions = VesselPosition.objects.all()

        latest_marine_condition = marine_conditions.order_by("-recorded_at").first()
        latest_marine_ingestion = marine_conditions.order_by("-created_at").first()

        latest_position = vessel_positions.order_by("-recorded_at").first()
        latest_position_ingestion = vessel_positions.order_by("-created_at").first()

        latest_ais_position = (
            VesselPosition.objects.filter(source=VesselPosition.Source.AIS)
            .order_by("-created_at")
            .first()
        )

        stale_after_seconds = settings.AIS_STALE_AFTER_SECONDS

        if latest_ais_position is None:
            ais_status = "no_data"
        else:
            age_seconds = (
                timezone.now() - latest_ais_position.created_at
            ).total_seconds()
            ais_status = "fresh" if age_seconds <= stale_after_seconds else "stale"

        source_counts = list(
            marine_conditions.values("source")
            .annotate(count=Count("id"))
            .order_by("source")
        )
        source_counts = [
            {"source": item["source"], "count": item["count"]} for item in source_counts
        ]

        position_source_counts = list(
            vessel_positions.values("source")
            .annotate(count=Count("id"))
            .order_by("source")
        )

        backend = settings.MARINE_AI_BACKEND
        checkpoint_path = Path(settings.MARINE_AI_CHECKPOINT)
        endpoint_configured = bool(settings.MARINE_AI_MODELARTS_ENDPOINT.strip())

        try:
            profile = get_serving_profile(settings.MARINE_AI_MODEL_PROFILE)
        except ValueError as exc:
            configured = False
            readiness = "unsupported_profile"
            configured_version = ""
            selected_profile = settings.MARINE_AI_MODEL_PROFILE
            profile_supported = False
            logger.warning("Marine AI profile is unavailable: %s", exc)
        else:
            selected_profile = profile.profile_id
            profile_supported = profile.serving_supported

            if backend == "local":
                if not checkpoint_path.is_file():
                    configured = False
                    readiness = "unavailable"
                    configured_version = ""
                else:
                    try:
                        inference_service = get_configured_marine_inference_service(
                            profile_id=profile.profile_id
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Local marine AI checkpoint could not be loaded: %s",
                            exc,
                        )
                        configured = False
                        readiness = "invalid_checkpoint"
                        configured_version = ""
                    else:
                        configured_version = inference_service.model_version
                        configured = True
                        readiness = "ready"

            elif backend == "modelarts":
                configured = endpoint_configured
                readiness = "configured" if configured else "unconfigured"
                configured_version = settings.MARINE_AI_MODELARTS_VERSION

            else:
                configured = False
                readiness = "unsupported_backend"
                configured_version = ""

        latest_prediction = MarinePrediction.objects.order_by("-created_at").first()

        data = {
            "generated_at": timezone.now(),
            "marine_conditions": {
                "total_records": marine_conditions.count(),
                "source_counts": source_counts,
                "latest_recorded_at": (
                    latest_marine_condition.recorded_at
                    if latest_marine_condition
                    else None
                ),
                "latest_ingested_at": (
                    latest_marine_ingestion.created_at
                    if latest_marine_ingestion
                    else None
                ),
            },
            "vessel_positions": {
                "total_records": vessel_positions.count(),
                "source_counts": position_source_counts,
                "latest_recorded_at": (
                    latest_position.recorded_at if latest_position else None
                ),
                "latest_ingested_at": (
                    latest_position_ingestion.created_at
                    if latest_position_ingestion
                    else None
                ),
            },
            "ai": {
                "backend": backend,
                "configured": configured,
                "readiness": readiness,
                "configured_model_version": configured_version,
                "latest_prediction_status": (
                    latest_prediction.status if latest_prediction else None
                ),
                "latest_prediction_model_version": (
                    latest_prediction.model_version if latest_prediction else None
                ),
                "latest_prediction_contract_version": (
                    latest_prediction.contract_version if latest_prediction else None
                ),
                "latest_prediction_at": (
                    latest_prediction.created_at if latest_prediction else None
                ),
                "latest_prediction_inference_seconds": (
                    latest_prediction.inference_seconds if latest_prediction else None
                ),
                "selected_profile": selected_profile,
                "profile_supported": profile_supported,
            },
            "ais": {
                "source": settings.AIS_SOURCE,
                "status": ais_status,
                "latest_position_received_at": (
                    latest_ais_position.created_at if latest_ais_position else None
                ),
                "stale_after_seconds": stale_after_seconds,
            },
        }

        serializer = DataStatusSerializer(data)
        return Response(serializer.data, status=status.HTTP_200_OK)


class MarinePredictionServiceUnavailable(APIException):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    default_detail = (
        "Marine prediction service is unavailable. Check the configured AI backend."
    )
    default_code = "marine_prediction_unavailable"


class MarinePredictionCreateAPIView(APIView):
    throttle_scope = "marine_prediction"

    @extend_schema(
        request=MarinePredictionPublicRequestSerializer,
        responses={
            202: MarinePredictionSerializer,
            400: APIErrorResponseSerializer,
            503: APIErrorResponseSerializer,
        },
    )
    def post(self, request):
        request_serializer = MarinePredictionPublicRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)

        validated_data = request_serializer.validated_data
        start_time = validated_data["forecast"]["start_time"]
        domain = validated_data["domain"]

        try:
            profile = get_serving_profile(settings.MARINE_AI_MODEL_PROFILE)
        except ValueError as exc:
            logger.error("Configured marine AI profile is unavailable: %s", exc)
            raise MarinePredictionServiceUnavailable() from exc

        try:
            prepared_inputs = prepare_marine_prediction_inputs(
                start_time=start_time.isoformat(),
                domain=domain,
            )
        except MarineInputUnavailable as exc:
            logger.warning("Marine prediction inputs unavailable: %s", exc)
            raise MarinePredictionServiceUnavailable() from exc
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            logger.error(
                "Marine prediction input preparation failed: %s",
                exc,
            )
            raise MarinePredictionServiceUnavailable() from exc

        prediction_request = prepared_inputs.prediction_request

        forecast_horizon_hours = (
            prepared_inputs.forecast_data["steps"]
            * prepared_inputs.forecast_data["step_seconds"]
            / 3600
        )

        prediction = MarinePrediction.objects.create(
            grid=prepared_inputs.grid_data,
            forecast=prepared_inputs.forecast_data,
            input_data={
                "domain": domain,
                "validated_inputs": {
                    "bathymetry_m": prediction_request.bathymetry_m,
                    "initial_water_level_m": prediction_request.initial_water_level_m,
                    "initial_current_u_ms": prediction_request.initial_current_u_ms,
                    "initial_current_v_ms": prediction_request.initial_current_v_ms,
                },
                "model_profile": profile_metadata(profile),
            },
            provenance=prepared_inputs.input_data.get("source_data", {}),
            model_version=profile.model_version,
            contract_version=profile.contract_version,
            prediction_mode=profile.prediction_mode,
            model_status="experimental",
            forecast_horizon_hours=forecast_horizon_hours,
            status=MarinePrediction.Status.PENDING,
        )

        try:
            execute_marine_prediction_task.delay(str(prediction.id))
        except Exception as exc:
            logger.error(
                "Could not queue marine prediction: prediction_id=%s exception_type=%s",
                prediction.id,
                type(exc).__name__,
            )

            prediction.status = MarinePrediction.Status.FAILED
            prediction.error_message = (
                "Marine prediction could not be queued. Please try again."
            )
            prediction.save(update_fields=["status", "error_message"])

            raise MarinePredictionServiceUnavailable() from exc

        return Response(
            MarinePredictionSerializer(prediction).data,
            status=status.HTTP_202_ACCEPTED,
        )


class MarinePredictionStatusAPIView(generics.RetrieveAPIView):
    """Retrieve the current status of a marine prediction."""

    queryset = MarinePrediction.objects.all()
    serializer_class = MarinePredictionStatusSerializer


class MarinePredictionDetailAPIView(generics.RetrieveAPIView):
    """Retrieve a previously stored marine forecast."""

    queryset = MarinePrediction.objects.all()
    serializer_class = MarinePredictionSerializer


class MarinePredictionListAPIView(generics.ListAPIView):
    """List stored marine forecasts."""

    queryset = MarinePrediction.objects.all()
    serializer_class = MarinePredictionSerializer


class TransitAssessmentCreateAPIView(APIView):
    """Create and queue an experimental channel transit assessment."""

    @extend_schema(
        request=TransitAssessmentCreateRequestSerializer,
        responses={
            202: TransitAssessmentSerializer,
            503: OpenApiResponse(
                response=OpenApiTypes.OBJECT,
                description="The assessment could not be queued.",
            ),
        },
    )
    def post(self, request):
        request_serializer = TransitAssessmentCreateRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)

        validated_data = request_serializer.validated_data

        assessment = TransitAssessment.objects.create(
            scenario_name=validated_data["scenario_name"],
            domain_name=validated_data["domain_name"],
            configuration=validated_data["configuration"],
        )

        try:
            execute_transit_assessment_task.delay(str(assessment.id))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to queue transit assessment: assessment_id=%s "
                "exception_type=%s",
                assessment.id,
                type(exc).__name__,
            )

            assessment.status = TransitAssessment.Status.FAILED
            assessment.completed_at = timezone.now()
            assessment.error_message = (
                "Transit assessment could not be queued. Please try again."
            )
            assessment.save(
                update_fields=[
                    "status",
                    "completed_at",
                    "error_message",
                    "updated_at",
                ]
            )

            return Response(
                {"detail": assessment.error_message},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            TransitAssessmentSerializer(assessment).data,
            status=status.HTTP_202_ACCEPTED,
        )


class TransitAssessmentDetailAPIView(generics.RetrieveAPIView):
    """Retrieve a transit assessment and its current execution result."""

    queryset = TransitAssessment.objects.all()
    serializer_class = TransitAssessmentSerializer
