import threading
from unittest.mock import patch

from django.db import connections
from django.test import TestCase, TransactionTestCase
from django.utils import timezone

from port_twin_app.models import (
    MarinePrediction,
    Scenario,
    SimulationResult,
    SimulationRun,
)
from port_twin_app.services.simulation_execution import (
    execute_simulation_run,
)


class SimulationExecutionTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.scenario = Scenario.objects.create(
            name="Execution Test Scenario",
            description="Scenario used to test simulation persistence.",
            parameters={
                "simulation_hours": 24,
                "expected_vessel_arrivals": 1,
                "average_service_time_hours": 8,
                "arrival_interval_hours": 2,
                "available_berths": 2,
                "marine_conditions_enabled": True,
                "ai_predictions_enabled": False,
            },
            status="ready",
        )

    def setUp(self):
        self.simulation_run = SimulationRun.objects.create(
            scenario=self.scenario,
        )

    def create_completed_prediction(self):
        start_time = timezone.now()

        return MarinePrediction.objects.create(
            grid={
                "nx": 2,
                "ny": 2,
            },
            forecast={
                "start_time": start_time.isoformat(),
                "steps": 6,
                "step_seconds": 3600,
            },
            input_data={},
            result_data={
                "water_level_m": [[[0.1, 0.2], [0.3, 0.4]] for _ in range(6)],
                "current_u_ms": [[[0.5, 0.5], [0.5, 0.5]] for _ in range(6)],
                "current_v_ms": [[[0.0, 0.0], [0.0, 0.0]] for _ in range(6)],
                "status": "completed",
            },
            model_version="test-model",
            contract_version="2.0",
            status=MarinePrediction.Status.COMPLETED,
        )

    def test_successful_run_persists_results(self):
        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation"
        ) as mock_simulation:
            from port_twin_app.services.simulation import (
                SimulationOutput,
                SimulationSummary,
                VesselSimulationResult,
            )

            mock_simulation.return_value = SimulationOutput(
                vessel_results=(
                    VesselSimulationResult(
                        vessel_id="test-vessel-1",
                        arrival_hour=0,
                        berth_id="test-berth-1",
                        service_start_hour=0,
                        service_time_hours=4,
                        departure_hour=4,
                        waiting_hours=0,
                        status="completed",
                        allocated_cranes=2,
                        allocated_crane_ids=(1, 2),
                    ),
                ),
                summary=SimulationSummary(
                    total_arrivals=1,
                    vessels_served=1,
                    vessels_waiting=0,
                    vessels_in_service=0,
                    average_waiting_hours=0,
                    average_turnaround_hours=4,
                    berth_utilization_percent=16.67,
                ),
                baseline_output=SimulationOutput(
                    vessel_results=(
                        VesselSimulationResult(
                            vessel_id="test-vessel-1",
                            arrival_hour=0,
                            berth_id="test-berth-1",
                            service_start_hour=2,
                            service_time_hours=8,
                            departure_hour=10,
                            waiting_hours=2,
                            status="completed",
                            allocated_cranes=1,
                            allocated_crane_ids=(1,),
                        ),
                    ),
                    summary=SimulationSummary(
                        total_arrivals=1,
                        vessels_served=1,
                        vessels_waiting=0,
                        vessels_in_service=0,
                        average_waiting_hours=2,
                        average_turnaround_hours=10,
                        berth_utilization_percent=33.33,
                    ),
                ),
            )

            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(self.simulation_run.status, "completed")
        self.assertIsNotNone(self.simulation_run.started_at)
        self.assertIsNotNone(self.simulation_run.completed_at)
        self.assertEqual(
            SimulationResult.objects.filter(simulation_run=self.simulation_run).count(),
            6,
        )

        summary_result = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="summary",
        )
        self.assertEqual(
            summary_result.data,
            {
                "total_arrivals": 1,
                "vessels_served": 1,
                "vessels_waiting": 0,
                "vessels_in_service": 0,
                "average_waiting_hours": 0,
                "average_turnaround_hours": 4,
                "berth_utilization_percent": 16.67,
            },
        )

        vessel_result = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="vessel_results",
        )
        self.assertEqual(
            vessel_result.data,
            {
                "vessels": [
                    {
                        "vessel_id": "test-vessel-1",
                        "arrival_hour": 0,
                        "berth_id": "test-berth-1",
                        "service_start_hour": 0,
                        "service_time_hours": 4,
                        "service_order": None,
                        "departure_hour": 4,
                        "waiting_hours": 0,
                        "status": "completed",
                        "reason": None,
                        "allocated_cranes": 2,
                        "allocated_crane_ids": [1, 2],
                    }
                ]
            },
        )

        baseline_summary = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="baseline_summary",
        )
        self.assertEqual(
            baseline_summary.data["average_waiting_hours"],
            2,
        )
        self.assertEqual(
            baseline_summary.data["average_turnaround_hours"],
            10,
        )

        baseline_vessels = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="baseline_vessel_results",
        )
        self.assertEqual(
            baseline_vessels.data["vessels"][0]["allocated_cranes"],
            1,
        )

        crane_schedule = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="crane_schedule",
        )
        self.assertEqual(
            crane_schedule.data,
            {
                "unit": "simulation_hours",
                "assignments": [
                    {
                        "crane_id": 1,
                        "vessel_id": "test-vessel-1",
                        "berth_id": "test-berth-1",
                        "start_hour": 0,
                        "end_hour": 4,
                    },
                    {
                        "crane_id": 2,
                        "vessel_id": "test-vessel-1",
                        "berth_id": "test-berth-1",
                        "start_hour": 0,
                        "end_hour": 4,
                    },
                ],
            },
        )

        policy_comparison = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="policy_comparison",
        )
        self.assertEqual(
            policy_comparison.data["optimised_minus_baseline"]["average_waiting_hours"],
            -2,
        )
        self.assertEqual(
            policy_comparison.data["optimised_minus_baseline"][
                "average_turnaround_hours"
            ],
            -6,
        )
        
    
    
    def test_channel_run_persists_optimised_and_baseline_channel_results(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
            VesselSimulationResult,
        )

        summary = SimulationSummary(
            total_arrivals=1,
            vessels_served=1,
            vessels_waiting=0,
            vessels_in_service=0,
            average_waiting_hours=1.0,
            average_turnaround_hours=5.0,
            berth_utilization_percent=20.0,
        )

        vessel = VesselSimulationResult(
            vessel_id="channel-vessel-1",
            arrival_hour=0.0,
            berth_id="berth-1",
            service_start_hour=2.0,
            service_time_hours=4.0,
            departure_hour=6.0,
            waiting_hours=2.0,
            status="completed",
            channel_wait_hours=1.0,
            channel_entry_hour=1.0,
            channel_exit_hour=2.0,
        )

        baseline_vessel = VesselSimulationResult(
            vessel_id="channel-vessel-1",
            arrival_hour=0.0,
            berth_id="berth-1",
            service_start_hour=3.0,
            service_time_hours=5.0,
            departure_hour=8.0,
            waiting_hours=3.0,
            status="completed",
            channel_wait_hours=2.0,
            channel_entry_hour=2.0,
            channel_exit_hour=3.0,
        )

        occupancy = (
            {"hour": 0.0, "vessels_in_channel": 0},
            {"hour": 1.0, "vessels_in_channel": 1},
            {"hour": 2.0, "vessels_in_channel": 0},
        )

        baseline_occupancy = (
            {"hour": 0.0, "vessels_in_channel": 0},
            {"hour": 1.0, "vessels_in_channel": 0},
            {"hour": 2.0, "vessels_in_channel": 1},
            {"hour": 3.0, "vessels_in_channel": 0},
        )

        baseline_output = SimulationOutput(
            vessel_results=(baseline_vessel,),
            summary=summary,
            channel_occupancy=baseline_occupancy,
            average_channel_wait_hours=2.5,
            max_channel_wait_hours=4.0,
        )

        output = SimulationOutput(
            vessel_results=(vessel,),
            summary=summary,
            baseline_output=baseline_output,
            channel_occupancy=occupancy,
            average_channel_wait_hours=1.5,
            max_channel_wait_hours=3.0,
        )

        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation",
            return_value=output,
        ):
            execute_simulation_run(self.simulation_run)

        expected_results = {
            "channel_occupancy": occupancy,
            "channel_metrics": {
                "average_channel_wait_hours": 1.5,
                "max_channel_wait_hours": 3.0,
            },
            "baseline_channel_occupancy": baseline_occupancy,
            "baseline_channel_metrics": {
                "average_channel_wait_hours": 2.5,
                "max_channel_wait_hours": 4.0,
            },
        }

        for result_type, expected_data in expected_results.items():
            with self.subTest(result_type=result_type):
                result = SimulationResult.objects.get(
                    simulation_run=self.simulation_run,
                    result_type=result_type,
                )
                self.assertEqual(result.data, expected_data)

        optimised_vessels = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="vessel_results",
        ).data["vessels"][0]

        self.assertEqual(optimised_vessels["channel_wait_hours"], 1.0)
        self.assertEqual(optimised_vessels["channel_entry_hour"], 1.0)
        self.assertEqual(optimised_vessels["channel_exit_hour"], 2.0)

        baseline_vessels = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="baseline_vessel_results",
        ).data["vessels"][0]

        self.assertEqual(baseline_vessels["channel_wait_hours"], 2.0)
        self.assertEqual(baseline_vessels["channel_entry_hour"], 2.0)
        self.assertEqual(baseline_vessels["channel_exit_hour"], 3.0)


    def test_successful_run_persists_marine_conditions(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        prediction = self.create_completed_prediction()

        self.scenario.parameters["marine_prediction_id"] = str(prediction.id)
        self.scenario.save(update_fields=["parameters"])

        output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation",
            return_value=output,
        ):
            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.COMPLETED,
        )

        self.assertEqual(
            SimulationResult.objects.filter(
                simulation_run=self.simulation_run,
            ).count(),
            3,
        )

        marine_result = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="marine_conditions",
        )

        self.assertEqual(
            marine_result.data["prediction_id"],
            str(prediction.id),
        )
        self.assertEqual(marine_result.data["scope"], "grid_level")
        self.assertEqual(len(marine_result.data["hourly_conditions"]), 6)

    def test_successful_run_persists_nominal_speed_schedule(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        schedule = [
            {"start_hour": 0.0, "end_hour": 6.0, "speed_knots": 6.0},
            {"start_hour": 6.0, "end_hour": 12.0, "speed_knots": 5.0},
            {"start_hour": 12.0, "end_hour": 24.0, "speed_knots": 6.0},
        ]

        self.scenario.parameters["nominal_piloting_speed_schedule"] = schedule
        self.scenario.save(update_fields=["parameters"])

        output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation",
            return_value=output,
        ):
            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.COMPLETED,
        )

        schedule_result = SimulationResult.objects.get(
            simulation_run=self.simulation_run,
            result_type="nominal_piloting_speed_schedule",
        )

        self.assertEqual(
            schedule_result.data,
            {
                "scope": "all_vessels",
                "unit": "knots",
                "label": "Nominal piloting speed assumptions",
                "description": (
                    "Configured planning assumptions only. "
                    "These are not navigational advice or "
                    "current-adjusted speed recommendations."
                ),
                "periods": schedule,
            },
        )

    def test_successful_run_without_speed_schedule_does_not_persist_one(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation",
            return_value=output,
        ):
            execute_simulation_run(self.simulation_run)

        self.assertFalse(
            SimulationResult.objects.filter(
                simulation_run=self.simulation_run,
                result_type="nominal_piloting_speed_schedule",
            ).exists()
        )

    def test_run_fails_when_pinned_prediction_is_missing(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        prediction = self.create_completed_prediction()

        self.scenario.parameters["marine_prediction_id"] = str(prediction.id)
        self.scenario.save(update_fields=["parameters"])

        prediction.delete()

        output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation",
                return_value=output,
            ),
            self.assertRaises(MarinePrediction.DoesNotExist),
        ):
            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.FAILED,
        )
        self.assertFalse(
            SimulationResult.objects.filter(
                simulation_run=self.simulation_run,
            ).exists()
        )

    def test_failed_run_records_error(self):
        def fail_during_execution(scenario):
            self.simulation_run.refresh_from_db()

            self.assertEqual(
                self.simulation_run.status,
                SimulationRun.Status.RUNNING,
            )
            self.assertIsNotNone(self.simulation_run.started_at)

            raise ValueError("Test simulation failure")

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation",
                side_effect=fail_during_execution,
            ),
            self.assertRaisesMessage(
                ValueError,
                "Test simulation failure",
            ),
        ):
            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.FAILED,
        )
        self.assertEqual(
            self.simulation_run.error_message,
            "Simulation execution failed. Check server logs for details.",
        )
        self.assertIsNotNone(self.simulation_run.started_at)
        self.assertIsNotNone(self.simulation_run.completed_at)

        self.assertFalse(
            SimulationResult.objects.filter(
                simulation_run=self.simulation_run,
            ).exists()
        )

    def test_completed_run_cannot_be_executed_again(self):
        self.simulation_run.status = SimulationRun.Status.COMPLETED
        self.simulation_run.save(update_fields=["status"])

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation"
            ) as mock_simulation,
            self.assertRaisesMessage(
                ValueError,
                "Only pending simulation runs can be executed.",
            ),
        ):
            execute_simulation_run(self.simulation_run)

        mock_simulation.assert_not_called()

    def test_failed_run_cannot_be_executed_again(self):
        self.simulation_run.status = SimulationRun.Status.FAILED
        self.simulation_run.save(update_fields=["status"])

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation"
            ) as mock_simulation,
            self.assertRaisesMessage(
                ValueError,
                "Only pending simulation runs can be executed.",
            ),
        ):
            execute_simulation_run(self.simulation_run)

        mock_simulation.assert_not_called()

    def test_running_run_cannot_be_executed_again(self):
        self.simulation_run.status = SimulationRun.Status.RUNNING
        self.simulation_run.save(update_fields=["status"])

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation"
            ) as mock_simulation,
            self.assertRaisesMessage(
                ValueError,
                "Only pending simulation runs can be executed.",
            ),
        ):
            execute_simulation_run(self.simulation_run)

        mock_simulation.assert_not_called()

    def test_failed_run_does_not_persist_partial_results(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        with (
            patch(
                "port_twin_app.services.simulation_execution.run_scenario_simulation",
                return_value=output,
            ),
            patch(
                "port_twin_app.services.simulation_execution.SimulationResult.objects.create",
                side_effect=[None, RuntimeError("Result persistence failed")],
            ),
            self.assertRaisesMessage(
                RuntimeError,
                "Result persistence failed",
            ),
        ):
            execute_simulation_run(self.simulation_run)

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.FAILED,
        )
        self.assertEqual(
            self.simulation_run.error_message,
            "Simulation execution failed. Check server logs for details.",
        )
        self.assertFalse(
            SimulationResult.objects.filter(simulation_run=self.simulation_run).exists()
        )


class ConcurrentSimulationExecutionTests(TransactionTestCase):
    def setUp(self):
        self.scenario = Scenario.objects.create(
            name="Concurrent Execution Test",
            description="Scenario for concurrent execution testing.",
            parameters={
                "simulation_hours": 24,
                "expected_vessel_arrivals": 1,
                "average_service_time_hours": 8,
                "arrival_interval_hours": 2,
                "available_berths": 2,
                "marine_conditions_enabled": True,
                "ai_predictions_enabled": False,
            },
            status="ready",
        )
        self.simulation_run = SimulationRun.objects.create(scenario=self.scenario)

    def test_concurrent_execution_rejects_duplicate_run(self):
        from port_twin_app.services.simulation import (
            SimulationOutput,
            SimulationSummary,
        )

        simulation_output = SimulationOutput(
            vessel_results=(),
            summary=SimulationSummary(
                total_arrivals=0,
                vessels_served=0,
                vessels_waiting=0,
                vessels_in_service=0,
                average_waiting_hours=0,
                average_turnaround_hours=0,
                berth_utilization_percent=0,
            ),
        )

        first_execution_started = threading.Event()
        allow_first_execution_to_finish = threading.Event()

        first_errors = []
        second_errors = []

        def simulate(*args, **kwargs):
            first_execution_started.set()

            if not allow_first_execution_to_finish.wait(timeout=10):
                raise TimeoutError("Concurrent test timed out.")

            return simulation_output

        def execute_first():
            connections.close_all()

            try:
                run = SimulationRun.objects.get(pk=self.simulation_run.pk)
                execute_simulation_run(run)
            except Exception as exc:  # noqa: BLE001
                first_errors.append(exc)
            finally:
                connections.close_all()

        def execute_second():
            connections.close_all()

            try:
                run = SimulationRun.objects.get(pk=self.simulation_run.pk)
                execute_simulation_run(run)
            except Exception as exc:  # noqa: BLE001
                second_errors.append(exc)
            finally:
                connections.close_all()

        second_thread = None

        with patch(
            "port_twin_app.services.simulation_execution.run_scenario_simulation",
            side_effect=simulate,
        ) as mock_simulation:
            first_thread = threading.Thread(target=execute_first)
            first_thread.start()

            started = first_execution_started.wait(timeout=5)

            try:
                if started:
                    second_thread = threading.Thread(target=execute_second)
                    second_thread.start()
                    second_thread.join(timeout=5)

                    self.assertFalse(
                        second_thread.is_alive(),
                        "Second execution did not finish in time.",
                    )
            finally:
                allow_first_execution_to_finish.set()

                first_thread.join(timeout=10)

                if second_thread is not None:
                    second_thread.join(timeout=10)

        self.assertFalse(
            first_thread.is_alive(),
            "First execution did not finish in time.",
        )

        if second_thread is not None:
            self.assertFalse(
                second_thread.is_alive(),
                "Second execution did not finish in time.",
            )

        self.assertTrue(
            started,
            f"First execution failed before reaching simulation: {first_errors!r}",
        )

        self.assertEqual(first_errors, [])
        self.assertEqual(len(second_errors), 1)
        self.assertIsInstance(second_errors[0], ValueError)
        self.assertEqual(
            str(second_errors[0]),
            "Only pending simulation runs can be executed.",
        )

        mock_simulation.assert_called_once()

        self.simulation_run.refresh_from_db()

        self.assertEqual(
            self.simulation_run.status,
            SimulationRun.Status.COMPLETED,
        )

        self.assertEqual(
            SimulationResult.objects.filter(simulation_run=self.simulation_run).count(),
            2,
        )
