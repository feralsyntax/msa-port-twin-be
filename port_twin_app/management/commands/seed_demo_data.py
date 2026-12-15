from datetime import timedelta

from django.contrib.gis.geos import Point
from django.core.management.base import BaseCommand
from django.utils import timezone

from port_twin_app.models import (
    Berth,
    MarineCondition,
    Scenario,
    Vessel,
    VesselPosition,
)


class Command(BaseCommand):
    help = "Populate the database with demonstration data for MSA Port Twin."

    def add_arguments(self, parser):
        parser.add_argument(
            "--reset",
            action="store_true",
            help="Delete and recreate the demonstration dataset.",
        )

    def handle(self, *args, **options):
        if options["reset"]:
            self.reset_demo_data()
            self.stdout.write("Existing demonstration data removed.")

        self.seed_vessels()
        self.seed_berths()
        self.seed_vessel_positions()
        self.seed_marine_conditions()
        self.seed_scenarios()

        self.stdout.write(self.style.SUCCESS("Demonstration data is ready."))

    def reset_demo_data(self):
        demo_scenario = Scenario.objects.filter(
            name="DEMO Standard Port Operations"
        ).first()

        if demo_scenario:
            demo_scenario.runs.all().delete()
            demo_scenario.delete()

        VesselPosition.objects.filter(vessel__name__startswith="DEMO ").delete()

        MarineCondition.objects.filter(source=MarineCondition.DataSource.DEMO).delete()

        Vessel.objects.filter(name__startswith="DEMO ").delete()
        Berth.objects.filter(name__startswith="DEMO ").delete()

    def seed_vessels(self):
        vessels = [
            {
                "name": "DEMO Container Vessel 01",
                "imo_number": "9000001",
                "mmsi": "600000001",
                "vessel_type": Vessel.VesselType.CONTAINER,
                "length_overall": 300.00,
                "width": 40.00,
                "draft": 12.00,
            },
            {
                "name": "DEMO Bulk Carrier 01",
                "imo_number": "9000002",
                "mmsi": "600000002",
                "vessel_type": Vessel.VesselType.BULK_CARRIER,
                "length_overall": 225.00,
                "width": 32.00,
                "draft": 10.50,
            },
            {
                "name": "DEMO Tanker 01",
                "imo_number": "9000003",
                "mmsi": "600000003",
                "vessel_type": Vessel.VesselType.TANKER,
                "length_overall": 190.00,
                "width": 30.00,
                "draft": 9.00,
            },
            {
                "name": "DEMO General Cargo Vessel 01",
                "imo_number": "9000004",
                "mmsi": "600000004",
                "vessel_type": Vessel.VesselType.GENERAL_CARGO,
                "length_overall": 175.00,
                "width": 26.00,
                "draft": 8.50,
            },
            {
                "name": "DEMO Container Vessel 02",
                "imo_number": "9000005",
                "mmsi": "600000005",
                "vessel_type": Vessel.VesselType.CONTAINER,
                "length_overall": 250.00,
                "width": 36.00,
                "draft": 11.00,
            },
            {
                "name": "DEMO Bulk Carrier 02",
                "imo_number": "9000006",
                "mmsi": "600000006",
                "vessel_type": Vessel.VesselType.BULK_CARRIER,
                "length_overall": 210.00,
                "width": 30.00,
                "draft": 9.50,
            },
            {
                "name": "DEMO Tanker 02",
                "imo_number": "9000007",
                "mmsi": "600000007",
                "vessel_type": Vessel.VesselType.TANKER,
                "length_overall": 200.00,
                "width": 32.00,
                "draft": 10.00,
            },
            {
                "name": "DEMO General Cargo Vessel 02",
                "imo_number": "9000008",
                "mmsi": "600000008",
                "vessel_type": Vessel.VesselType.GENERAL_CARGO,
                "length_overall": 160.00,
                "width": 24.00,
                "draft": 8.00,
            },
            {
                "name": "DEMO Container Vessel 03",
                "imo_number": "9000009",
                "mmsi": "600000009",
                "vessel_type": Vessel.VesselType.CONTAINER,
                "length_overall": 280.00,
                "width": 38.00,
                "draft": 11.50,
            },
            {
                "name": "DEMO Bulk Carrier 03",
                "imo_number": "9000010",
                "mmsi": "600000010",
                "vessel_type": Vessel.VesselType.BULK_CARRIER,
                "length_overall": 230.00,
                "width": 32.00,
                "draft": 10.00,
            },
            {
                "name": "DEMO Tanker 03",
                "imo_number": "9000011",
                "mmsi": "600000011",
                "vessel_type": Vessel.VesselType.TANKER,
                "length_overall": 185.00,
                "width": 28.00,
                "draft": 9.00,
            },
            {
                "name": "DEMO General Cargo Vessel 03",
                "imo_number": "9000012",
                "mmsi": "600000012",
                "vessel_type": Vessel.VesselType.GENERAL_CARGO,
                "length_overall": 150.00,
                "width": 22.00,
                "draft": 7.50,
            },
        ]

        for vessel_data in vessels:
            Vessel.objects.update_or_create(
                mmsi=vessel_data["mmsi"],
                defaults=vessel_data,
            )

    def seed_berths(self):
        berths = [
            {
                "name": "DEMO Berth 01",
                "location": Point(39.65, -4.05, srid=4326),
                "max_vessel_length": 330.00,
                "max_vessel_draft": 14.00,
                "status": Berth.OperationalStatus.ACTIVE,
            },
            {
                "name": "DEMO Berth 02",
                "location": Point(39.66, -4.04, srid=4326),
                "max_vessel_length": 250.00,
                "max_vessel_draft": 12.00,
                "status": Berth.OperationalStatus.ACTIVE,
            },
            {
                "name": "DEMO Berth 03",
                "location": Point(39.67, -4.03, srid=4326),
                "max_vessel_length": 200.00,
                "max_vessel_draft": 10.00,
                "status": Berth.OperationalStatus.MAINTENANCE,
            },
        ]

        for berth_data in berths:
            Berth.objects.update_or_create(
                name=berth_data["name"],
                defaults=berth_data,
            )

    def seed_vessel_positions(self):
        now = timezone.now()

        positions = [
            {
                "imo_number": "9000001",
                "longitude": 39.68,
                "latitude": -4.06,
                "speed": 4.5,
                "course": 135.0,
                "minutes_ago": 30,
            },
            {
                "imo_number": "9000001",
                "longitude": 39.67,
                "latitude": -4.07,
                "speed": 5.2,
                "course": 135.0,
                "minutes_ago": 15,
            },
            {
                "imo_number": "9000001",
                "longitude": 39.66,
                "latitude": -4.08,
                "speed": 3.8,
                "course": 135.0,
                "minutes_ago": 0,
            },
            {
                "imo_number": "9000002",
                "longitude": 39.70,
                "latitude": -4.03,
                "speed": 2.1,
                "course": 180.0,
                "minutes_ago": 0,
            },
            {
                "imo_number": "9000003",
                "longitude": 39.72,
                "latitude": -4.01,
                "speed": 0.0,
                "course": 90.0,
                "minutes_ago": 0,
            },
        ]

        for item in positions:
            vessel = Vessel.objects.get(imo_number=item["imo_number"])
            recorded_at = now - timedelta(minutes=item["minutes_ago"])

            VesselPosition.objects.update_or_create(
                vessel=vessel,
                recorded_at=recorded_at,
                defaults={
                    "position": Point(
                        item["longitude"],
                        item["latitude"],
                        srid=4326,
                    ),
                    "speed_over_ground": item["speed"],
                    "course_over_ground": item["course"],
                    "source": VesselPosition.Source.DEMO,
                },
            )

    def seed_marine_conditions(self):
        now = timezone.now()

        conditions = [
            {
                "longitude": 39.66,
                "latitude": -4.05,
                "minutes_ago": 0,
                "water_level": 2.15,
                "current_speed": 0.65,
                "current_direction": 135.0,
                "wind_speed": 4.20,
            },
            {
                "longitude": 39.68,
                "latitude": -4.04,
                "minutes_ago": 30,
                "water_level": 2.08,
                "current_speed": 0.72,
                "current_direction": 140.0,
                "wind_speed": 4.50,
            },
            {
                "longitude": 39.70,
                "latitude": -4.03,
                "minutes_ago": 60,
                "water_level": 1.98,
                "current_speed": 0.80,
                "current_direction": 145.0,
                "wind_speed": 4.80,
            },
        ]

        for item in conditions:
            recorded_at = now - timedelta(minutes=item["minutes_ago"])

            MarineCondition.objects.update_or_create(
                location=Point(
                    item["longitude"],
                    item["latitude"],
                    srid=4326,
                ),
                recorded_at=recorded_at,
                source=MarineCondition.DataSource.DEMO,
                defaults={
                    "water_level": item["water_level"],
                    "current_speed": item["current_speed"],
                    "current_direction": item["current_direction"],
                    "wind_speed": item["wind_speed"],
                },
            )

    def seed_scenarios(self):
        Scenario.objects.update_or_create(
            name="DEMO Standard Port Operations",
            defaults={
                "description": (
                    "Demonstration scenario for exploring vessel queueing, "
                    "berth allocation, and the effects of marine conditions "
                    "on port operations."
                ),
                "parameters": {
                    "simulation_hours": 24,
                    "expected_vessel_arrivals": 12,
                    "average_service_time_hours": 8,
                    "arrival_interval_hours": 2,
                    "available_berths": 2,
                    "marine_conditions_enabled": True,
                    "ai_predictions_enabled": False,
                },
                "status": Scenario.Status.READY,
            },
        )
