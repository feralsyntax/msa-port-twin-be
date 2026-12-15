from datetime import UTC, datetime
from pathlib import Path

from django.test import TestCase, override_settings

from port_twin_app.models import Vessel, VesselPosition
from port_twin_app.services.ais.decoder import AISDecoder
from port_twin_app.services.ais.ingestion import AISIngestionService
from scripts.generate_ais_replay import generate_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPLAY_FILE = PROJECT_ROOT / "data/raw/ais/mombasa_demo_replay.nmea"

EXPECTED_MESSAGES = 1164
EXPECTED_VESSELS = 12
EXPECTED_POSITIONS_PER_VESSEL = 97


class AISReplayDatasetTests(TestCase):
    def setUp(self):
        self.sentences = REPLAY_FILE.read_text(encoding="ascii").splitlines()

        self.decoder = AISDecoder()

    def test_generator_is_deterministic(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)

        first = generate_records(start, seed=42)
        second = generate_records(start, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(len(first), EXPECTED_MESSAGES)

    def test_dataset_decodes_without_failures(self):
        messages = self.decoder.decode_sentences(self.sentences)

        self.assertEqual(len(self.sentences), EXPECTED_MESSAGES)
        self.assertEqual(len(messages), EXPECTED_MESSAGES)
        self.assertEqual(
            len({message.mmsi for message in messages}),
            EXPECTED_VESSELS,
        )

    def test_dataset_preserves_replay_timestamps(self):
        messages = self.decoder.decode_sentences(self.sentences)

        timestamps = [message.received_at for message in messages]

        self.assertTrue(all(timestamp.tzinfo is not None for timestamp in timestamps))
        self.assertEqual(
            min(timestamps),
            datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        )
        self.assertEqual(
            max(timestamps),
            datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
        )

    @override_settings(
        AIS_SOURCE="replay",
        AIS_DEDUP_WINDOW_SECONDS=10,
    )
    def test_dataset_ingests_and_deduplicates(self):
        messages = self.decoder.decode_sentences(self.sentences)
        service = AISIngestionService()

        first_result = service.ingest(messages)

        self.assertEqual(first_result["received"], EXPECTED_MESSAGES)
        self.assertEqual(
            first_result["positions_created"],
            EXPECTED_MESSAGES,
        )
        self.assertEqual(first_result["duplicates"], 0)
        self.assertEqual(first_result["vessels_created"], EXPECTED_VESSELS)

        self.assertEqual(Vessel.objects.count(), EXPECTED_VESSELS)
        self.assertEqual(
            VesselPosition.objects.filter(source=VesselPosition.Source.AIS).count(),
            EXPECTED_MESSAGES,
        )

        second_result = service.ingest(messages)

        self.assertEqual(second_result["duplicates"], EXPECTED_MESSAGES)
        self.assertEqual(second_result["positions_created"], 0)

        self.assertEqual(
            VesselPosition.objects.filter(source=VesselPosition.Source.AIS).count(),
            EXPECTED_MESSAGES,
        )

    @override_settings(
        AIS_SOURCE="replay",
        AIS_DEDUP_WINDOW_SECONDS=10,
    )
    def test_each_vessel_has_an_ordered_24_hour_track(self):
        messages = self.decoder.decode_sentences(self.sentences)
        AISIngestionService().ingest(messages)

        vessels = Vessel.objects.all()

        self.assertEqual(vessels.count(), EXPECTED_VESSELS)

        for vessel in vessels:
            positions = list(
                VesselPosition.objects.filter(
                    vessel=vessel,
                    source=VesselPosition.Source.AIS,
                ).order_by("recorded_at")
            )

            self.assertEqual(
                len(positions),
                EXPECTED_POSITIONS_PER_VESSEL,
                msg=f"Unexpected position count for {vessel.mmsi}",
            )

            timestamps = [position.recorded_at for position in positions]

            self.assertEqual(timestamps, sorted(timestamps))
            self.assertEqual(
                timestamps[0],
                datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
            )
            self.assertEqual(
                timestamps[-1],
                datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
            )
