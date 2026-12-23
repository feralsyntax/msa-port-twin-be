
from django.db import migrations, models
from django.db.models import Exists, OuterRef


def classify_existing_vessels(apps, schema_editor):
    Vessel = apps.get_model("port_twin_app", "Vessel")
    VesselPosition = apps.get_model("port_twin_app", "VesselPosition")

    database = schema_editor.connection.alias

    # Seeded demonstration vessels take precedence.
    Vessel.objects.using(database).filter(
        name__startswith="DEMO "
    ).update(source="demo")

    # Classify non-demo vessels with an AIS position history.
    ais_positions = VesselPosition.objects.using(database).filter(
        vessel_id=OuterRef("pk"),
        source="ais",
    )

    Vessel.objects.using(database).annotate(
        has_ais_position=Exists(ais_positions)
    ).exclude(
        source="demo"
    ).filter(
        has_ais_position=True
    ).update(source="ais")


class Migration(migrations.Migration):

    dependencies = [
        ("port_twin_app", "0019_alter_vesselposition_source"),
    ]

    operations = [
        migrations.AddField(
            model_name="vessel",
            name="source",
            field=models.CharField(
                choices=[
                    ("ais", "AIS"),
                    ("frontend", "Frontend"),
                    ("demo", "Demo"),
                ],
                db_index=True,
                default="frontend",
                max_length=16,
            ),
        ),
        migrations.RunPython(
            classify_existing_vessels,
            reverse_code=migrations.RunPython.noop,
        ),
    ]
