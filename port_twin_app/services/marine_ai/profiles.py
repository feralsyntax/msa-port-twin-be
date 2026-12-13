"""Marine FNO model profiles and serving capabilities."""

from dataclasses import asdict, dataclass

from django.conf import settings


@dataclass(frozen=True)
class MarineModelProfile:
    profile_id: str
    model_version: str
    prediction_mode: str
    contract_version: str
    forecast_steps: int
    forecast_step_seconds: int
    serving_supported: bool
    description: str


PROFILES = {
    "fno-0.4.0": MarineModelProfile(
        profile_id="fno-0.4.0",
        model_version="fno-0.4.0",
        prediction_mode="residual",
        contract_version="2.0",
        forecast_steps=6,
        forecast_step_seconds=3600,
        serving_supported=True,
        description="Existing six-hourly residual FNO model.",
    ),
    "fno-0.5.0": MarineModelProfile(
        profile_id="fno-0.5.0",
        model_version="fno-0.5.0",
        prediction_mode="forcing_conditioned",
        contract_version="marine-fno-v2-1.0",
        forecast_steps=6,
        forecast_step_seconds=86400,
        serving_supported=False,
        description="Experimental forcing-conditioned FNO model.",
    ),
    "fno-real-0.1.0": MarineModelProfile(
        profile_id="fno-real-0.1.0",
        model_version="fno-real-0.1.0",
        prediction_mode="absolute",
        contract_version="marine-fno-real-1.0",
        forecast_steps=6,
        forecast_step_seconds=86400,
        serving_supported=False,
        description="Experimental real-data FNO model.",
    ),
}


def get_model_profile(profile_id=None):
    """Return a known profile, defaulting to the configured profile."""
    profile_id = profile_id or settings.MARINE_AI_MODEL_PROFILE

    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        supported_ids = ", ".join(PROFILES)
        raise ValueError(
            f"Unknown marine AI model profile {profile_id!r}. "
            f"Known profiles: {supported_ids}."
        ) from exc


def get_serving_profile(profile_id=None):
    """Return a profile only if its inference pipeline is integrated."""
    profile = get_model_profile(profile_id)

    if not profile.serving_supported:
        raise ValueError(
            f"Marine AI profile {profile.profile_id!r} is not supported for "
            "live serving. Its input preparation and inference pipeline "
            "have not been integrated."
        )

    return profile


def profile_metadata(profile):
    """Return a JSON-serializable snapshot of a profile."""
    return asdict(profile)
