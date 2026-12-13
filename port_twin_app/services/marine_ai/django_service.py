"""Django integration helpers for marine AI inference."""

from functools import lru_cache
from pathlib import Path

from django.conf import settings

from port_twin_app.services.marine_ai.modelarts import (
    ModelArtsInferenceService,
)
from port_twin_app.services.marine_ai.profiles import (
    get_serving_profile,
)


@lru_cache(maxsize=4)
def get_marine_inference_service(
    checkpoint_path,
    backend="local",
    endpoint_url="",
    token="",
    timeout=30.0,
    model_version="modelarts-unknown",
    profile_id="fno-0.4.0",
):
    """Return the inference service for a validated model profile."""
    profile = get_serving_profile(profile_id)

    if backend == "local":
        from port_twin_app.services.marine_ai.inference import (
            MarineInferenceService,
        )

        service = MarineInferenceService(
            checkpoint_path=Path(checkpoint_path),
        )

        if service.model_version != profile.model_version:
            raise ValueError(
                f"Checkpoint model version {service.model_version!r} does not "
                f"match selected profile {profile.profile_id!r}."
            )

        if service.prediction_mode != profile.prediction_mode:
            raise ValueError(
                f"Checkpoint prediction mode {service.prediction_mode!r} does "
                f"not match selected profile {profile.profile_id!r}."
            )

        if service.contract_version != profile.contract_version:
            raise ValueError(
                f"Checkpoint contract version {service.contract_version!r} "
                f"does not match selected profile {profile.profile_id!r}."
            )

        return service

    if backend == "modelarts":
        if not endpoint_url:
            raise ValueError(
                "MARINE_AI_MODELARTS_ENDPOINT must be configured "
                "when MARINE_AI_BACKEND=modelarts."
            )

        return ModelArtsInferenceService(
            endpoint_url=endpoint_url,
            token=token,
            timeout=timeout,
            model_version=model_version,
        )

    raise ValueError(f"Unsupported marine AI backend: {backend}")


def get_configured_marine_inference_service(profile_id=None):
    """Resolve the configured inference service for a selected profile."""
    profile = get_serving_profile(profile_id or settings.MARINE_AI_MODEL_PROFILE)

    return get_marine_inference_service(
        checkpoint_path=settings.MARINE_AI_CHECKPOINT,
        profile_id=profile.profile_id,
        backend=settings.MARINE_AI_BACKEND,
        endpoint_url=settings.MARINE_AI_MODELARTS_ENDPOINT,
        token=settings.MARINE_AI_MODELARTS_TOKEN,
        timeout=settings.MARINE_AI_MODELARTS_TIMEOUT,
        model_version=settings.MARINE_AI_MODELARTS_VERSION,
    )
