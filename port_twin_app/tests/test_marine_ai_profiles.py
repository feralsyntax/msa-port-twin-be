from django.test import SimpleTestCase, override_settings

from port_twin_app.services.marine_ai.profiles import (
    get_model_profile,
    get_serving_profile,
)


class MarineModelProfileTests(SimpleTestCase):
    @override_settings(MARINE_AI_MODEL_PROFILE="fno-0.4.0")
    def test_default_profile_is_supported_for_serving(self):
        profile = get_serving_profile()

        self.assertEqual(profile.model_version, "fno-0.4.0")
        self.assertEqual(profile.prediction_mode, "residual")
        self.assertEqual(profile.contract_version, "2.0")
        self.assertEqual(profile.forecast_steps, 6)
        self.assertEqual(profile.forecast_step_seconds, 3600)

    def test_experiment_b_profile_is_known_but_not_supported_for_serving(self):
        profile = get_model_profile("fno-0.5.0")

        self.assertFalse(profile.serving_supported)

        with self.assertRaisesMessage(ValueError, "not supported for live serving"):
            get_serving_profile("fno-0.5.0")

    def test_real_data_profile_is_known_but_not_supported_for_serving(self):
        profile = get_model_profile("fno-real-0.1.0")

        self.assertFalse(profile.serving_supported)

        with self.assertRaisesMessage(ValueError, "not supported for live serving"):
            get_serving_profile("fno-real-0.1.0")

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesMessage(ValueError, "Unknown marine AI model profile"):
            get_model_profile("fno-does-not-exist")
