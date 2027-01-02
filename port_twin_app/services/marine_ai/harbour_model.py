"""Harbour-specific autoregressive Fourier Neural Operator."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import FNOBlock

MODEL_VERSION = "harbour-fno-0.1.0"

INPUT_CHANNELS = 13
OUTPUT_CHANNELS = 3
FORECAST_INTERVAL_SECONDS = 3600
FORECAST_STEPS = 12

INPUT_CHANNEL_ORDER = (
    "water_level_m",
    "current_u_ms",
    "current_v_ms",
    "bathymetry_m",
    "water_mask",
    "normalized_easting",
    "normalized_northing",
    "wind_u_ms",
    "wind_v_ms",
    "tide_amplitude_m",
    "tide_phase_sin",
    "tide_phase_cos",
    "east_boundary_indicator",
)

OUTPUT_CHANNEL_ORDER = (
    "water_level_m",
    "current_u_ms",
    "current_v_ms",
)


class HarbourFNO(nn.Module):
    """Predict the next hourly harbour hydrodynamic state.

    Inputs have shape [batch, 13, northing, easting].
    Outputs have shape [batch, 3, northing, easting].
    """

    def __init__(
        self,
        width: int = 24,
        modes_x: int = 8,
        modes_y: int = 8,
        layers: int = 4,
        padding: int = 8,
    ) -> None:
        super().__init__()

        if width < 1:
            raise ValueError("width must be positive.")
        if modes_x < 1 or modes_y < 1:
            raise ValueError("Fourier mode counts must be positive.")
        if layers < 1:
            raise ValueError("layers must be positive.")
        if padding < 1:
            raise ValueError("padding must be positive.")

        self.width = width
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.layers = layers
        self.padding = padding

        self.input_projection = nn.Conv2d(
            INPUT_CHANNELS,
            width,
            kernel_size=1,
        )

        self.blocks = nn.ModuleList(
            FNOBlock(width, modes_x, modes_y) for _ in range(layers)
        )

        self.output_projection = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, OUTPUT_CHANNELS, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(
                "Inputs must have shape [batch, channels, northing, easting]."
            )

        if inputs.shape[1] != INPUT_CHANNELS:
            raise ValueError(
                f"Expected {INPUT_CHANNELS} input channels; received {inputs.shape[1]}."
            )

        if not torch.isfinite(inputs).all():
            raise ValueError("Model inputs contain NaN or infinite values.")

        height, width = inputs.shape[-2:]

        if height <= self.padding or width <= self.padding:
            raise ValueError("Spatial dimensions must exceed the configured padding.")

        # Replication padding avoids the opposite-edge coupling caused by
        # applying Fourier transforms directly to the unpadded domain.
        features = F.pad(
            inputs,
            (
                self.padding,
                self.padding,
                self.padding,
                self.padding,
            ),
            mode="replicate",
        )

        features = self.input_projection(features)

        for block in self.blocks:
            features = block(features)

        outputs = self.output_projection(features)

        p = self.padding
        return outputs[..., p:-p, p:-p]
