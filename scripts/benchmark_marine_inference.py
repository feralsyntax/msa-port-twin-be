"""Benchmark marine FNO inference latency and attach existing accuracy metrics."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "port_twin_proj.settings")

import django  # noqa: E402

django.setup()

import torch  # noqa: E402
from django.conf import settings  # noqa: E402

from port_twin_app.services.marine_ai.contracts import (  # noqa: E402
    MarineForecastConfig,
    MarineGrid,
    MarinePredictionRequest,
)
from port_twin_app.services.marine_ai.django_service import (  # noqa: E402
    get_marine_inference_service,
)

DEFAULT_ACCURACY_REPORT = PROJECT_ROOT / "artifacts" / "offshore_fno_evaluation.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "marine_fno_inference_benchmark.json"


def make_benchmark_request():
    """Build the deterministic 8x8 synthetic request used by inference tests."""

    ny, nx = 8, 8

    return MarinePredictionRequest(
        grid=MarineGrid(
            west=39.5,
            south=-4.2,
            east=39.8,
            north=-3.9,
            nx=nx,
            ny=ny,
        ),
        forecast=MarineForecastConfig(
            start_time="2026-01-01T00:00:00+00:00",
            steps=6,
            step_seconds=3600,
        ),
        bathymetry_m=[[20.0 for _ in range(nx)] for _ in range(ny)],
        initial_water_level_m=[[0.5 for _ in range(nx)] for _ in range(ny)],
        initial_current_u_ms=[[2.0 for _ in range(nx)] for _ in range(ny)],
        initial_current_v_ms=[[1.0 for _ in range(nx)] for _ in range(ny)],
    )


def percentile(values, percentile_value):
    """Return a linearly interpolated percentile."""

    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def load_accuracy_reference(path):
    """Load existing FNO-versus-persistence metrics without reevaluation."""

    data = json.loads(path.read_text(encoding="utf-8"))
    evaluation = data["evaluation"]

    return {
        "source_file": str(path.relative_to(PROJECT_ROOT)),
        "model_version": data["model_version"],
        "checkpoint": data["candidate_checkpoint"],
        "same_checkpoint_as_latency_benchmark": False,
        "domain": data.get("domain"),
        "samples": evaluation["samples"],
        "note": evaluation["note"],
        "fno": evaluation["fno"],
        "persistence": evaluation["persistence"],
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark marine FNO inference latency."
    )
    parser.add_argument(
        "--backend",
        choices=("local", "modelarts"),
        default="local",
        help="Inference backend to benchmark.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Local checkpoint path. Defaults to MARINE_AI_CHECKPOINT.",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=2,
        help="Number of untimed warm-up predictions.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of timed predictions.",
    )
    parser.add_argument(
        "--accuracy-report",
        type=Path,
        default=DEFAULT_ACCURACY_REPORT,
        help="Existing evaluation JSON to include in the report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output benchmark JSON path.",
    )
    args = parser.parse_args()

    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    return args


def get_cpu_name():
    """Return the CPU model name when available."""
    processor = platform.processor() or platform.uname().processor
    if processor:
        return processor

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text().splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[-1].strip()

    return "Unknown"


def main():
    args = parse_args()

    checkpoint_path = args.checkpoint or Path(settings.MARINE_AI_CHECKPOINT)
    accuracy_path = args.accuracy_report
    output_path = args.output

    if args.backend == "local" and not checkpoint_path.is_file():
        raise FileNotFoundError(f"Local checkpoint not found: {checkpoint_path}")

    if not accuracy_path.is_file():
        raise FileNotFoundError(f"Accuracy report not found: {accuracy_path}")

    profile_id = settings.MARINE_AI_MODEL_PROFILE

    service = get_marine_inference_service(
        checkpoint_path=str(checkpoint_path),
        backend=args.backend,
        endpoint_url=settings.MARINE_AI_MODELARTS_ENDPOINT,
        token=settings.MARINE_AI_MODELARTS_TOKEN,
        timeout=settings.MARINE_AI_MODELARTS_TIMEOUT,
        model_version=settings.MARINE_AI_MODELARTS_VERSION,
        profile_id=profile_id,
    )

    request = make_benchmark_request()

    for _ in range(args.warmups):
        service.predict(request)

    durations = []
    last_result = None

    for _ in range(args.runs):
        started = time.perf_counter()
        last_result = service.predict(request)
        durations.append(time.perf_counter() - started)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    accuracy_reference = load_accuracy_reference(accuracy_path)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "latency": {
            "backend": args.backend,
            "model_version": last_result.model_version,
            "contract_version": last_result.contract_version,
            "prediction_mode": getattr(service, "prediction_mode", None),
            "checkpoint": str(checkpoint_path),
            "warmup_runs": args.warmups,
            "timed_runs": args.runs,
            "measurement": (
                "Elapsed time around service.predict(); "
                "excludes service construction and checkpoint loading."
            ),
            "includes_network_round_trip": args.backend == "modelarts",
            "request": {
                "grid_nx": request.grid.nx,
                "grid_ny": request.grid.ny,
                "forecast_steps": request.forecast.steps,
                "step_seconds": request.forecast.step_seconds,
                "input_type": "synthetic inference-test fixture",
            },
            "seconds": {
                "median": statistics.median(durations),
                "p95": percentile(durations, 95),
                "min": min(durations),
                "max": max(durations),
            },
            "hardware": {
                "cpu": get_cpu_name(),
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            },
        },
        "accuracy_reference": accuracy_reference,
        "interpretation": (
            "Latency was measured using the configured serving checkpoint. "
            "Accuracy metrics are from a separate offshore candidate checkpoint "
            "and must not be interpreted as accuracy measurements of the "
            "latency-benchmarked checkpoint."
        ),
    }

    output_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nBenchmark report written to: {output_path}")


if __name__ == "__main__":
    main()
