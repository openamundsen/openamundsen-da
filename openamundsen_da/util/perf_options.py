"""Dependency-free performance plot options shared by the CLI and monitor."""

import argparse


DEFAULT_METRICS = ("host-cpu", "ram", "project-size", "temperature")
METRIC_GUIDE = {
    "model-cpu": (
        "Process CPU utilization",
        "is the share of available CPU capacity in use (80–100% is high during parallel computation). "
        "Low utilization and low pressure may justify more workers when parallel work is available.",
    ),
    "cpu-wait": (
        "CPU pressure",
        "(Linux PSI some avg60) measures scheduling delay for tasks ready to run. High utilization "
        "with low pressure indicates little delay. Sustained pressure can favor fewer workers or a larger CPU allocation.",
    ),
    "host-cpu": (
        "System CPU utilization",
        "measures CPU time across all visible logical CPUs. On a system with two hardware threads per "
        "core, 50% can indicate one fully occupied hardware thread per physical core.",
    ),
    "ram": (
        "System RAM utilization",
        "shows the share of physical memory unavailable for new work. Additional workers require enough "
        "available RAM to cover their measured peaks and leave room for temporary increases.",
    ),
    "project-size": (
        "Project size",
        "shows the disk space occupied by project files. Higher concurrency requires sufficient free "
        "disk space for remaining outputs and temporary files from concurrently active workers.",
    ),
    "temperature": (
        "CPU sensor temperature",
        "is the temperature reported by the available CPU sensor. Sustained temperatures near the "
        "documented hardware limit may warrant checking for thermal throttling.",
    ),
}


def add_perf_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the same performance selection at each run entry point."""
    def parse(value: str) -> tuple[str, ...]:
        metrics = tuple(dict.fromkeys(value.split(",")))
        if set(metrics) - METRIC_GUIDE.keys():
            raise argparse.ArgumentTypeError("Choose from " + ", ".join(METRIC_GUIDE))
        return metrics

    parser.add_argument("--perf-metrics", type=parse, help="Comma-separated metrics: " + ", ".join(METRIC_GUIDE))
    parser.add_argument("--no-perf-footer", action="store_true", help="Hide the performance plot reading guide")
