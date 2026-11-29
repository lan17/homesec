"""Analyzer plugins and registry."""

from __future__ import annotations

from typing import cast

from homesec.interfaces import VLMAnalyzer, WorkerCapacityConfigurable
from homesec.models.vlm import VLMConfig
from homesec.plugins.registry import PluginType, load_plugin


def load_analyzer(config: VLMConfig, *, worker_capacity: int | None = None) -> VLMAnalyzer:
    """Load and instantiate a VLM analyzer plugin.

    Args:
        config: VLM configuration
        worker_capacity: Runtime capacity for plugins that opt in

    Returns:
        Configured VLMAnalyzer instance

    Raises:
        ValueError: If backend not found in registry
        ValidationError: If config validation fails
    """
    analyzer = cast(
        VLMAnalyzer,
        load_plugin(
            PluginType.ANALYZER,
            config.backend,
            config.config,
        ),
    )
    if worker_capacity is not None and isinstance(analyzer, WorkerCapacityConfigurable):
        analyzer.configure_workers(worker_capacity)
    return analyzer


__all__ = ["load_analyzer"]
