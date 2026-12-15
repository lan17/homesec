"""Behavioral tests for runtime assembly and partial-build cleanup."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest

from homesec.interfaces import WorkerCapacityConfigurable
from homesec.models.config import (
    AlertPolicyConfig,
    CameraConfig,
    CameraSourceConfig,
    Config,
    NotifierConfig,
    StateStoreConfig,
    StorageConfig,
)
from homesec.models.filter import FilterConfig, FilterResult
from homesec.models.vlm import AnalysisResult, VLMConfig
from homesec.notifiers.multiplex import NotifierEntry
from homesec.plugins.analyzers.openai import OpenAIConfig
from homesec.plugins.filters.yolo import YoloFilterConfig
from homesec.plugins.registry import PluginType
from homesec.plugins.storage.dropbox import DropboxStorageConfig
from homesec.runtime.assembly import RuntimeAssembler
from homesec.runtime.models import RuntimeBundle
from homesec.sources.local_folder import LocalFolderSourceConfig


class _StubStorage:
    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout


class _StubNotifier:
    def __init__(self) -> None:
        self.shutdown_called = False

    async def send(self, alert: object) -> None:
        _ = alert

    async def ping(self) -> bool:
        return True

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout
        self.shutdown_called = True


class _StubFilter:
    def __init__(self) -> None:
        self.shutdown_called = False

    async def detect(self, video_path: object, overrides: object | None = None) -> FilterResult:
        _ = video_path
        _ = overrides
        return FilterResult(
            detected_classes=[],
            confidence=0.0,
            model="stub",
            sampled_frames=0,
        )

    async def ping(self) -> bool:
        return True

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout
        self.shutdown_called = True


class _StubVLM:
    async def analyze(
        self, video_path: object, filter_result: object, config: object
    ) -> AnalysisResult:
        _ = video_path
        _ = filter_result
        _ = config
        return AnalysisResult(risk_level="low", activity_type="none", summary="none")

    async def ping(self) -> bool:
        return True

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout


class _StubAlertPolicy:
    def should_notify(
        self,
        camera_name: str,
        filter_result: object,
        analysis: object,
    ) -> tuple[bool, str]:
        _ = camera_name
        _ = filter_result
        _ = analysis
        return False, "stub"


class _StubSource:
    def __init__(self, *, camera_name: str, fail_timeout: bool = False) -> None:
        self.camera_name = camera_name
        self.fail_timeout = fail_timeout
        self.shutdown_called = False

    def register_callback(self, callback: object) -> None:
        _ = callback

    async def start(self) -> None:
        if self.fail_timeout:
            await asyncio.sleep(0.05)
            return

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout
        self.shutdown_called = True


class _SlowShutdownComponent:
    def __init__(self) -> None:
        self.shutdown_called = False

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout
        self.shutdown_called = True
        await asyncio.sleep(0.05)


class _FailOnRetentionPipeline:
    def start_recovery(self) -> None:
        pass

    def __init__(self) -> None:
        self.retention_requested = False

    def request_retention_prune(
        self, *, reason: str, clip_local_path: object | None = None
    ) -> None:
        _ = reason
        _ = clip_local_path
        self.retention_requested = True
        raise AssertionError("Startup should not trigger retention prune request")

    async def shutdown(self, timeout: float | None = None) -> None:
        _ = timeout


def _make_config(*, run_mode: str = "trigger_only") -> Config:
    return Config(
        cameras=[
            CameraConfig(
                name="front",
                source=CameraSourceConfig(
                    backend="local_folder",
                    config=LocalFolderSourceConfig(watch_dir="/tmp/front", poll_interval=1.0),
                ),
            )
        ],
        storage=StorageConfig(
            backend="dropbox",
            config=DropboxStorageConfig(root="/homecam"),
        ),
        state_store=StateStoreConfig(dsn="postgresql://user:pass@localhost/db"),
        notifiers=[NotifierConfig(backend="mqtt", config={"host": "localhost"})],
        filter=FilterConfig(
            backend="yolo",
            config=YoloFilterConfig(model_path="yolov8n.pt"),
        ),
        vlm=VLMConfig(
            backend="openai",
            run_mode=run_mode,
            config=OpenAIConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
            trigger_classes=["person"],
        ),
        alert_policy=AlertPolicyConfig(backend="default", config={}),
    )


def _make_assembler(notifier: _StubNotifier) -> RuntimeAssembler:
    return RuntimeAssembler(
        storage=_StubStorage(),
        # Repository is not exercised in these runtime-assembly tests.
        repository=cast(Any, object()),
        notifier_factory=lambda _config: (
            notifier,
            [NotifierEntry(name="stub", notifier=notifier)],
        ),
        notifier_health_logger=_noop_notifier_health,
        alert_policy_factory=lambda _config: _StubAlertPolicy(),
        source_factory=lambda _config: ([], {}),
    )


async def _noop_notifier_health(entries: list[NotifierEntry]) -> None:
    _ = entries


@pytest.mark.asyncio
async def test_runtime_assembly_cleans_notifier_when_filter_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial build should clean notifier if filter plugin creation fails."""
    # Given: Runtime assembly with notifier created and filter loader failing
    notifier = _StubNotifier()
    assembler = _make_assembler(notifier)
    config = _make_config()

    def _raise_filter_error(_: object) -> object:
        raise RuntimeError("filter build failed")

    monkeypatch.setattr("homesec.runtime.assembly.load_filter", _raise_filter_error)

    # When: Building runtime bundle
    with pytest.raises(RuntimeError, match="filter build failed"):
        await assembler.build_bundle(config, generation=1)

    # Then: Notifier is shut down during partial-build cleanup
    assert notifier.shutdown_called is True


@pytest.mark.asyncio
async def test_runtime_assembly_cleans_filter_and_notifier_when_analyzer_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial build should clean all created plugins when analyzer creation fails."""
    # Given: Runtime assembly with notifier + filter created and analyzer loader failing
    notifier = _StubNotifier()
    filter_plugin = _StubFilter()
    assembler = _make_assembler(notifier)
    config = _make_config()

    monkeypatch.setattr("homesec.runtime.assembly.load_filter", lambda _cfg: filter_plugin)

    def _raise_analyzer_error(_: object) -> object:
        raise RuntimeError("analyzer build failed")

    monkeypatch.setattr("homesec.runtime.assembly.load_analyzer", _raise_analyzer_error)

    # When: Building runtime bundle
    with pytest.raises(RuntimeError, match="analyzer build failed"):
        await assembler.build_bundle(config, generation=1)

    # Then: Created components are shut down during partial-build cleanup
    assert notifier.shutdown_called is True
    assert filter_plugin.shutdown_called is True


@pytest.mark.asyncio
@pytest.mark.parametrize("opts_in", [True, False])
async def test_runtime_assembly_passes_capacity_through_optional_analyzer_capability(
    monkeypatch: pytest.MonkeyPatch, opts_in: bool
) -> None:
    # Given: An analyzer at the registry boundary and explicit runtime VLM capacity.
    config = _make_config()
    config.concurrency.vlm_workers = 3
    capacities: list[int] = []

    class ConfigurableAnalyzer(_StubVLM, WorkerCapacityConfigurable):
        def configure_workers(self, limit: int) -> None:
            capacities.append(limit)

    class LegacyAnalyzer(_StubVLM):
        def configure_workers(self) -> None:
            raise AssertionError("Methods on legacy plugins do not opt in")

    analyzer = ConfigurableAnalyzer() if opts_in else LegacyAnalyzer()

    def create_analyzer(kind: PluginType, backend: str, settings: object) -> _StubVLM:
        assert kind is PluginType.ANALYZER
        assert backend == config.vlm.backend
        assert settings is config.vlm.config
        return analyzer

    monkeypatch.setattr("homesec.plugins.analyzers.load_plugin", create_analyzer)
    monkeypatch.setattr("homesec.runtime.assembly.load_filter", lambda _cfg: _StubFilter())
    assembler = _make_assembler(_StubNotifier())

    # When: Runtime assembly loads the analyzer using the normal category loader.
    runtime = await assembler.build_bundle(config, generation=1)

    # Then: Opt-in gets the capacity and both analyzers accept normal stage inputs.
    try:
        assert capacities == ([3] if opts_in else [])
        clip = Path("clip.mp4")
        result = await runtime.vlm_plugin.analyze(
            clip, await runtime.filter_plugin.detect(clip), config.vlm
        )
        assert result.summary == "none"
    finally:
        await assembler.shutdown_bundle(runtime)


@pytest.mark.asyncio
async def test_runtime_assembly_closes_analyzer_when_capacity_configuration_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: An opted-in analyzer that allocates a resource before configuration.
    released = asyncio.Event()

    class FailingAnalyzer(_StubVLM, WorkerCapacityConfigurable):
        def configure_workers(self, limit: int) -> None:
            raise ValueError(f"Cannot configure {limit} workers")

        async def shutdown(self, timeout: float | None = None) -> None:
            released.set()

    analyzer = FailingAnalyzer()
    monkeypatch.setattr("homesec.plugins.analyzers.load_plugin", lambda *_args: analyzer)
    monkeypatch.setattr("homesec.runtime.assembly.load_filter", lambda _cfg: _StubFilter())
    assembler = _make_assembler(_StubNotifier())

    # When: Runtime assembly configures the constructed analyzer.
    with pytest.raises(ValueError, match="Cannot configure"):
        await assembler.build_bundle(_make_config(), generation=1)

    # Then: Partial-build cleanup releases the analyzer too.
    assert released.is_set()


@pytest.mark.asyncio
async def test_runtime_assembly_skips_analyzer_load_when_run_mode_never(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_mode=never should avoid analyzer plugin instantiation at startup."""
    # Given: Runtime assembly with VLM disabled and filter creation stubbed
    notifier = _StubNotifier()
    filter_plugin = _StubFilter()
    assembler = _make_assembler(notifier)
    config = _make_config(run_mode="never")

    monkeypatch.setattr("homesec.runtime.assembly.load_filter", lambda _cfg: filter_plugin)

    def _fail_if_called(_: object) -> object:
        raise AssertionError("load_analyzer should not run when run_mode=never")

    monkeypatch.setattr("homesec.runtime.assembly.load_analyzer", _fail_if_called)

    # When: Building a runtime bundle
    runtime = await assembler.build_bundle(config, generation=1)

    # Then: Runtime uses disabled analyzer semantics and bundle remains healthy
    try:
        assert await runtime.vlm_plugin.ping() is True
        analysis = await runtime.vlm_plugin.analyze(
            video_path=Path("/tmp/disabled-vlm-test.mp4"),
            filter_result=FilterResult(
                detected_classes=["person"],
                confidence=0.9,
                model="stub",
                sampled_frames=1,
            ),
            config=config.vlm,
        )
        assert analysis.activity_type == "skipped"
        assert analysis.summary == "VLM analysis disabled (run_mode=never)"
    finally:
        await assembler.shutdown_bundle(runtime)
    assert notifier.shutdown_called is True
    assert filter_plugin.shutdown_called is True


@pytest.mark.asyncio
async def test_runtime_assembly_start_timeout_cleans_started_sources() -> None:
    """Startup timeout should fail fast and clean up already-started sources."""
    # Given: A runtime bundle with one source started and one source timing out
    started_source = _StubSource(camera_name="front")
    timed_out_source = _StubSource(camera_name="garage", fail_timeout=True)
    notifier = _StubNotifier()
    assembler = RuntimeAssembler(
        storage=_StubStorage(),
        repository=cast(Any, object()),
        notifier_factory=lambda _config: (
            notifier,
            [NotifierEntry(name="stub", notifier=notifier)],
        ),
        notifier_health_logger=_noop_notifier_health,
        alert_policy_factory=lambda _config: _StubAlertPolicy(),
        source_factory=lambda _config: ([], {}),
        source_start_timeout_s=0.01,
    )
    runtime = RuntimeBundle(
        generation=1,
        config=_make_config(),
        config_signature="cfgsig",
        notifier=notifier,
        notifier_entries=[],
        filter_plugin=_StubFilter(),
        vlm_plugin=_StubVLM(),
        alert_policy=_StubAlertPolicy(),
        pipeline=cast(Any, _SlowShutdownComponent()),
        sources=[started_source, timed_out_source],
        sources_by_camera={"front": started_source, "garage": timed_out_source},
    )

    # When: Starting runtime bundle preflight
    with pytest.raises(RuntimeError, match="Source startup preflight failed"):
        await assembler.start_bundle(runtime)

    # Then: Already-started sources are cleaned up
    assert started_source.shutdown_called is True


@pytest.mark.asyncio
async def test_runtime_assembly_start_does_not_trigger_startup_retention_prune() -> None:
    """Successful startup should not request retention prune from runtime assembly."""
    # Given: A runtime bundle with healthy startup source and pipeline
    source = _StubSource(camera_name="front")
    pipeline = _FailOnRetentionPipeline()
    notifier = _StubNotifier()
    assembler = RuntimeAssembler(
        storage=_StubStorage(),
        repository=cast(Any, object()),
        notifier_factory=lambda _config: (
            notifier,
            [NotifierEntry(name="stub", notifier=notifier)],
        ),
        notifier_health_logger=_noop_notifier_health,
        alert_policy_factory=lambda _config: _StubAlertPolicy(),
        source_factory=lambda _config: ([source], {"front": source}),
    )
    runtime = RuntimeBundle(
        generation=1,
        config=_make_config(),
        config_signature="cfgsig",
        notifier=notifier,
        notifier_entries=[],
        filter_plugin=_StubFilter(),
        vlm_plugin=_StubVLM(),
        alert_policy=_StubAlertPolicy(),
        pipeline=cast(Any, pipeline),
        sources=[source],
        sources_by_camera={"front": source},
    )

    # When: Starting runtime bundle preflight
    await assembler.start_bundle(runtime)

    # Then: Runtime assembly startup does not invoke retention trigger
    assert pipeline.retention_requested is False


@pytest.mark.asyncio
async def test_runtime_assembly_component_shutdown_timeout_is_bounded() -> None:
    """Component shutdown should remain bounded when a plugin hangs."""
    # Given: A runtime bundle with a hanging component shutdown
    slow_component = _SlowShutdownComponent()
    notifier = _StubNotifier()
    assembler = RuntimeAssembler(
        storage=_StubStorage(),
        repository=cast(Any, object()),
        notifier_factory=lambda _config: (
            notifier,
            [NotifierEntry(name="stub", notifier=notifier)],
        ),
        notifier_health_logger=_noop_notifier_health,
        alert_policy_factory=lambda _config: _StubAlertPolicy(),
        source_factory=lambda _config: ([], {}),
        component_shutdown_timeout_s=0.01,
    )
    runtime = RuntimeBundle(
        generation=1,
        config=_make_config(),
        config_signature="cfgsig",
        notifier=notifier,
        notifier_entries=[],
        filter_plugin=slow_component,
        vlm_plugin=_StubVLM(),
        alert_policy=_StubAlertPolicy(),
        pipeline=cast(Any, _SlowShutdownComponent()),
        sources=[],
        sources_by_camera={},
    )

    # When: Shutting down the runtime bundle
    await asyncio.wait_for(assembler.shutdown_bundle(runtime), timeout=0.2)

    # Then: Shutdown returns without hanging
    assert slow_component.shutdown_called is True
