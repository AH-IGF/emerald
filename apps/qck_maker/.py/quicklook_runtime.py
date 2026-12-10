"""Safe local execution support for the Streamlit quicklook interface."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Mapping
import uuid

from quicklook_config import QuicklookConfig, load_config


CODE_DIR = Path(__file__).resolve().parent
QUICKLOOK_DIR = CODE_DIR.parent
APPS_DIR = QUICKLOOK_DIR.parent
TEMPLATE_CONFIG = APPS_DIR / "qck_maker.toml"
ENGINE_SCRIPT = CODE_DIR / "quicklook_engine.py"
RUNS_DIR = QUICKLOOK_DIR / "runtime_runs"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
RESULT_MARKER = "QUICKLOOK_EXECUTED"


@dataclass(frozen=True)
class ExecutionResult:
    """Artifacts and logs produced by one direct Python-engine run."""

    run_dir: Path
    runtime_config: Path
    engine_script: Path
    workflow: str
    return_code: int
    log: str
    result_images: tuple[Path, ...]
    verified_channels: tuple[int, ...] | None
    verified_altitude_m: float | None

    @property
    def succeeded(self) -> bool:
        """Whether execution and runtime verification both succeeded."""
        return (
            self.return_code == 0
            and self.verified_channels is not None
            and self.verified_altitude_m is not None
        )


def load_template_data() -> dict[str, Any]:
    """Return the documented template as a mutable dictionary."""
    import tomllib

    path = TEMPLATE_CONFIG
    if not path.is_file():
        path = path.with_name("qck_maker.example.toml")
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _toml_value(value: Any) -> str:
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) in (int, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported runtime TOML value: {value!r}")


def dump_toml(data: Mapping[str, Any]) -> str:
    """Serialize the nested quicklook schema without changing the template."""
    lines = [
        "# Runtime configuration generated locally by streamlit_quicklook.py.",
        "# This disposable file does not replace qck_maker.toml.",
        "",
    ]

    def emit(table: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        scalars = [(key, value) for key, value in table.items() if not isinstance(value, dict)]
        children = [(key, value) for key, value in table.items() if isinstance(value, dict)]
        lines.append(f"[{'.'.join(prefix)}]")
        for key, value in scalars:
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
        for key, value in children:
            emit(value, (*prefix, key))

    for root_key, root_value in data.items():
        if not isinstance(root_value, dict):
            raise TypeError(f"Root TOML key {root_key!r} must be a table")
        emit(root_value, (root_key,))
    return "\n".join(lines).rstrip() + "\n"


def new_run_directory(purpose: str = "run") -> Path:
    """Return a unique directory under apps/runtime_runs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RUNS_DIR / f"{purpose}_{timestamp}_{uuid.uuid4().hex[:8]}"


def create_runtime_config(
    data: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
) -> tuple[Path, QuicklookConfig]:
    """Write a separate runtime TOML and validate it immediately."""
    target = run_dir or new_run_directory("validate")
    target.mkdir(parents=True, exist_ok=False)
    runtime_path = (target / "runtime_config.toml").resolve()
    runtime_path.write_text(dump_toml(data), encoding="utf-8")
    return runtime_path, load_config(runtime_path)


def output_directories(config: QuicklookConfig) -> tuple[Path, ...]:
    """Return active directories in which this run may create images."""
    campaign = config.run.dataset.campaign_name
    directories = {Path(config.installation.quicklook_output_root) / campaign}
    if config.optional.vdr["enabled"]:
        directories.add(Path(config.installation.vdr_processed_root) / campaign)
    return tuple(path.resolve() for path in directories)


def snapshot_images(directories: tuple[Path, ...]) -> dict[Path, tuple[int, int]]:
    """Record size and modification time for existing result images."""
    snapshot: dict[Path, tuple[int, int]] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                stat = path.stat()
                snapshot[path.resolve()] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def changed_images(
    before: Mapping[Path, tuple[int, int]],
    directories: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Return only images newly created or modified after the snapshot."""
    after = snapshot_images(directories)
    changed = [path for path, signature in after.items() if before.get(path) != signature]
    return tuple(sorted(changed, key=lambda path: path.stat().st_mtime_ns))


def verify_engine_log(
    log: str,
    expected: QuicklookConfig,
    expected_workflow: str,
) -> tuple[tuple[int, ...], float]:
    """Verify runtime channel IDs, processing altitude, and workflow."""
    matches = re.findall(
        rf"{RESULT_MARKER}\|channels=(\[[^\n]+\])"
        rf"\|altitude_m=([^\s|]+)\|workflow=(main|ratios)",
        log,
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"Quicklook engine must report one {RESULT_MARKER} marker; "
            f"found {len(matches)}"
        )
    channels = tuple(int(value) for value in json.loads(matches[0][0]))
    altitude = float(matches[0][1])
    workflow = matches[0][2]
    if channels != expected.run.channel_ids:
        raise RuntimeError(
            f"Executed channels differ: expected={expected.run.channel_ids!r}, "
            f"reported={channels!r}"
        )
    if altitude != expected.run.maximum_altitude_m:
        raise RuntimeError(
            f"Executed altitude differs: expected={expected.run.maximum_altitude_m!r}, "
            f"reported={altitude!r}"
        )
    if workflow != expected_workflow:
        raise RuntimeError(
            f"Executed workflow differs: expected={expected_workflow!r}, "
            f"reported={workflow!r}"
        )
    return channels, altitude


def execute_quicklook(
    data: Mapping[str, Any],
    *,
    workflow: str = "main",
    log_callback: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """Validate, prepare, execute, verify, and reconcile one local run."""
    if workflow not in {"main", "ratios"}:
        raise ValueError(
            f"workflow: expected 'main' or 'ratios'; problematic value={workflow!r}"
        )
    run_dir = new_run_directory()
    runtime_config, validated = create_runtime_config(data, run_dir=run_dir)
    if workflow == "ratios" and not (
        validated.ratio_plots.ratio_470_387_modes
        or validated.ratio_plots.ratio_408_387_modes
    ):
        raise ValueError(
            "ratio_plots: select at least one ratio mode before starting the "
            "ratio workflow; problematic value=[]"
        )
    if not ENGINE_SCRIPT.is_file():
        raise FileNotFoundError(f"Quicklook engine does not exist: {ENGINE_SCRIPT}")
    directories = output_directories(validated)
    before = snapshot_images(directories)
    command = [
        sys.executable,
        str(ENGINE_SCRIPT),
        str(runtime_config),
        "--workflow",
        workflow,
    ]
    process = subprocess.Popen(
        command,
        cwd=run_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    log_lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        log_lines.append(line)
        if log_callback is not None:
            log_callback("".join(log_lines))
    return_code = process.wait()
    log = "".join(log_lines)
    channels: tuple[int, ...] | None = None
    altitude: float | None = None
    if return_code == 0:
        channels, altitude = verify_engine_log(log, validated, workflow)
    images = changed_images(before, directories)
    return ExecutionResult(
        run_dir=run_dir,
        runtime_config=runtime_config,
        engine_script=ENGINE_SCRIPT,
        workflow=workflow,
        return_code=return_code,
        log=log,
        result_images=images,
        verified_channels=channels,
        verified_altitude_m=altitude,
    )
