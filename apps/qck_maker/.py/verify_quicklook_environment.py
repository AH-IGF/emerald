"""Verify the Python environment required by the local quicklook application."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys


REQUIRED_MODULES = {
    "streamlit": "Streamlit interface",
    "emoral_processing": "scientific processing package",
    "numpy": "array processing",
    "pandas": "tabular data and Excel input",
    "xarray": "labeled scientific datasets",
    "matplotlib": "plotting",
    "scipy": "scientific algorithms",
    "sklearn": "compiled scientific algorithms",
    "netCDF4": "NetCDF input/output",
    "joblib": "parallel processing",
    "openpyxl": "Excel workbook input",
}


@dataclass(frozen=True)
class EnvironmentReport:
    """Result of validating the active application environment."""

    executable: Path
    expected_executable: Path
    versions: dict[str, str]
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        """Whether the intended interpreter and every dependency are available."""
        return not self.errors


def check_environment() -> EnvironmentReport:
    """Validate the interpreter identity and required imports."""
    executable = Path(sys.executable).resolve()
    configured_python = os.environ.get("ENV_PYTHON")
    expected = Path(configured_python).resolve() if configured_python else executable
    errors: list[str] = []
    versions: dict[str, str] = {}
    if executable != expected:
        errors.append(
            "Wrong Python interpreter: "
            f"expected {expected}, active interpreter is {executable}"
        )
    for module_name, purpose in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            versions[module_name] = str(getattr(module, "__version__", "installed"))
        except Exception as error:
            errors.append(
                f"Missing or unusable module {module_name!r} "
                f"({purpose}): {error}"
            )
    try:
        from sklearn.utils import murmurhash  # noqa: F401
    except Exception as error:
        errors.append(
            "scikit-learn's compiled NumPy extension is unusable "
            f"(possible NumPy binary incompatibility): {error}"
        )
    return EnvironmentReport(
        executable=executable,
        expected_executable=expected,
        versions=versions,
        errors=tuple(errors),
    )


def main() -> int:
    """Print a concise report for the Windows launcher."""
    report = check_environment()
    print(f"Python: {report.executable}")
    for module_name in REQUIRED_MODULES:
        version = report.versions.get(module_name)
        print(f"{module_name}: {version if version is not None else 'MISSING'}")
    if report.errors:
        print("\nEnvironment validation failed:")
        for error in report.errors:
            print(f"- {error}")
        return 1
    print("\nEnvironment validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
