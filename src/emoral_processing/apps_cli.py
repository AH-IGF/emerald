"""Console entry points for the EMORAL Streamlit applications."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
APPS_DIR = PROJECT_ROOT / "apps"


def _run_streamlit(app: Path, verifier: Path) -> int:
    """Validate and launch a repository-based Streamlit application."""
    if not app.is_file() or not verifier.is_file():
        print(f"Application files were not found below {app.parent.parent}.", file=sys.stderr)
        print(
            "Install emoral_processing from its source checkout with "
            "'python -m pip install -e .'.",
            file=sys.stderr,
        )
        return 2

    verification = subprocess.run([sys.executable, str(verifier)], check=False)
    if verification.returncode:
        return verification.returncode

    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app)],
        cwd=app.parent.parent,
    )


def quicklook() -> int:
    """Launch the quicklook Streamlit application."""
    app_dir = APPS_DIR / "qck_maker"
    return _run_streamlit(
        app_dir / ".py" / "streamlit_quicklook.py",
        app_dir / ".py" / "verify_quicklook_environment.py",
    )


def scc_optical() -> int:
    """Launch the SCC optical-products Streamlit application."""
    app_dir = APPS_DIR / "scc_evaluation"
    return _run_streamlit(
        app_dir / ".py" / "streamlit_app.py",
        app_dir / ".py" / "verify_environment.py",
    )


def scc_provision() -> int:
    """Launch the SCC provision Streamlit application."""
    app_dir = APPS_DIR / "scc_provision"
    return _run_streamlit(
        app_dir / ".py" / "streamlit_app.py",
        app_dir / ".py" / "verify_environment.py",
    )
