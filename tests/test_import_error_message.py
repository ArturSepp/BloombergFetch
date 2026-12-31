"""Check missing-SDK guidance in isolated child processes.

Exercise the package import and checkout diagnostic without a Bloomberg session.
"""

import subprocess
import sys
from pathlib import Path


def test_missing_blpapi_guidance() -> None:
    """Keep the install command and the diagnostic's import category."""
    blocked = "import sys; sys.modules['blpapi'] = None; "
    result = subprocess.run([sys.executable, "-B", "-c", blocked + "import bbg_fetch"],
                            capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr
    assert ("python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi"
            in result.stderr)

    script = Path(__file__).resolve().parents[1] / "examples" / "diagnose_terminal.py"
    command = blocked + "import runpy; runpy.run_path(sys.argv[1], run_name='__main__')"
    diagnostic = subprocess.run([sys.executable, "-B", "-c", command, str(script)],
                                capture_output=True,
                                text=True)
    assert diagnostic.returncode == 1
    assert "category: import" in diagnostic.stdout
