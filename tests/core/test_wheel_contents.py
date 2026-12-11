"""Every non-.py file under src/switchboard (policy YAML, seed JSONL, py.typed) is in the wheel."""

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "switchboard"
SKIP_DIRS = {"__pycache__"}


def test_package_data_in_wheel(tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(ROOT)],
        check=True,
        capture_output=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    in_wheel = set(zipfile.ZipFile(wheel).namelist())
    data = {
        p.relative_to(PACKAGE.parent).as_posix()
        for p in PACKAGE.rglob("*")
        if p.is_file() and p.suffix not in {".py", ".pyc"} and not SKIP_DIRS & set(p.parts)
    }
    assert "switchboard/py.typed" in data
    assert data - in_wheel == set()
