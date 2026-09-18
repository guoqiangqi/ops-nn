"""Load the shared reference-leg implementation without duplicating it."""
from pathlib import Path

_source = Path(__file__).resolve().parents[1] / "common" / "legs_common.py"
exec(compile(_source.read_bytes(), str(_source), "exec"), globals())
