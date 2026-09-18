"""Load the shared, unchanged TTK scorer."""
from pathlib import Path

_source = Path(__file__).resolve().parents[1] / "common" / "scorer_lift.py"
exec(compile(_source.read_bytes(), str(_source), "exec"), globals())
