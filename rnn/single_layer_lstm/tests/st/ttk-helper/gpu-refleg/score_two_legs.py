"""Load shared dump decoding and judging helpers."""
from pathlib import Path

_source = Path(__file__).resolve().parents[1] / "common" / "score_two_legs.py"
exec(compile(_source.read_bytes(), str(_source), "exec"), globals())
