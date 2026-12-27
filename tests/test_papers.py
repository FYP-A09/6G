"""The submission version of the paper stays in step with the full one, and no reference in either is broken."""
import importlib.util
import re
from pathlib import Path

PAPERS = Path(__file__).resolve().parents[1] / "papers"


def test_submission_supplement_is_up_to_date():
    spec = importlib.util.spec_from_file_location("assemble", PAPERS / "tnsm" / "assemble.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.text == (PAPERS / "tnsm" / "supplement.tex").read_text(encoding="utf-8"), "run python papers/tnsm/assemble.py"


def test_references_and_macros_are_defined():
    macros = set(re.findall(r"\\newcommand{\\(\w+)}", (PAPERS / "technical" / "generated" / "numbers.tex").read_text(encoding="utf-8")))
    prefixes = ("or", "rm", "rb", "rc", "on", "sc", "sm", "ca", "ck", "ce", "pk", "pc", "au", "cb", "cw", "wi", "fv", "gc", "sd", "mx")
    for folder in ("technical", "tnsm"):
        text = "\n".join((PAPERS / folder / f).read_text(encoding="utf-8") for f in ("main.tex", "supplement.tex"))
        labels = re.findall(r"\\label{(.*?)}", text)
        assert len(labels) == len(set(labels)), f"{folder}: a label is defined twice"
        assert not set(re.findall(r"\\(?:eq)?ref{(.*?)}", text)) - set(labels), folder
        used = {m for m in re.findall(r"\\([a-z]{2}[A-Z]\w*)", text) if m.startswith(prefixes)}
        assert not used - macros, f"{folder}: {sorted(used - macros)[:5]}"
