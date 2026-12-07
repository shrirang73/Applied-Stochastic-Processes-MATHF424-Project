"""The study guide generator must keep working on the committed results.

scripts/build_guide.py turns reports/results.json into LaTeX macros and tables. If run_all.py
renames or drops a result the guide relies on, this test fails in CI, without needing LaTeX.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results.json"
GUIDE_TEX = ROOT / "docs" / "guide" / "guide.tex"


def _load_build_guide():
    spec = importlib.util.spec_from_file_location("build_guide", ROOT / "scripts" / "build_guide.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not RESULTS.exists(), reason="run scripts/run_all.py first")
def test_guide_numbers_and_tables_build_from_results():
    bg = _load_build_guide()
    results = json.loads(RESULTS.read_text())
    macros = set(re.findall(r"\\newcommand\{\\(\w+)\}", bg.build_macros(results)))
    tables = bg.build_tables(results)

    tex = GUIDE_TEX.read_text(encoding="utf-8")
    used_tables = set(re.findall(r"\\input\{generated/(tab_\w+)\.tex\}", tex))
    used_tables |= set(re.findall(r"\\gentable\{[^\n]*?\}\{(tab_\w+)\}", tex))
    assert used_tables, "no generated tables found in guide.tex"
    assert used_tables <= set(tables), f"guide.tex uses tables the generator does not make: {used_tables - set(tables)}"
    for name, body in tables.items():
        assert body.count(r"\begin{tabular}") >= 1 and r"\bottomrule" in body, name

    # every macro the generator defines must have a value, and the core ones must exist
    assert {"NfMu", "HitN", "LLEntry", "PreOptSharpe", "StabShift"} <= macros
    assert not re.search(r"\\newcommand\{\\\w+\}\{\}", bg.build_macros(results)), "a generated macro is empty"
