"""Black-box tests for ``htrbench metrics --level`` and the paragraph rule (#17).

The CLI is exercised as a subprocess (``python -m htrbench metrics``), the same
harness as ``tests/test_metrics.py``, against small synthetic CSVs built in
``tmp_path``. ``--level paragraphs`` must score with the BRESSAY paragraph
dehyphenation (``score(..., paragraph=True)``) in the main metrics and in the
paired ``--compare`` path; words/lines and the default keep today's behavior.

Acceptance criteria mapped:

- ``run_metrics(..., level="paragraphs")`` dehyphenates and can turn a
  hyphen-break prediction into an exact match; words/lines do not;
- the CLI accepts ``--level`` and the manifest records it; ``--compare`` also
  uses the paragraph rule.
"""

from pathlib import Path

import pytest
from test_cli import run_module
from test_metrics import read_manifest, write_predictions

HEADER = ["sample_id", "page", "reference", "prediction"]


def metrics_cli(
    predictions: Path,
    output: Path,
    *,
    level: str | None = None,
    compare: Path | None = None,
):
    args = ["metrics", "--predictions", str(predictions), "--output", str(output)]
    if level is not None:
        args += ["--level", level]
    if compare is not None:
        args += ["--compare", str(compare)]
    args += ["--resamples", "50", "--seed", "42"]
    return run_module(*args)


class TestMetricsLevelParagraph:
    @pytest.mark.parametrize("level", ("words", "lines", "paragraphs"))
    def test_level_selects_the_paragraph_dehyphenation_rule(self, tmp_path: Path, level) -> None:
        predictions = write_predictions(
            tmp_path / "predictions.csv",
            HEADER,
            [["s1", "p1", "am-\nplamente importante", "amplamente importante"]],
        )
        output = tmp_path / f"out-{level}"

        result = metrics_cli(predictions, output, level=level)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["level"] == level
        expected_em = 1.0 if level == "paragraphs" else 0.0
        assert manifest["metrics"]["em"]["estimate"] == pytest.approx(expected_em), (
            "only the paragraph rule turns the hyphen-break prediction into an exact match"
        )

    def test_compare_uses_the_paragraph_rule_too(self, tmp_path: Path) -> None:
        primary = write_predictions(
            tmp_path / "primary.csv",
            HEADER,
            [["s1", "p1", "am-\nplamente", "amplamente"]],
        )
        compare = write_predictions(
            tmp_path / "compare.csv",
            HEADER,
            [["s1", "p1", "am-\nplamente", "am- plamente"]],
        )
        output = tmp_path / "out"

        result = metrics_cli(primary, output, level="paragraphs", compare=compare)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["level"] == "paragraphs"
        # Under the paragraph rule: primary EM 1, compare EM 0 -> estimate -1.
        # A compare path that ignores --level would flip the sign to +1.
        assert manifest["paired"]["estimate"] == pytest.approx(-1.0)
