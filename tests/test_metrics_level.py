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

Issue #19 additions:

- ``level="pages"`` scores with the same paragraph dehyphenation rule as
  ``paragraphs`` and the manifest records ``"level": "pages"``;
- the manifest gains a ``"strata"`` block (``all`` / ``no_illegible``, ADR
  0016) for every level: fully empty references stay discarded and
  ``no_illegible`` removes rows whose raw reference carries the ``@@?@@``
  illegible marker; an empty stratum reports ``"metrics": None``.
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
    @pytest.mark.parametrize("level", ("words", "lines", "paragraphs", "pages"))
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
        expected_em = 1.0 if level in ("paragraphs", "pages") else 0.0
        assert manifest["metrics"]["em"]["estimate"] == pytest.approx(expected_em), (
            "the paragraph rule (paragraphs and pages) turns the hyphen-break "
            "prediction into an exact match"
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
        assert manifest["paired"]["estimate"] == pytest.approx(-1.0)


class TestMetricsStrataBlock:
    """The manifest ``strata`` block (ADR 0016) added for every level (#19).

    Rows: one clean sample, one illegible (``@@?@@``) sample, one fully empty
    reference (discarded before stratification) and one second clean sample,
    spread over two pages.
    """

    ROWS = [
        ["s1", "p1", "texto limpo", "texto limpo"],
        ["s2", "p1", "palavra rara @@?@@", "palavra rara"],
        ["s3", "p2", "", "algo escrito"],
        ["s4", "p2", "outro texto", "outro texto errado"],
    ]

    METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")

    @pytest.mark.parametrize("level", ("words", "paragraphs", "pages"))
    def test_manifest_gains_a_strata_block_with_all_and_no_illegible(
        self, tmp_path: Path, level: str
    ) -> None:
        predictions = write_predictions(tmp_path / "preds.csv", HEADER, self.ROWS)
        output = tmp_path / f"out-{level}"

        result = metrics_cli(predictions, output, level=level)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["level"] == level
        assert manifest["counts"]["total"] == 4
        assert manifest["counts"]["discarded_empty_reference"] == 1, (
            "the fully empty reference stays excluded and counted (ADR 0016)"
        )

        strata = manifest["strata"]
        assert set(strata) == {"all", "no_illegible"}
        assert strata["all"]["samples"] == 3, "illegible rows stay in the all stratum"
        assert strata["no_illegible"]["samples"] == 2, "no_illegible must remove the @@?@@ row"
        for name in ("all", "no_illegible"):
            entry = strata[name]
            assert isinstance(entry["samples"], int)
            assert set(entry["metrics"]) == set(self.METRIC_KEYS)
            for metric, block in entry["metrics"].items():
                assert "estimate" in block and "ci95" in block, (
                    f"strata[{name}].metrics[{metric}] needs estimate and ci95"
                )
                assert len(block["ci95"]) == 2
        for metric in self.METRIC_KEYS:
            assert strata["all"]["metrics"][metric]["estimate"] == pytest.approx(
                manifest["metrics"][metric]["estimate"]
            ), "the all stratum must match the top-level metrics"

    def test_an_empty_stratum_reports_metrics_none(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "preds.csv", HEADER, [["s1", "p1", "só @@?@@ aqui", "algo"]]
        )
        output = tmp_path / "out"

        result = metrics_cli(predictions, output, level="pages")

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        strata = manifest["strata"]
        assert strata["all"]["samples"] == 1
        assert strata["no_illegible"]["samples"] == 0
        assert strata["no_illegible"]["metrics"] is None, (
            "an empty stratum must report metrics None instead of fabricated numbers"
        )
