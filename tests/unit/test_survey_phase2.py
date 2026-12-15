"""Tests for survey Phase 2 (genetic background incorporation).

Focus: a wholesale failure to read the background VCFs must raise instead of
silently producing a survey with no genetic background. The reference
haplotype VCFs are a separate download, so an unconfigured
--genetic_background_dir is an easy mistake to make.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import pytest

from panthera.core.pipelines.survey import phase2_add_background
from panthera.utils.exceptions import DataResolutionError

SAMPLES: Tuple[str, ...] = ("HG00096", "HG00171", "HG00512")


class _StubBlock:
    """Minimal stand-in for HaplotypeBlock (deepcopy-able, no pandera)."""

    def __init__(self) -> None:
        self.chrom = "chr3"
        self.max_start = 136281815
        self.min_end = 136286909
        self.block_id = "H0"
        self.background: List[Tuple[str, str, str]] = []

    def add_background_variants(
        self,
        background_df: Any,
        population: str,
        background_id: str,
        haplotype_id: str,
        resolve_conflicts: bool,
    ) -> None:
        self.background.append((population, background_id, haplotype_id))


class _StubManager:
    """Background VCF manager whose reads fail for the named samples."""

    def __init__(self, failing: Tuple[str, ...]) -> None:
        self.failing = failing

    def fetch_region(self, sample_id: str, coords: Any):
        if sample_id in self.failing:
            raise DataResolutionError(
                f"VCF index missing at /data/{sample_id}.vcf.gz.tbi. "
                "Tabix lookup will fail."
            )
        import pandas as pd

        return pd.DataFrame(
            {
                "chrom": ["chr3"],
                "pos": [136283967],
                "ref": ["T"],
                "alt": ["C"],
                "genotype": ["1|0"],
            }
        )


def _run(failing: Tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> list:
    # Bypass pandera-typed haplotype splitting; Phase 2 only forwards the frames.
    monkeypatch.setattr(
        "panthera.core.pipelines.survey.split_by_haplotype",
        lambda df: (df, df),
    )
    return phase2_add_background(
        haplotype_blocks=[_StubBlock()],
        gb_samples=SAMPLES,
        gb_group_name="NRG",
        bg_vcf_manager=_StubManager(failing),
        resolve_conflicts=False,
        n_threads=2,
    )


def test_raises_when_every_background_vcf_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All reads failing must raise, not return an empty background list."""
    with pytest.raises(DataResolutionError) as exc_info:
        _run(SAMPLES, monkeypatch)

    message = str(exc_info.value)
    assert "None of the 3 genetic background VCF(s)" in message
    assert "NRG" in message
    assert "--genetic_background_dir" in message
    assert ".tbi" in message  # surfaces the underlying cause


def test_partial_failure_still_returns_readable_backgrounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subset failing is tolerated: the readable samples are still used."""
    blocks = _run(SAMPLES[:1], monkeypatch)

    # 2 readable samples x 2 haplotypes
    assert len(blocks) == 4
    used = {b.background[0][1] for b in blocks}
    assert used == {"HG00171", "HG00512"}


def test_all_readable_backgrounds_are_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks = _run((), monkeypatch)

    assert len(blocks) == len(SAMPLES) * 2
    assert {b.background[0][0] for b in blocks} == {"NRG"}


def test_no_samples_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty sample list is not a failure to read anything."""
    monkeypatch.setattr(
        "panthera.core.pipelines.survey.split_by_haplotype",
        lambda df: (df, df),
    )
    assert (
        phase2_add_background(
            haplotype_blocks=[_StubBlock()],
            gb_samples=(),
            gb_group_name="NRG",
            bg_vcf_manager=_StubManager(()),
            resolve_conflicts=False,
            n_threads=2,
        )
        == []
    )
