"""Tests for phase3_extract_sequences skip behaviour.

Verifies that blocks raising UnexpectedRefError or AmbiguousDeletionError
are skipped with a warning instead of crashing the pipeline.
"""

import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from panthera.core.pipelines.survey import phase3_extract_sequences
from panthera.utils.exceptions import AmbiguousDeletionError, UnexpectedRefError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_block(name: str, chrom: str = "chr1", pos: int = 100) -> MagicMock:
    """Return a minimal mock HaplotypeBlock."""
    block = MagicMock()
    block.name = name
    block.chrom = chrom
    block.vdf = pd.DataFrame({"pos": [pos]})
    block.gene_obj = MagicMock()
    block.gene_obj.strand = "+"
    return block


def _make_ssp_manager() -> MagicMock:
    """Return a mock SSPManager that passes sequences through unchanged."""
    mgr = MagicMock()
    mgr.remove_indel_markers.side_effect = lambda seqs: seqs
    mgr.reverse_complement.side_effect = lambda seqs: seqs
    return mgr


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FAKE_CHROM_SEQ = "A" * 10_000


@pytest.fixture(autouse=True)
def patch_genome_parser():
    """Patch GenomeParser so no real FASTA file is needed."""
    with patch(
        "panthera.core.pipelines.survey.GenomeParser"
    ) as MockParser:
        instance = MockParser.return_value
        instance.parse_genome.return_value = {"chr1": FAKE_CHROM_SEQ}
        yield instance


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPhase3SkipOnError:
    def test_unexpected_ref_error_skips_block(self, patch_genome_parser):
        """A block whose extract_seqs raises UnexpectedRefError is skipped."""
        bad_block = _make_block("bad_block")
        good_block = _make_block("good_block")

        bad_block.extract_seqs.side_effect = UnexpectedRefError(
            "Expected A at pos 6631, found T"
        )
        good_block.extract_seqs.return_value = ("AAAA", "AAAT")

        result = phase3_extract_sequences(
            all_blocks=[bad_block, good_block],
            ssp_manager=_make_ssp_manager(),
            genome_path="fake.fasta",
            context_dist=100,
        )

        # Only the good block should appear in the output
        assert len(result) == 1
        assert result[0].block.name == "good_block"

    def test_unexpected_ref_error_logs_warning(self, patch_genome_parser, caplog):
        """A skipped block due to UnexpectedRefError emits a WARNING."""
        import logging

        bad_block = _make_block("warn_block")
        bad_block.extract_seqs.side_effect = UnexpectedRefError(
            "Expected A at pos 6631, found T"
        )

        with caplog.at_level(logging.WARNING, logger="panthera.core.pipelines.survey"):
            phase3_extract_sequences(
                all_blocks=[bad_block],
                ssp_manager=_make_ssp_manager(),
                genome_path="fake.fasta",
                context_dist=100,
            )

        assert any("warn_block" in r.message for r in caplog.records)
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_ambiguous_deletion_skips_block(self, patch_genome_parser):
        """A block whose extract_seqs raises AmbiguousDeletionError is skipped."""
        bad_block = _make_block("ambiguous_block")
        good_block = _make_block("clean_block")

        bad_block.extract_seqs.side_effect = AmbiguousDeletionError("ambiguous")
        good_block.extract_seqs.return_value = ("AAAA", "AAAT")

        result = phase3_extract_sequences(
            all_blocks=[bad_block, good_block],
            ssp_manager=_make_ssp_manager(),
            genome_path="fake.fasta",
            context_dist=100,
        )

        assert len(result) == 1
        assert result[0].block.name == "clean_block"

    def test_all_blocks_skipped_returns_empty_list(self, patch_genome_parser):
        """When every block raises UnexpectedRefError the result is an empty list."""
        blocks = [_make_block(f"block_{i}") for i in range(3)]
        for b in blocks:
            b.extract_seqs.side_effect = UnexpectedRefError("mismatch")

        result = phase3_extract_sequences(
            all_blocks=blocks,
            ssp_manager=_make_ssp_manager(),
            genome_path="fake.fasta",
            context_dist=100,
        )

        assert result == []

    def test_no_errors_returns_all_blocks(self, patch_genome_parser):
        """When no errors occur all blocks are present in the output."""
        blocks = [_make_block(f"block_{i}") for i in range(3)]
        for b in blocks:
            b.extract_seqs.return_value = ("AAAA", "AAAT")

        result = phase3_extract_sequences(
            all_blocks=blocks,
            ssp_manager=_make_ssp_manager(),
            genome_path="fake.fasta",
            context_dist=100,
        )

        assert len(result) == 3
