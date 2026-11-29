"""Tests for phase3_extract_sequences skip behaviour.

Verifies that blocks raising UnexpectedRefError or AmbiguousDeletionError
are skipped with a warning instead of crashing the pipeline.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from panthera.core.bio.blocks import HaplotypeBlock, VariantSchema
from panthera.core.bio.gene import GeneObject
from panthera.core.pipelines.survey import (
    _BlockPredictions,
    _compute_delta_scores,
    phase3_extract_sequences,
    phase4_batch_predict,
)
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
    block.extraction_start = pos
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
    with patch("panthera.core.pipelines.survey.GenomeParser") as MockParser:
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


class TestPhase4AndDeltaRegression:
    def test_phase3_and_phase4_use_locked_extraction_start(self, patch_genome_parser):
        """Regression test for B4: phase3 locks extraction_start and phase4 passes it as chrom_start."""
        from typing import cast
        from pandera.typing import DataFrame

        gene = GeneObject(
            chrom="chr1",
            strand="+",
            start=1,
            end=5000,
            gene_name="CFTR",
            gene_id="G1",
            splice_sites={"acc": [1050], "dnr": [1000]},
            shex=[],
        )
        target_df = pd.DataFrame(
            [
                {
                    "chrom": "chr1",
                    "pos": 1020,
                    "ref": "A",
                    "alt": "G",
                    "genotype": "1|0",
                    "phase_set": "PS1",
                    "sample_name": "S1",
                }
            ]
        )
        # context_dist=100 -> max_start=970, min_end=1070
        block = HaplotypeBlock(
            variants_df=cast(DataFrame[VariantSchema], target_df),
            gene_obj=gene,
            context_dist=100,
        )
        bg_df = pd.DataFrame(
            [
                {
                    "chrom": "chr1",
                    "pos": 970,
                    "ref": "A",
                    "alt": "T",
                    "genotype": "1|0",
                    "sample_name": "HG00512",
                }
            ]
        )
        block.add_background_variants(
            background_df=cast(DataFrame[VariantSchema], bg_df),
            population="EAS",
            background_id="HG00512",
            haplotype_id="A",
            resolve_conflicts=True,
        )

        ssp_mgr = _make_ssp_manager()
        ssp_mgr.predict_ssp.side_effect = lambda seqs, reverse_output: (
            [np.zeros(len(s), dtype=np.float32) for s in seqs],
            [np.zeros(len(s), dtype=np.float32) for s in seqs],
        )

        block_seqs = phase3_extract_sequences(
            all_blocks=[block],
            ssp_manager=ssp_mgr,
            genome_path="fake.fasta",
            context_dist=100,
        )
        assert len(block_seqs) == 1
        assert block_seqs[0].extraction_start == 970
        assert len(block_seqs[0].wt_seq_clean) == 101

        preds = phase4_batch_predict(
            block_seqs=block_seqs,
            ssp_manager=ssp_mgr,
            gpu_batch_size=4,
        )
        assert len(preds) == 1
        assert preds[0].chrom_start == 970
        assert preds[0].extraction_start == 970

    def test_compute_delta_scores_finds_positions_before_rounding(self):
        """Regression test for B5: raw_delta_pos and masked_delta_pos must not be blank
        when float32 deltas have non-zero 4th/5th decimal places."""
        seq_len = 5
        wt_acc = np.zeros(seq_len, dtype=np.float32)
        wt_dnr = np.zeros(seq_len, dtype=np.float32)
        mt_acc = np.zeros(seq_len, dtype=np.float32)
        mt_dnr = np.zeros(seq_len, dtype=np.float32)

        # Known acceptor at 1002 loses probability (0.15234 -> 0.0 -> delta=0.15234)
        # Rounds to 0.152, which previously failed np.isclose(..., atol=1e-6)
        wt_acc[2] = np.float32(0.15234)
        mt_acc[2] = np.float32(0.0)
        # Unknown site at 1004 gains raw probability (0.0 -> 0.20489 -> raw_delta=0.20489)
        wt_dnr[4] = np.float32(0.0)
        mt_dnr[4] = np.float32(0.20489)

        pred = _BlockPredictions(
            chrom_start=1000,
            splice_sites={"acc": [1002], "dnr": []},
            wt_seq="AAAAA",
            mt_seq="AAAAA",
            wt_acc=wt_acc,
            wt_dnr=wt_dnr,
            mt_acc=mt_acc,
            mt_dnr=mt_dnr,
            extraction_start=1000,
            block_type="HAPLOTYPE",
            chrom="chr7",
            end=1004,
            strand="+",
            gene_name="CFTR",
            gene_id="G1",
            population="BASE",
            background_id="BASE",
            haplotype_id="NA",
            block_id="H0",
            block_name="chr7-1002-A-G",
        )

        row = _compute_delta_scores(pred)

        assert row["raw_delta"] == 0.205
        assert row["raw_delta_pos"] == "1004"
        assert row["masked_delta"] == 0.205
        assert row["masked_delta_pos"] == "1004"

        # Now test when masked max differs from raw max (loss at known site 1002 only)
        mt_dnr[4] = np.float32(0.0)
        row_loss = _compute_delta_scores(pred)
        assert row_loss["raw_delta"] == 0.152
        assert row_loss["raw_delta_pos"] == "1002"
        assert row_loss["masked_delta"] == 0.152
        assert row_loss["masked_delta_pos"] == "1002"
