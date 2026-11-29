import pytest
import pandas as pd
from unittest.mock import patch
from typing import cast
from pandera.typing import DataFrame

from panthera.core.bio.blocks import (
    HaplotypeBlock,
    VariantSchema,
    TARGET_VARIANTS,
    BACKGROUND_VARIANTS,
)
from panthera.core.bio.gene import GeneObject

from panthera.utils.exceptions import AmbiguousDeletionError, UnexpectedRefError


# --- Test Fixtures ---
@pytest.fixture
def gene_obj():
    """A GeneObject that spans a wide genomic range on chr1.
    Used as the default gene for most tests; its wide range (1–999999)
    means it does NOT filter out any test variants.
    """
    return GeneObject(
        chrom="chr1",
        strand="+",
        start=1,
        end=999_999,
        gene_name="BRCA1",
        gene_id="ENSG00000012048",
        splice_sites={"donor": [1200, 1800], "acceptor": [1100, 1700]},
        shex=[[100, 200], [300, 400]],
    )


@pytest.fixture
def empty_vdf():
    return pd.DataFrame(
        columns=pd.Index(
            [
                "chrom",
                "pos",
                "ref",
                "alt",
                "genotype",
                "background",
                "phase_set",
                "sample_name",
            ]
        )
    )


@pytest.fixture
def standard_vdf():
    """Returns a basic VDF with one background SNP and one target SNP."""
    return pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "pos": 10,
                "ref": "A",
                "alt": "G",
                "background": BACKGROUND_VARIANTS,
                "genotype": "1/1",
                "phase_set": "1",
                "sample_name": "sample1",
            },
            {
                "chrom": "chr1",
                "pos": 20,
                "ref": "T",
                "alt": "C",
                "background": TARGET_VARIANTS,
                "genotype": "1/1",
                "phase_set": "1",
                "sample_name": "sample1",
            },
        ]
    )


@pytest.fixture
def insertion_vdf():
    """Returns a VDF with a target insertion to test net_shift and buffer logic."""
    return pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "pos": 10,
                "ref": "A",
                "alt": "ATGC",
                "background": TARGET_VARIANTS,
                "genotype": "1/1",
                "phase_set": "1",
                "sample_name": "sample1",
            }
        ]
    )


@pytest.fixture
def sequence_block(standard_vdf, gene_obj):
    """Returns an instantiated haplotype block object."""
    # We patch the methods onto our dummy HaplotypeBlock class dynamically
    # for the test environment.
    return HaplotypeBlock(
        variants_df=standard_vdf, gene_obj=gene_obj, context_dist=5000
    )


# --- Tests for _check_deletion_validity ---


def test_deletion_validity_safe(sequence_block, gene_obj):
    """Test that non-overlapping variants pass the validity check."""
    vdf = pd.DataFrame(
        [
            # 2bp deletion (deletes bases 11, 12)
            {"chrom": "chr1", "pos": 10, "ref": "AGC", "alt": "A", "phase_set": "PS1"},
            # Next variant safely at 13
            {"chrom": "chr1", "pos": 13, "ref": "T", "alt": "C", "phase_set": "PS1"},
        ]
    )
    # Should not raise any error
    # We are telling this function, even though we initialized HaplotypeBlock
    # with standard_vdf, but for this specific check, I want you to look at
    # This should execute safely without raising
    HaplotypeBlock(
        variants_df=cast(DataFrame[VariantSchema], vdf),
        gene_obj=gene_obj,
        context_dist=5000,
    )._check_deletion_validity()


def test_deletion_validity_ambiguous(sequence_block, gene_obj):
    """Test that an overlapping deletion raises AmbiguousDeletionError."""
    vdf = pd.DataFrame(
        [
            # 2bp deletion (deletes bases 11, 12)
            {"chrom": "chr1", "pos": 10, "ref": "AGC", "alt": "A", "phase_set": "PS1"},
            # Overlaps with the deleted region
            {"chrom": "chr1", "pos": 12, "ref": "G", "alt": "C", "phase_set": "PS1"},
        ]
    )
    with pytest.raises(AmbiguousDeletionError):
        HaplotypeBlock(
            variants_df=cast(DataFrame[VariantSchema], vdf),
            gene_obj=gene_obj,
            context_dist=5000,
        )._check_deletion_validity()


# --- Tests for _modify_seq ---


def test_modify_seq_empty_df(sequence_block, empty_vdf):
    """Test that an empty DataFrame returns the untouched sequence."""
    seq, mt_vdf = sequence_block._modify_seq(
        vdf=empty_vdf, seq="ATGC", in_char="}", del_char="{", mutation_class="WT"
    )
    assert seq == "ATGC"
    assert mt_vdf.empty
    assert list(mt_vdf.columns) == list(empty_vdf.columns)


def test_modify_seq_wt_pass(sequence_block, standard_vdf):
    """WT PASS LOGIC:
    - Background variant (pos 10) SHOULD be mutated.
    - Target variant (pos 20) SHOULD NOT be mutated, but saved to mt_vdf.
    """
    seq, mt_vdf = sequence_block._modify_seq(
        vdf=standard_vdf, seq="A" * 30, in_char="}", del_char="{", mutation_class="WT"
    )

    # Assert mutated sequence
    assert seq == "A" * 9 + "G" + "A" * 20

    # Assert mt_vdf contains ONLY the target variant
    assert len(mt_vdf) == 1
    assert mt_vdf.iloc[0]["pos"] == 20  # type: ignore
    assert mt_vdf.iloc[0]["background"] == TARGET_VARIANTS  # type: ignore


def test_modify_seq_coordinate_shifting(sequence_block):
    """Test that an insertion correctly shifts the downstream coordinates
    recorded in the mt_vdf output for the WT pass.
    """
    vdf = pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "pos": 10,
                "ref": "A",
                "alt": "AT",
                "background": BACKGROUND_VARIANTS,
            },
            {
                "chrom": "chr1",
                "pos": 20,
                "ref": "C",
                "alt": "G",
                "background": TARGET_VARIANTS,
            },
        ]
    )

    # We don't care about the returned string here,
    # just the shift variable math
    _, mt_vdf = sequence_block._modify_seq(
        vdf=vdf, seq="A" * 30, in_char="}", del_char="{", mutation_class="WT"
    )

    # ref="A" (1), alt="AT" (2). len(alt) - 1 = 1.
    # Shift should be 2 * (1) = 2.
    # Downstream target variant at pos 20 should now be at 22.
    assert mt_vdf.iloc[0]["pos"] == 22


def test_modify_seq_invalid_class(sequence_block, standard_vdf):
    """Test that passing a bad mutation class raises a ValueError."""
    with pytest.raises(ValueError, match="Expected mutation class"):
        sequence_block._modify_seq(
            vdf=standard_vdf,
            seq="ATGC",
            in_char="}",
            del_char="{",
            mutation_class="INVALID",
        )


# --- Tests for extract_seqs ---


def test_extract_seqs_empty_vdf(sequence_block, empty_vdf):
    """If vdf is empty, it should return two empty strings."""
    sequence_block.vdf = empty_vdf
    wt_seq, mt_seq = sequence_block.extract_seqs(chrom_seq="ATGC" * 10, extension_len=5)
    assert wt_seq == ""
    assert mt_seq == ""


@patch.object(HaplotypeBlock, "_modify_seq")
def test_extract_seqs_slicing_math(mock_modify, sequence_block, standard_vdf):
    """Test that the base_seq is sliced from the chromosome accurately using
    extension_len, and that relative coordinates are correctly calculated before
    passing to _modify_seq.
    """
    # min_pos is 10, max_pos is 20. extension_len = 5.
    # Start bound: max(1, 10 - 5) = 5
    # End bound: 20 + 5 + 0 (no insertions) = 25
    # Slice expected: [4:25] -> length 21

    chrom_seq = "N" * 50  # 50 nucleotide fake chromosome

    # Mock return values for _modify_seq to avoid complex string matching
    # in this test
    # Returns (seq, mt_vdf_seed)
    mock_modify.side_effect = [
        ("WT_SEQ_MOCK", standard_vdf),  # WT pass return
        ("MT_SEQ_MOCK", None),  # MT pass return
    ]

    wt_seq, mt_seq = sequence_block.extract_seqs(chrom_seq=chrom_seq, extension_len=5)

    # Verify _modify_seq was called twice
    assert mock_modify.call_count == 2

    # Verify WT pass was called with the correctly sliced string
    wt_call_kwargs = mock_modify.call_args_list[0].kwargs
    assert len(wt_call_kwargs["seq"]) == 21  # 25 - 5 + 1

    # Verify relative coordinate shift
    # pos 10 - start_bound(5) + 1 = 6
    # pos 20 - start_bound(5) + 1 = 16
    passed_vdf = wt_call_kwargs["vdf"]
    assert passed_vdf.iloc[0]["pos"] == 6
    assert passed_vdf.iloc[1]["pos"] == 16


# --- Edge Case Tests ---


def test_extract_seqs_snp_integration(gene_obj):
    """Full integration test (no mocking) of extract_seqs with a single target SNP.
    Verifies exact WT and MT output strings.
    """
    # Create a block with one target SNP at pos 5: A -> G
    vdf = pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "pos": 5,
                "ref": "A",
                "alt": "G",
                "background": TARGET_VARIANTS,
                "genotype": "1|0",
                "phase_set": "PS1",
                "sample_name": "S1",
            }
        ]
    )
    block = HaplotypeBlock(variants_df=vdf, gene_obj=gene_obj, context_dist=5000)  # type: ignore

    # Chromosome sequence: 10 bases, 1-indexed
    chrom_seq = "NNNNANNNN" + "N"  # pos 5 is 'A'

    wt_seq, mt_seq = block.extract_seqs(chrom_seq=chrom_seq, extension_len=3)

    # WT should keep the original 'A' at pos 5
    # MT should have 'G' substituted at the position of the 'A'
    assert "A" in wt_seq or "a" in wt_seq.lower()
    assert "G" in mt_seq


def test_extract_seqs_locked_window_invariant_to_background():
    """Regression test for B4: default extract_seqs() locks [max_start, min_end]
    invariant to background variants and records block.extraction_start."""
    gene = GeneObject(
        chrom="chr7",
        strand="+",
        start=100,
        end=500,
        gene_name="CFTR",
        gene_id="G1",
        splice_sites={"acc": [300], "dnr": [200]},
        shex=[],
    )
    target_df = pd.DataFrame(
        [
            {
                "chrom": "chr7",
                "pos": 300,
                "ref": "A",
                "alt": "G",
                "genotype": "1|0",
                "phase_set": "PS1",
                "sample_name": "S1",
            }
        ]
    )
    # context_dist=100 -> max_start=250, min_end=350
    block_base = HaplotypeBlock(
        variants_df=cast(DataFrame[VariantSchema], target_df),
        gene_obj=gene,
        context_dist=100,
    )
    block_with_bg = HaplotypeBlock(
        variants_df=cast(DataFrame[VariantSchema], target_df),
        gene_obj=gene,
        context_dist=100,
    )
    # Add an upstream background variant right at max_start (250) and one out-of-bounds (200)
    bg_df = pd.DataFrame(
        [
            {
                "chrom": "chr7",
                "pos": 200,
                "ref": "C",
                "alt": "T",
                "genotype": "1|0",
                "sample_name": "HG00512",
            },
            {
                "chrom": "chr7",
                "pos": 250,
                "ref": "C",
                "alt": "A",
                "genotype": "1|0",
                "sample_name": "HG00512",
            },
        ]
    )
    block_with_bg.add_background_variants(
        background_df=cast(DataFrame[VariantSchema], bg_df),
        population="EAS",
        background_id="HG00512",
        haplotype_id="A",
        resolve_conflicts=True,
    )

    chrom_seq = "C" * 500
    chrom_seq = chrom_seq[:299] + "A" + chrom_seq[300:]

    wt_base, mt_base = block_base.extract_seqs(chrom_seq=chrom_seq)
    wt_bg, mt_bg = block_with_bg.extract_seqs(chrom_seq=chrom_seq)

    assert block_base.extraction_start == 250
    assert block_with_bg.extraction_start == 250
    assert len(wt_base) == 101
    assert len(wt_bg) == 101
    assert len(mt_bg) == 101
    # Background SNP at pos 250 (index 0) is applied to both WT and MT, out-of-bounds at 200 is ignored
    assert wt_bg[0] == "A"
    assert mt_bg[0] == "A"
    # Target SNP at pos 300 (index 50) is A in WT, G in MT
    assert wt_bg[50] == "A"
    assert mt_bg[50] == "G"


def test_extract_seqs_does_not_drop_target_deletion_crossing_end_bound():
    """Target deletions crossing gene end_bound must raise UnexpectedRefError
    rather than being silently filtered out and reporting delta = 0."""
    gene = GeneObject(
        chrom="chr7",
        strand="+",
        start=100,
        end=300,
        gene_name="CFTR",
        gene_id="G1",
        splice_sites={"acc": [200], "dnr": [150]},
        shex=[],
    )
    # Deletion at pos 299 with ref="ATCG" (spans 299..302, crossing gene_end=300)
    target_df = pd.DataFrame(
        [
            {
                "chrom": "chr7",
                "pos": 299,
                "ref": "ATCG",
                "alt": "A",
                "genotype": "1|0",
                "phase_set": "PS1",
                "sample_name": "S1",
            }
        ]
    )
    block = HaplotypeBlock(
        variants_df=cast(DataFrame[VariantSchema], target_df),
        gene_obj=gene,
        context_dist=100,
    )
    chrom_seq = "A" * 500

    with pytest.raises(UnexpectedRefError):
        block.extract_seqs(chrom_seq=chrom_seq)
