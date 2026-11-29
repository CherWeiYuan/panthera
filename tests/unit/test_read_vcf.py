import pytest
import pandas as pd
from pathlib import Path
import textwrap

# Import your classes and exceptions
from panthera.core.bio.io import VcfVariantReader
from panthera.utils.exceptions import (
    MultipleVcfSampleError,
    NoVariantsError,
)


# ---------------------------------------------------------
# Pure Python Fakes
# ---------------------------------------------------------
class FakeVariant:
    """A lightweight stub to mimic a cyvcf2 Variant object."""

    def __init__(
        self, chrom="chr1", pos=1, ref="A", alt=["T"], formats=None, genotypes=None
    ):
        self.CHROM = chrom
        self.POS = pos
        self.REF = ref
        self.ALT = alt
        self._formats = formats or {}
        self.genotypes = genotypes or [[]]

    def format(self, tag: str):
        # cyvcf2 returns numpy arrays for formats, so we wrap the value in a nested list
        val = self._formats.get(tag)
        return [[val]] if val is not None else None


class FakeGenerator:
    """A lightweight stub to mimic the cyvcf2 VCF reader."""

    def __init__(self, formats=None, samples=None, variants=None):
        # Store 'formats' as a list of strings mimicking the ID in the header
        self._format_ids = formats or []
        self.samples = samples or ["SAMPLE_01"]
        self.variants = variants or []

    def get_header_type(self, tag: str):
        """Mimics cyvcf2's header lookup."""
        if tag in self._format_ids:
            return {"ID": tag, "Type": "Integer"}  # Mimic a valid header dict
        return None

    def __iter__(self):
        return iter(self.variants)


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------
@pytest.fixture
def reader():
    return VcfVariantReader()


@pytest.fixture
def simple_vcf_content():
    """Provides a minimal, valid VCF v4.2 string with WhatsHap phasing."""
    return (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase Set">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE_01\n"
        "chr1\t1000\t.\tA\tT\t.\tPASS\t.\tGT:PS\t0/0:1000\n"
        "chr1\t2000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t0/1:1000\n"
        "chr1\t3000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1/0:1000\n"
        "chr1\t4000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1/1:1000\n"
        "chr1\t5000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t0|0:1000\n"
        "chr1\t6000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t0|1:1000\n"
        "chr1\t7000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1|0:1000\n"
        "chr1\t8000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1|1:1000\n"
        "chr1\t9000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t0/.:1000\n"
        "chr1\t10000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t./0:1000\n"
        "chr1\t11000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1/.:1000\n"
        "chr1\t12000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t./1:1000\n"
        "chr1\t13000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t./.:1000\n"
        "chr1\t14000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t0|.:1000\n"
        "chr1\t15000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t.|0:1000\n"
        "chr1\t16000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t1|.:1000\n"
        "chr1\t17000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t.|1:1000\n"
        "chr1\t18000\t.\tG\tC\t.\tPASS\t.\tGT:PS\t.|.:1000\n"
    )


# ---------------------------------------------------------
# 1. Integration Test (Real File I/O)
# ---------------------------------------------------------
def test_read_valid_vcf_integration(
    tmp_path: Path, reader: VcfVariantReader, simple_vcf_content: str
):
    """E2E test: Writes a real VCF to disk, parses it, and validates the DataFrame."""
    vcf_file = tmp_path / "test_phased.vcf"
    vcf_file.write_text(simple_vcf_content)

    df = reader.read(vcf_file)

    assert len(df) == 18
    assert list(df.columns) == [
        "chrom",
        "pos",
        "ref",
        "alt",
        "genotype",
        "phase_set",
        "sample_name",
    ]
    assert df.loc[0, "phase_set"] == "SAMPLE_01_chr1_PS1000"
    assert df.loc[0, "genotype"] == "0/0"
    assert df.loc[1, "genotype"] == "0/1"
    assert df.loc[2, "genotype"] == "1/0"
    assert df.loc[3, "genotype"] == "1/1"
    assert df.loc[4, "genotype"] == "0|0"
    assert df.loc[5, "genotype"] == "0|1"
    assert df.loc[6, "genotype"] == "1|0"
    assert df.loc[7, "genotype"] == "1|1"
    assert df.loc[8, "genotype"] == "0/."
    assert df.loc[9, "genotype"] == "./0"
    assert df.loc[10, "genotype"] == "1/."
    assert df.loc[11, "genotype"] == "./1"
    assert df.loc[12, "genotype"] == "./."
    assert df.loc[13, "genotype"] == "0|."
    assert df.loc[14, "genotype"] == ".|0"
    assert df.loc[15, "genotype"] == "1|."
    assert df.loc[16, "genotype"] == ".|1"
    assert df.loc[17, "genotype"] == ".|."


# ---------------------------------------------------------
# 2. Unit Tests via Native Python Fakes (No unittest)
# ---------------------------------------------------------
def test_check_phaseset_tag_warns_without_error(reader: VcfVariantReader, caplog):
    """Test that missing PS tags emit a warning without raising NoPhaseSetError."""
    import logging

    fake_generator = FakeGenerator(formats=["GT", "GQ", "DP"])

    with caplog.at_level(logging.WARNING):
        reader._check_phaseset_tag(fake_generator)

    assert "No PS tag in VCF format header" in caplog.text


def test_get_sample_name_raises_multiple_sample_error(reader: VcfVariantReader):
    """Test that multi-sample VCFs are rejected."""
    # Arrange: Pass a fake generator with two samples
    fake_generator = FakeGenerator(samples=["SAMPLE_1", "SAMPLE_2"])

    # Act & Assert
    with pytest.raises(MultipleVcfSampleError, match="Expected one sample"):
        reader._get_sample_name(fake_generator)


def test_load_data_fixes_genotype_truthiness_bug(reader: VcfVariantReader):
    """Test the critical bug fix: ensuring '0' is not converted to '.'."""
    # Arrange: Setup exact fake data to trigger the edge case
    fake_variant = FakeVariant(
        chrom="chr1",
        pos=100,
        ref="A",
        alt=["T"],
        formats={"PS": 500},
        genotypes=[[0, -1, True]],  # 0 = HOM_REF, -1 = Missing, True = Phased
    )
    fake_generator = FakeGenerator(
        formats=["PS"], samples=["MOCK_SAMPLE"], variants=[fake_variant]
    )

    # Act
    df = reader._load_data(fake_generator)

    # Assert: Should cleanly parse as 0|. (HOM_REF | MISSING)
    assert df.loc[0, "genotype"] == "0|."
    assert df.loc[0, "phase_set"] == "MOCK_SAMPLE_chr1_PS500"


def test_clean_data_removes_whitespace_and_brackets(reader: VcfVariantReader):
    """Test the Pandas dataframe cleaning logic independently."""
    # Arrange
    raw_data = pd.DataFrame(
        {
            "chrom": [" chr1 ", "chr2"],
            "pos": [10, 20],
            "ref": [" a ", "G"],
            "alt": ["['t']", "C"],
        }
    )

    # Act
    cleaned_df = reader._clean_data(raw_data)

    # Assert
    assert cleaned_df.loc[0, "chrom"] == "chr1"
    assert cleaned_df.loc[0, "ref"] == "A"
    assert cleaned_df.loc[0, "alt"] == "T"


# ---------------------------------------------------------
# 3. Edge cases
# ---------------------------------------------------------
@pytest.fixture
def empty_vcf_content():
    """Provides a valid VCF header with zero variant records."""
    # textwrap.dedent removes the leading spaces from the triple-quoted string.
    # The \ at the start prevents a leading blank line.
    return textwrap.dedent("""\
        ##fileformat=VCFv4.2
        ##FILTER=<ID=PASS,Description="All filters passed">
        ##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
        ##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set identifier">
        ##contig=<ID=chr1,length=248956422>
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE_01
        """)


def test_empty_vcf(tmp_path: Path, reader: VcfVariantReader, empty_vcf_content: str):
    """Reads empty VCF and raises NoVariantsError"""
    vcf_file = tmp_path / "test_empty.vcf"
    vcf_file.write_text(empty_vcf_content)

    with pytest.raises(NoVariantsError, match="no variants"):
        reader.read(vcf_file)


def test_vcf_preserves_full_insertion_and_mnv_alleles(
    tmp_path: Path, reader: VcfVariantReader
):
    """Regression test for B2: multi-base ALT alleles must not be truncated to alt[0]."""
    vcf_content = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr7,length=159345973>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase Set">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG002\n"
        "chr7\t117548607\t.\tT\tTGTGT\t39.5\tPASS\t.\tGT:PS\t1|0:93995982\n"
        "chr7\t117548700\t.\tC\tCTGATGT\t40.0\tPASS\t.\tGT:PS\t1|0:93995982\n"
    )
    vcf_file = tmp_path / "indels.vcf"
    vcf_file.write_text(vcf_content)

    df = reader.read(vcf_file)

    assert len(df) == 2
    assert df.loc[0, "alt"] == "TGTGT"
    assert df.loc[1, "alt"] == "CTGATGT"
    # B3: Both variants share the same (sample, chrom, PS) tag
    assert df.loc[0, "phase_set"] == "HG002_chr7_PS93995982"
    assert df.loc[1, "phase_set"] == "HG002_chr7_PS93995982"


def test_vcf_decomposes_multiallelic_records(tmp_path: Path, reader: VcfVariantReader):
    """Regression test for B2: multi-allelic VCF records decompose into biallelic rows."""
    vcf_content = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase Set">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG002\n"
        "chr1\t1000\t.\tA\tG,TT\t.\tPASS\t.\tGT:PS\t1|2:1000\n"
        "chr1\t2000\t.\tC\tA,CGT\t.\tPASS\t.\tGT:PS\t0|2:1000\n"
        "chr1\t3000\t.\tG\tA,T\t.\tPASS\t.\tGT:PS\t2|2:1000\n"
    )
    vcf_file = tmp_path / "multiallelic.vcf"
    vcf_file.write_text(vcf_content)

    df = reader.read(vcf_file)

    assert len(df) == 4
    # pos 1000: 1|2 -> G (1|0) and TT (0|1)
    assert list(df.loc[df["pos"] == 1000, "alt"]) == ["G", "TT"]
    assert list(df.loc[df["pos"] == 1000, "genotype"]) == ["1|0", "0|1"]
    # pos 2000: 0|2 -> CGT (0|1) only
    assert list(df.loc[df["pos"] == 2000, "alt"]) == ["CGT"]
    assert list(df.loc[df["pos"] == 2000, "genotype"]) == ["0|1"]
    # pos 3000: 2|2 -> T (1|1) only
    assert list(df.loc[df["pos"] == 3000, "alt"]) == ["T"]
    assert list(df.loc[df["pos"] == 3000, "genotype"]) == ["1|1"]


def test_vcf_shared_phaseset_and_unphased_and_site_only(
    tmp_path: Path, reader: VcfVariantReader
):
    """Regression test for B3: shared PS grouping, unphased VCF, and site-only VCF."""
    # 1. Mixed phased + unphased (no PS for second variant) + different PS + different chrom
    mixed_vcf = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        "##contig=<ID=chr2,length=242193529>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase Set">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:PS\t1|0:500\n"
        "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT:PS\t1|0:500\n"
        "chr1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0/1\n"
        "chr2\t100\t.\tA\tC\t.\tPASS\t.\tGT:PS\t1|0:500\n"
    )
    mixed_file = tmp_path / "mixed.vcf"
    mixed_file.write_text(mixed_vcf)
    mixed_df = reader.read(mixed_file)

    assert mixed_df.loc[0, "phase_set"] == "S1_chr1_PS500"
    assert mixed_df.loc[1, "phase_set"] == "S1_chr1_PS500"
    assert mixed_df.loc[2, "phase_set"] == "S1_chr1_UNPHASED_300"
    assert mixed_df.loc[3, "phase_set"] == "S1_chr2_PS500"

    # 2. Unphased VCF without PS header
    unphased_vcf = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "chr1\t500\t.\tA\tATG\t.\tPASS\t.\tGT\t0/1\n"
    )
    unphased_file = tmp_path / "unphased.vcf"
    unphased_file.write_text(unphased_vcf)
    unphased_df = reader.read(unphased_file)

    assert len(unphased_df) == 1
    assert unphased_df.loc[0, "alt"] == "ATG"
    assert unphased_df.loc[0, "phase_set"] == "S1_chr1_UNPHASED_500"

    # 3. Site-only VCF (0 samples)
    site_only_vcf = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr7,length=159345973>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t117548607\t.\tT\tTGTGT\t.\tPASS\t.\n"
    )
    site_only_file = tmp_path / "site_only.vcf"
    site_only_file.write_text(site_only_vcf)
    site_df = reader.read(site_only_file)

    assert len(site_df) == 1
    assert site_df.loc[0, "alt"] == "TGTGT"
    assert site_df.loc[0, "genotype"] == "1|1"
    assert site_df.loc[0, "sample_name"] == "S0"
    assert site_df.loc[0, "phase_set"] == "S0_chr7_UNPHASED_117548607"


def test_vcf_beagle_shapeit_phased_without_ps_tag(
    tmp_path: Path, reader: VcfVariantReader
):
    """Phased ('|') VCFs without PS header (e.g. Beagle/SHAPEIT) group per (sample, chrom)."""
    phased_no_ps_vcf = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        "##contig=<ID=chr2,length=242193529>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t1|0\n"
        "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|0\n"
        "chr1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0/1\n"
        "chr2\t100\t.\tA\tC\t.\tPASS\t.\tGT\t0|1\n"
    )
    vcf_file = tmp_path / "beagle.vcf"
    vcf_file.write_text(phased_no_ps_vcf)

    df = reader.read(vcf_file)

    assert df.loc[0, "phase_set"] == "S1_chr1_PS_CHROM"
    assert df.loc[1, "phase_set"] == "S1_chr1_PS_CHROM"
    assert df.loc[2, "phase_set"] == "S1_chr1_UNPHASED_300"
    assert df.loc[3, "phase_set"] == "S1_chr2_PS_CHROM"


def test_vcf_site_only_multiallelic_distinct_phase_sets(
    tmp_path: Path, reader: VcfVariantReader
):
    """Site-only VCFs with multiple ALTs at one position must get distinct singleton phase_sets."""
    site_only_multi = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=248956422>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG,T\t.\tPASS\t.\n"
    )
    vcf_file = tmp_path / "site_only_multi.vcf"
    vcf_file.write_text(site_only_multi)

    df = reader.read(vcf_file)

    assert len(df) == 2
    assert list(df["alt"]) == ["G", "T"]
    assert list(df["genotype"]) == ["1|1", "1|1"]
    assert list(df["phase_set"]) == [
        "S0_chr1_UNPHASED_100_1",
        "S0_chr1_UNPHASED_100_2",
    ]
