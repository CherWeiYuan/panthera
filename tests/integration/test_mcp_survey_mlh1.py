"""End-to-end integration test: MCP `survey` tool on MLH1.

Drives the real MCP server (schema validation -> CLI subprocess -> full
survey pipeline with the bundled ModelP model) on a known canonical donor
variant, MLH1 c.116+1G>A (chr3:36993664 G>A, GRCh38), and checks that it is
called spliceogenic at the exon 1 donor.

Requires a GRCh38 genome FASTA and a GENCODE GTF. Point to them with:

    PANTHERA_TEST_FASTA=/path/to/GRCh38.p14.genome.fasta
    PANTHERA_TEST_GTF=/path/to/gencode.v49.annotation.gtf[.gz]

otherwise the paths suggested by the MCP server instructions
(src/panthera/data/genome/...) are tried, and the test is skipped if missing.

To keep the run fast and avoid writing Panthera's caches (per-chromosome FASTA
splits, GTF JSON cache) next to the user's reference files, a chr3-only FASTA
and an MLH1-only GTF are built in a temporary directory first.

Run with:  uv run pytest -m integration tests/integration/test_mcp_survey_mlh1.py
"""

import asyncio
import gzip
import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FASTA = REPO_ROOT / "src/panthera/data/genome/GRCh38.p14.genome.fasta"
DEFAULT_GTF = REPO_ROOT / "src/panthera/data/genome/gencode.v49.annotation.gtf.gz"

# MLH1 c.116+1G>A: first intronic base after exon 1 (exon 1 ends at 36993663).
CHROM = "chr3"
VARIANT_POS = 36993664
REF, ALT = "G", "A"
DONOR_POS = 36993663
VARIANT_ID = f"{CHROM}-{VARIANT_POS}-{REF}-{ALT}"
SPLICEOGENIC_THRESHOLD = 0.1  # per the MCP server's guidance


def _resolve(env_var: str, default: Path) -> Path:
    path = Path(os.environ.get(env_var, default))
    if not path.exists():
        pytest.skip(f"{env_var} not set and {default} not found: {path}")
    return path


@pytest.fixture(scope="module")
def mlh1_reference(tmp_path_factory):
    """Builds a chr3-only FASTA and an MLH1-only GTF from the full references."""
    import pysam

    fasta = _resolve("PANTHERA_TEST_FASTA", DEFAULT_FASTA)
    gtf = _resolve("PANTHERA_TEST_GTF", DEFAULT_GTF)
    ref_dir = tmp_path_factory.mktemp("mlh1_reference")

    sub_fasta = ref_dir / "GRCh38.chr3.fasta"
    with pysam.FastaFile(str(fasta)) as fa:
        seq = fa.fetch(CHROM)
    assert seq[VARIANT_POS - 1].upper() == REF, "FASTA is not GRCh38"
    with open(sub_fasta, "w") as out:
        out.write(f">{CHROM}\n")
        for i in range(0, len(seq), 60):
            out.write(seq[i : i + 60] + "\n")

    sub_gtf = ref_dir / "gencode.MLH1.gtf"
    opener = gzip.open if gtf.suffix == ".gz" else open
    with opener(gtf, "rt") as src, open(sub_gtf, "w") as out:
        for line in src:
            if line.startswith("#") or 'gene_name "MLH1";' in line:
                out.write(line)

    return sub_fasta, sub_gtf, ref_dir


def test_mcp_survey_mlh1_canonical_donor_variant(mlh1_reference):
    from panthera.mcp_server import mcp

    fasta, gtf, ref_dir = mlh1_reference
    tsv = ref_dir / "mlh1_variants.tsv"
    tsv.write_text(f"chrom\tpos\tref\talt\n{CHROM}\t{VARIANT_POS}\t{REF}\t{ALT}\n")
    outdir = ref_dir / "out"
    prefix = "mlh1"

    _, structured = cast(
        tuple[Any, dict[str, Any]],
        asyncio.run(
            mcp.call_tool(
                "survey",
                {
                    "fasta": str(fasta),
                    "gtf": str(gtf),
                    "tsv": str(tsv),
                    "outdir": str(outdir),
                    "prefix": prefix,
                    "model_name": "modelp",
                    "genetic_background": "BASE",
                    "gene_target": ["MLH1"],
                    "cpus": 2,
                    "batch_size": 1,
                },
            )
        ),
    )
    message = structured["result"]
    results_path = outdir / f"{prefix}_survey_results.tsv"

    assert message.startswith("Survey complete"), message
    assert str(results_path) in message
    assert results_path.exists()

    df = pd.read_csv(results_path, sep="\t", dtype={"masked_delta_pos": str})
    hits = df[(df["gene_name"] == "MLH1") & (df["block_variants"] == VARIANT_ID)]
    assert not hits.empty, df.to_string()

    for _, row in hits.iterrows():
        assert row["population"] == "BASE"
        assert row["masked_delta"] >= SPLICEOGENIC_THRESHOLD
        assert str(DONOR_POS) in str(row["masked_delta_pos"]).split(";")


def test_mcp_rejects_spliceai_model():
    """The MCP schema must refuse the removed SpliceAI model before running."""
    from mcp.server.fastmcp.exceptions import ToolError

    from panthera.mcp_server import mcp

    with pytest.raises(ToolError):
        asyncio.run(
            mcp.call_tool(
                "query_fasta", {"fasta": "unused.fa", "model_name": "spliceai"}
            )
        )
