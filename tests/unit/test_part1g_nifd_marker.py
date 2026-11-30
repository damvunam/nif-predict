"""Part 1g regression tests: PF00148 is NOT a nifD marker.

PF00148 (Oxidored_nitro) is a shared domain of NifD/NifK/NifE/NifN:
on the GCF_000021045.1 control it hits 11 proteins, only 1 of which
is real NifD (WP_012698832.1), and its cross-reactivity with true
NifK is what caused the NifK/NifD double label fixed in Part 1f-fix.
The nifD model is TIGR01282 (PGAP 19.0, equivalog, TC 653.55): on the
same control (pilot 27/11) it hits exactly the true NifD WP_012698832.1
at 871.6 bits and nothing else (no NifK, no NifH).
"""

import importlib.util
from pathlib import Path

from nifpredict.common.config import GENE_TO_PFAM_MAP, PFAM_TO_GENE_MAP
from nifpredict.ml.features.cluster_filter import ClusterFilter
from nifpredict.ml.features.feature_extractor import MarkerClusterExtractor
from nifpredict.ml.predictor import (
    PFAM_NAME_TO_GENE_MAP,
    _canonical_gene_family,
    _score_families,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = REPO_ROOT / "scripts" / "ml" / "setup_hmm_profiles.py"


def _load_setup_module():
    spec = importlib.util.spec_from_file_location(
        "setup_hmm_profiles", SETUP_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pf00148_not_mapped_to_nifd():
    assert "PF00148" not in PFAM_TO_GENE_MAP
    assert "PF00148" not in GENE_TO_PFAM_MAP
    assert PFAM_TO_GENE_MAP["TIGR01282"] == "nifD"
    assert GENE_TO_PFAM_MAP["nifD"] == "TIGR01282"


def test_canonical_gene_family_rejects_shared_domain_name():
    # The TIGR01282 file NAME is "nifD", which maps directly.
    assert _canonical_gene_family("nifD") == "nifD"
    # The old shared-domain name must NOT map to nifD anymore.
    assert _canonical_gene_family("Oxidored_nitro") == "Oxidored_nitro"
    assert "Oxidored_nitro" not in PFAM_NAME_TO_GENE_MAP
    # The other two core names are untouched.
    assert _canonical_gene_family("Fer4_NifH") == "nifH"
    assert _canonical_gene_family("nifK") == "nifK"


def test_score_families_with_real_nifd():
    score, capable = _score_families({"nifH", "nifD", "nifK"})
    assert score == 100.0
    assert capable is True
    score, capable = _score_families({"nifH", "nifD"})
    assert score == 70.0
    assert capable is True


def test_feature_extractor_core_pfams_use_tigr01282():
    extractor = MarkerClusterExtractor()
    assert extractor.core_pfams["nifD"] == "TIGR01282"
    assert "PF00148" not in extractor.core_pfams.values()
    assert "TIGR01282" in MarkerClusterExtractor.CORE_FAMILY_ALIASES["nifD"]
    assert "PF00148" not in MarkerClusterExtractor.CORE_FAMILY_ALIASES["nifD"]


def test_cluster_filter_core_d_families_use_tigr01282():
    assert "TIGR01282" in ClusterFilter.CORE_D_FAMILIES
    assert "PF00148" not in ClusterFilter.CORE_D_FAMILIES


def test_setup_script_downloads_nifd_from_pgap_not_pfam():
    setup = _load_setup_module()
    assert "nifD" not in setup.CORE_PFAM_ACCESSIONS
    assert setup.CORE_PFAM_ACCESSIONS == {"nifH": "PF00142"}
    nifd_spec = next(s for s in setup.HMM_REGISTRY if s.name == "nifD")
    assert nifd_spec.is_core is True
    assert nifd_spec.download_url == (
        "https://ftp.ncbi.nlm.nih.gov/hmm/19.0/hmm_PGAP.HMM/TIGR01282.1.HMM"
    )
    assert (
        nifd_spec.expected_sha256
        == "d7bb0e2ffc7dd79f30336bc2283ae2b1d7aea29d144b8a28f50b11c641a65a55"
    )
