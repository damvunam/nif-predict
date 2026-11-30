"""Part 1f regression tests: PF02826 is NOT a nifK marker.

PF02826 (2-Hacid_dh_C) detects generic 2-hydroxyacid dehydrogenases
(11 false hits on the GCF_000021045.1 control, none of them NifK) and
never detects real NifK. The nifK model is TIGR01286 (PGAP 19.0,
equivalog, TC 427.3): on the same control it hits exactly the true
NifK WP_012698833.1 at 990.8 bits and nothing else.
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


def test_pf02826_not_mapped_to_nifk():
    assert "PF02826" not in PFAM_TO_GENE_MAP
    assert "PF02826" not in GENE_TO_PFAM_MAP
    assert PFAM_TO_GENE_MAP["TIGR01286"] == "nifK"
    assert GENE_TO_PFAM_MAP["nifK"] == "TIGR01286"


def test_canonical_gene_family_rejects_false_nifk_name():
    # The TIGR01286 file NAME is "nifK", which maps directly.
    assert _canonical_gene_family("nifK") == "nifK"
    # The old false marker name must NOT map to nifK anymore.
    assert _canonical_gene_family("2-Hacid_dh_C") == "2-Hacid_dh_C"
    assert "2-Hacid_dh_C" not in PFAM_NAME_TO_GENE_MAP
    # Fer4_NifH still maps to nifH. Oxidored_nitro no longer maps to
    # nifD (Part 1g: PF00148 replaced by TIGR01282).
    assert _canonical_gene_family("Fer4_NifH") == "nifH"
    assert _canonical_gene_family("Oxidored_nitro") == "Oxidored_nitro"
    assert "Oxidored_nitro" not in PFAM_NAME_TO_GENE_MAP


def test_score_families_with_real_nifk():
    score, capable = _score_families({"nifH", "nifD", "nifK"})
    assert score == 100.0
    assert capable is True
    score, capable = _score_families({"nifH", "nifD"})
    assert score == 70.0
    assert capable is True


def test_feature_extractor_core_pfams_use_tigr01286():
    extractor = MarkerClusterExtractor()
    assert extractor.core_pfams["nifK"] == "TIGR01286"
    assert "PF02826" not in extractor.core_pfams.values()
    assert "TIGR01286" in MarkerClusterExtractor.CORE_FAMILY_ALIASES["nifK"]
    assert "PF02826" not in MarkerClusterExtractor.CORE_FAMILY_ALIASES["nifK"]


def test_cluster_filter_core_k_families_use_tigr01286():
    assert "TIGR01286" in ClusterFilter.CORE_K_FAMILIES
    assert "PF02826" not in ClusterFilter.CORE_K_FAMILIES


def test_setup_script_downloads_nifk_from_pgap_not_pfam():
    setup = _load_setup_module()
    assert "nifK" not in setup.CORE_PFAM_ACCESSIONS
    # Part 1g: nifD also left CORE_PFAM_ACCESSIONS (TIGR01282 from PGAP).
    assert setup.CORE_PFAM_ACCESSIONS == {"nifH": "PF00142"}
    nifk_spec = next(s for s in setup.HMM_REGISTRY if s.name == "nifK")
    assert nifk_spec.is_core is True
    assert nifk_spec.download_url == (
        "https://ftp.ncbi.nlm.nih.gov/hmm/19.0/hmm_PGAP.HMM/TIGR01286.1.HMM"
    )
    assert (
        nifk_spec.expected_sha256
        == "4381fc8b7f3f52276cab4917dff26e57a00cd08ec9e3eec32fc2eebe9436f981"
    )
