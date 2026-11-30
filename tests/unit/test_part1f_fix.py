"""Part 1f-fix regression tests (review của Gemini chat, 27/11/2026).

1. Stale profile: setup phải kiểm SHA-256 của file profile đã có trên đĩa
   (vd nifK.hmm cũ PF02826 còn sót sau khi đổi model) và tải lại khi sai SHA,
   thay vì dùng lặng lẽ.
2. Đếm trùng: một protein NifK thật bị PF00148 ghi nifD và TIGR01286 ghi
   nifK; phải ưu tiên TIGR01286, nếu không genome chỉ có nifH + nifK sẽ bị
   chấm 100.0 thay vì 65.0 (dương tính giả).
3. download_plain_profile phải ghi atomic (file tạm + os.replace) và dọn
   sạch khi lỗi mạng/timeout/SHA sai.
"""

import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from nifpredict.ml.predictor import (
    _canonical_gene_family,
    _drop_duplicate_nifd_hits,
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


def _hits_df(rows):
    return pd.DataFrame(rows, columns=["target_protein", "gene_family"])


# --- 2. Dedup nifD/nifK ---


def test_drop_duplicate_nifd_hits_prefers_tigr01286():
    df = _hits_df(
        [
            {"target_protein": "WP_A", "gene_family": "nifH"},
            {"target_protein": "WP_B", "gene_family": "nifD"},
            {"target_protein": "WP_B", "gene_family": "nifK"},
            {"target_protein": "WP_C", "gene_family": "nifD"},
        ]
    )
    out = _drop_duplicate_nifd_hits(df)
    assert len(out) == 3
    assert set(zip(out["target_protein"], out["gene_family"])) == {
        ("WP_A", "nifH"),
        ("WP_B", "nifK"),
        ("WP_C", "nifD"),
    }


def test_drop_duplicate_nifd_hits_no_nifk_unchanged():
    df = _hits_df(
        [
            {"target_protein": "WP_A", "gene_family": "nifH"},
            {"target_protein": "WP_B", "gene_family": "nifD"},
        ]
    )
    out = _drop_duplicate_nifd_hits(df)
    assert out.equals(df)


def test_drop_duplicate_nifd_hits_empty():
    out = _drop_duplicate_nifd_hits(_hits_df([]))
    assert out.empty


def test_score_families_edge_cases():
    # Genome chỉ có nifH + nifK (thiếu nifD thật): 65, âm tính.
    score, capable = _score_families({"nifH", "nifK"})
    assert (score, capable) == (65.0, False)
    # Một gen nifK đơn lẻ: 30, âm tính.
    score, capable = _score_families({"nifK"})
    assert (score, capable) == (30.0, False)
    score, capable = _score_families({"nifD", "nifK"})
    assert (score, capable) == (65.0, False)


def test_false_marker_name_adds_no_score():
    # Tên marker sai cũ không được tính điểm dù đi cùng nifH.
    assert _canonical_gene_family("2-Hacid_dh_C") != "nifK"
    score, capable = _score_families({"nifH", "2-Hacid_dh_C"})
    assert (score, capable) == (35.0, False)


# --- 3. download_plain_profile ---


def _nifk_spec(setup, url, sha):
    return setup.HMMProfileSpec(
        "nifK",
        "nifK.hmm",
        "core_nif",
        is_core=True,
        download_url=url,
        expected_sha256=sha,
    )


def _mock_urlopen(payload=None, error=None):
    if error is not None:
        mocked = mock.MagicMock()
        mocked.__enter__.side_effect = error
        return mocked
    response = mock.MagicMock()
    response.__enter__.return_value = BytesIO(payload)
    response.__exit__.return_value = False
    return response


def test_download_plain_profile_success(tmp_path):
    setup = _load_setup_module()
    content = b"HMMER3/f dummy nifK model\nNAME  nifK\n"
    spec = _nifk_spec(
        setup, "https://example.invalid/TIGR01286.1.HMM",
        hashlib.sha256(content).hexdigest(),
    )
    with mock.patch.object(
        setup.urllib.request, "urlopen",
        return_value=_mock_urlopen(payload=content),
    ):
        assert setup.download_plain_profile(spec, tmp_path) is True
    assert (tmp_path / "nifK.hmm").read_bytes() == content
    assert not list(tmp_path.glob("*.tmp"))


def test_download_plain_profile_no_sha_check(tmp_path):
    setup = _load_setup_module()
    content = b"anything goes without sha"
    spec = _nifk_spec(setup, "https://example.invalid/x.HMM", None)
    with mock.patch.object(
        setup.urllib.request, "urlopen",
        return_value=_mock_urlopen(payload=content),
    ):
        assert setup.download_plain_profile(spec, tmp_path) is True
    assert (tmp_path / "nifK.hmm").read_bytes() == content


def test_download_plain_profile_bad_sha_removes_target(tmp_path):
    setup = _load_setup_module()
    spec = _nifk_spec(
        setup, "https://example.invalid/TIGR01286.1.HMM",
        hashlib.sha256(b"expected content").hexdigest(),
    )
    with mock.patch.object(
        setup.urllib.request, "urlopen",
        return_value=_mock_urlopen(payload=b"wrong content"),
    ):
        assert setup.download_plain_profile(spec, tmp_path) is False
    assert not (tmp_path / "nifK.hmm").exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("error", [TimeoutError("timed out")])
def test_download_plain_profile_timeout(tmp_path, error):
    setup = _load_setup_module()
    spec = _nifk_spec(
        setup, "https://example.invalid/TIGR01286.1.HMM",
        hashlib.sha256(b"x").hexdigest(),
    )
    with mock.patch.object(
        setup.urllib.request, "urlopen",
        return_value=_mock_urlopen(error=error),
    ):
        assert setup.download_plain_profile(spec, tmp_path) is False
    assert not (tmp_path / "nifK.hmm").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_download_plain_profile_url_error(tmp_path):
    import urllib.error

    setup = _load_setup_module()
    spec = _nifk_spec(
        setup, "https://example.invalid/TIGR01286.1.HMM",
        hashlib.sha256(b"x").hexdigest(),
    )
    with mock.patch.object(
        setup.urllib.request, "urlopen",
        return_value=_mock_urlopen(
            error=urllib.error.URLError("connection refused")
        ),
    ):
        assert setup.download_plain_profile(spec, tmp_path) is False
    assert not (tmp_path / "nifK.hmm").exists()
    assert not list(tmp_path.glob("*.tmp"))


# --- 1. Stale profile trong setup pipeline ---


def test_remove_profile_and_indexes(tmp_path):
    setup = _load_setup_module()
    hmm = tmp_path / "nifK.hmm"
    hmm.write_bytes(b"stale")
    (tmp_path / "nifK.hmm.h3f").write_bytes(b"stale")
    (tmp_path / "nifK.hmm.h3i").write_bytes(b"stale")
    (tmp_path / "nifK.h3m").write_bytes(b"stale")
    (tmp_path / "keep.txt").write_bytes(b"keep")
    setup._remove_profile_and_indexes(hmm)
    assert not hmm.exists()
    assert not (tmp_path / "nifK.hmm.h3f").exists()
    assert not (tmp_path / "nifK.hmm.h3i").exists()
    assert not (tmp_path / "nifK.h3m").exists()
    assert (tmp_path / "keep.txt").read_bytes() == b"keep"


def test_setup_replaces_stale_nifk_profile(tmp_path, monkeypatch):
    setup = _load_setup_module()
    new_content = b"HMMER3/f dummy nifK model\nNAME  nifK\nACC   TIGR01286.1\n"
    remote = tmp_path / "remote" / "TIGR01286.1.HMM"
    remote.parent.mkdir()
    remote.write_bytes(new_content)
    spec = _nifk_spec(
        setup, remote.as_uri(), hashlib.sha256(new_content).hexdigest()
    )
    monkeypatch.setattr(setup, "HMM_REGISTRY", [spec])
    # Ép nhánh bỏ qua hmmpress để test xác định (không phụ thuộc binary).
    monkeypatch.setattr(setup.shutil, "which", lambda _: None)

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "nifK.hmm").write_bytes(b"stale PF02826 content")
    (profiles_dir / "nifK.hmm.h3f").write_bytes(b"stale")
    (profiles_dir / "nifK.h3i").write_bytes(b"stale")
    (profiles_dir / "other.txt").write_bytes(b"keep me")

    ready = setup.setup_hmm_pipeline(profiles_dir)

    assert "nifK" in ready
    assert (profiles_dir / "nifK.hmm").read_bytes() == new_content
    assert not (profiles_dir / "nifK.hmm.h3f").exists()
    assert not (profiles_dir / "nifK.h3i").exists()
    assert (profiles_dir / "other.txt").read_bytes() == b"keep me"
    assert (profiles_dir / "hmm_manifest.json").is_file()
    assert not list(profiles_dir.glob("*.tmp"))


def test_setup_keeps_fresh_nifk_profile(tmp_path, monkeypatch):
    setup = _load_setup_module()
    content = b"HMMER3/f dummy nifK model\nNAME  nifK\nACC   TIGR01286.1\n"
    remote = tmp_path / "remote" / "TIGR01286.1.HMM"
    remote.parent.mkdir()
    remote.write_bytes(content)
    spec = _nifk_spec(
        setup, remote.as_uri(), hashlib.sha256(content).hexdigest()
    )
    monkeypatch.setattr(setup, "HMM_REGISTRY", [spec])
    monkeypatch.setattr(setup.shutil, "which", lambda _: None)

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "nifK.hmm").write_bytes(content)

    ready = setup.setup_hmm_pipeline(profiles_dir)

    assert "nifK" in ready
    # File đúng SHA không bị tải lại: nội dung giữ nguyên, không có file tạm.
    assert (profiles_dir / "nifK.hmm").read_bytes() == content
    assert not list(profiles_dir.glob("*.tmp"))
