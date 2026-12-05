from pathlib import Path

import pytest

from wsp_quant.downloads import DownloadError, check_disk_capacity, required_bytes


def test_required_bytes_for_one_artifact() -> None:
    assert required_bytes(["gguf_q2_k"]) == 415_182_688


def test_capacity_check_fails_with_absurd_headroom(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="Insufficient disk"):
        check_disk_capacity(tmp_path, ["gguf_q2_k"], working_headroom_bytes=10**30)
