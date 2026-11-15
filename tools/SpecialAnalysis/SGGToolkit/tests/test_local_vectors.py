"""Missing deployment vectors must fail before the vendored download fallback."""
import pytest

from rs_tool_contracts.execution import ToolFailure
from sgg_tool.runtime import require_local_word_vectors


def test_missing_configured_dimension_is_a_deployment_failure(tmp_path):
    (tmp_path / "glove.6B.300d.pt").write_bytes(b"other dimension")
    with pytest.raises(ToolFailure) as caught:
        require_local_word_vectors(tmp_path, 200)
    assert caught.value.info.code == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("suffix", ["pt", "txt"])
def test_configured_dimension_can_be_loaded_from_a_local_asset(tmp_path, suffix):
    (tmp_path / ("glove.6B.200d." + suffix)).write_bytes(b"local asset")
    require_local_word_vectors(tmp_path, 200)
