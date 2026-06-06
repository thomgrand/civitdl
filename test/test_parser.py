"""
Focused parser tests for SourceManager.parse_src().

Covers:
  - Numeric ID inputs
  - civitai.com browse/download URLs
  - civitai.red browse/download URLs
  - AIR strings (canonical, abbreviated, bare)
  - fileId retention in parsed _Id
  - Malformed AIR rejection (missing @version, unsupported source)
"""
import sys
import os

# Ensure the src directory is on the path so helpers.sourcemanager can be
# imported before the package is installed.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

import pytest
from helpers.core.utils import InputException
from helpers.sourcemanager import SourceManager, _Id

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sm():
    return SourceManager()


# ---------------------------------------------------------------------------
# Numeric IDs  (regression)
# ---------------------------------------------------------------------------

class TestNumericIDs:
    def test_single_numeric_id(self, sm: SourceManager):
        result = sm.parse_src(['123456'])
        assert len(result) == 1
        assert result[0].model_id == '123456'
        assert result[0].version_id is None
        assert result[0].file_id is None
        assert result[0].original == '123456'

    def test_multiple_numeric_ids(self, sm: SourceManager):
        result = sm.parse_src(['123456', '789012'])
        assert len(result) == 2
        assert result[0].model_id == '123456'
        assert result[1].model_id == '789012'

    def test_comma_separated_numeric_ids(self, sm: SourceManager):
        result = sm.parse_src(['123456,789012'])
        assert len(result) == 2
        assert result[0].model_id == '123456'
        assert result[1].model_id == '789012'


# ---------------------------------------------------------------------------
# civitai.com URLs  (regression)
# ---------------------------------------------------------------------------

class TestComURLs:
    def test_browse_url_no_version(self, sm: SourceManager):
        url = 'https://civitai.com/models/123456'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id == '123456'
        assert result[0].version_id is None
        assert result[0].file_id is None

    def test_browse_url_with_version(self, sm: SourceManager):
        url = 'https://civitai.com/models/123456?modelVersionId=789012'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id == '123456'
        assert result[0].version_id == '789012'
        assert result[0].file_id is None

    def test_download_url(self, sm: SourceManager):
        url = 'https://civitai.com/api/download/models/317633'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id is None
        assert result[0].version_id == '317633'
        assert result[0].file_id is None

    def test_download_url_with_fileId(self, sm: SourceManager):
        url = 'https://civitai.com/api/download/models/317633?fileId=456789'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id is None
        assert result[0].version_id == '317633'
        assert result[0].file_id == '456789'

    def test_download_url_with_fileId_and_other_params(self, sm: SourceManager):
        url = 'https://civitai.com/api/download/models/317633?type=Model&fileId=456789&format=SafeTensor'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].version_id == '317633'
        assert result[0].file_id == '456789'


# ---------------------------------------------------------------------------
# civitai.red URLs  (new)
# ---------------------------------------------------------------------------

class TestRedURLs:
    def test_red_browse_url(self, sm: SourceManager):
        url = 'https://civitai.red/models/123456'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id == '123456'
        assert result[0].version_id is None
        assert result[0].file_id is None

    def test_red_browse_url_with_version(self, sm: SourceManager):
        url = 'https://civitai.red/models/123456?modelVersionId=789012'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id == '123456'
        assert result[0].version_id == '789012'
        assert result[0].file_id is None

    def test_red_download_url(self, sm: SourceManager):
        url = 'https://civitai.red/api/download/models/317633'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id is None
        assert result[0].version_id == '317633'
        assert result[0].file_id is None

    def test_red_download_url_with_fileId(self, sm: SourceManager):
        url = 'https://civitai.red/api/download/models/317633?fileId=456789'
        result = sm.parse_src([url])
        assert len(result) == 1
        assert result[0].model_id is None
        assert result[0].version_id == '317633'
        assert result[0].file_id == '456789'


# ---------------------------------------------------------------------------
# AIR strings  (new)
# ---------------------------------------------------------------------------

class TestAIR:
    def test_full_air(self, sm: SourceManager):
        air = 'urn:air:stable-diffusion:checkpoint:civitai:4201@106184'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id is None

    def test_abbreviated_air(self, sm: SourceManager):
        air = 'air:stable-diffusion:checkpoint:civitai:4201@106184'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id is None

    def test_bare_air(self, sm: SourceManager):
        air = 'stable-diffusion:checkpoint:civitai:4201@106184'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id is None

    def test_air_with_fileId(self, sm: SourceManager):
        air = 'urn:air:stable-diffusion:checkpoint:civitai:4201@106184+78901'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id == '78901'

    def test_air_with_format(self, sm: SourceManager):
        air = 'urn:air:stable-diffusion:checkpoint:civitai:4201@106184.safetensors'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id is None

    def test_abbreviated_air_with_fileId_and_format(self, sm: SourceManager):
        air = 'air:stable-diffusion:checkpoint:civitai:4201@106184+78901.safetensors'
        result = sm.parse_src([air])
        assert len(result) == 1
        assert result[0].model_id == '4201'
        assert result[0].version_id == '106184'
        assert result[0].file_id == '78901'

    def test_comma_separated_air(self, sm: SourceManager):
        result = sm.parse_src(['urn:air:sd:ckpt:civitai:1@2,urn:air:sd:ckpt:civitai:3@4'])
        assert len(result) == 2
        assert result[0].model_id == '1'
        assert result[0].version_id == '2'
        assert result[1].model_id == '3'
        assert result[1].version_id == '4'


# ---------------------------------------------------------------------------
# Malformed / unsupported AIR  (fail-fast)
# ---------------------------------------------------------------------------

class TestMalformedAIR:
    def test_air_missing_version(self, sm: SourceManager):
        """AIR without @version should be rejected."""
        # Without @version the regex doesn't match — falls through to InputException
        with pytest.raises(InputException):
            sm.parse_src(['urn:air:stable-diffusion:checkpoint:civitai:4201'])

    def test_air_unsupported_source(self, sm: SourceManager):
        """AIR with non-civitai source should raise InputException."""
        with pytest.raises(InputException, match='Unsupported AIR source'):
            sm.parse_src(['urn:air:stable-diffusion:checkpoint:huggingface:4201@106184'])

    def test_unsupported_source_bare(self, sm: SourceManager):
        """Bare AIR with non-civitai source should raise InputException with explicit message."""
        with pytest.raises(InputException, match='Unsupported AIR source'):
            # This bare AIR has source=huggingface, which _parse_air should reject explicitly
            sm.parse_src(['stable-diffusion:checkpoint:huggingface:4201@106184'])

    def test_air_empty(self, sm: SourceManager):
        """Empty-ish AIR-like string should be rejected."""
        with pytest.raises(InputException):
            sm.parse_src(['urn:air:'])

    def test_air_invalid_id_types(self, sm: SourceManager):
        """AIR with non-numeric model_id should be rejected."""
        with pytest.raises(InputException):
            sm.parse_src(['urn:air:sd:ckpt:civitai:abc@123'])


# ---------------------------------------------------------------------------
# fileId retention across all input types
# ---------------------------------------------------------------------------

class TestFileIdRetention:
    def test_fileId_on_com_download(self, sm: SourceManager):
        url = 'https://civitai.com/api/download/models/100?fileId=999'
        result = sm.parse_src([url])
        assert result[0].file_id == '999'

    def test_fileId_on_red_download(self, sm: SourceManager):
        url = 'https://civitai.red/api/download/models/100?fileId=888'
        result = sm.parse_src([url])
        assert result[0].file_id == '888'

    def test_fileId_in_air(self, sm: SourceManager):
        air = 'urn:air:sd:ckpt:civitai:1@2+777'
        result = sm.parse_src([air])
        assert result[0].file_id == '777'

    def test_fileId_not_present_by_default(self, sm: SourceManager):
        result = sm.parse_src(['123456'])
        assert result[0].file_id is None

    def test_fileId_not_present_on_browse_url(self, sm: SourceManager):
        url = 'https://civitai.com/models/123456'
        result = sm.parse_src([url])
        assert result[0].file_id is None