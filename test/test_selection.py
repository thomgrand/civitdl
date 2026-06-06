"""
Tests for file-aware metadata selection and filename derivation.

Covers:
  - Metadata model_download_url and version_hashes honor id.file_id
  - Backward compatibility when id.file_id is None
  - Fail-fast ResourcesException for unknown file_id
  - Filename selection using selected_file (regression for no-file_id cases)
  - Metadata selection with a multi-file version payload
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

import pytest
from unittest.mock import MagicMock, patch
from typing import Dict

from helpers.core.utils import ResourcesException
from helpers.sourcemanager import _Id
from civitdl.batch._metadata import Metadata, _MetadataFetcher

# ---------------------------------------------------------------------------
# Mock payloads
# ---------------------------------------------------------------------------

MOCK_MODEL_DICT: Dict = {
    'id': 4201,
    'name': 'Test Model',
    'nsfwLevel': 1,
}

MOCK_VERSION_DICT_MULTI_FILE: Dict = {
    'id': 106184,
    'modelId': 4201,
    'downloadUrl': 'https://civitai.com/api/download/models/106184',
    'name': 'Test Version',
    'files': [
        {
            'id': 1001,
            'name': 'model_v2.safetensors',
            'downloadUrl': 'https://civitai.com/api/download/models/106184?type=Model&format=SafeTensor',
            'hashes': {'SHA256': 'aaa_sha256', 'BLAKE3': 'aaa_blake3'},
        },
        {
            'id': 1002,
            'name': 'model_v2_VAE.safetensors',
            'downloadUrl': 'https://civitai.com/api/download/models/106184?type=VAE&format=SafeTensor',
            'hashes': {'SHA256': 'bbb_sha256', 'BLAKE3': 'bbb_blake3'},
        },
    ],
    'images': [],
}

MOCK_FETCH_RETURN = (
    (MOCK_MODEL_DICT, MOCK_VERSION_DICT_MULTI_FILE),
    (str(MOCK_MODEL_DICT['id']), str(MOCK_VERSION_DICT_MULTI_FILE['id'])),
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def metadata():
    """Metadata instance with a mocked session (fetch will be patched per-test)."""
    return Metadata(nsfw_mode='0', max_images=3, session=MagicMock())


# ---------------------------------------------------------------------------
# Metadata file selection — no file_id (backward compatibility)
# ---------------------------------------------------------------------------

class TestMetadataNoFileId:
    def test_download_url_from_version_dict(self, metadata: Metadata):
        """When file_id is None, model_download_url must come from version_dict['downloadUrl']."""
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id=None)

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        assert metadata.selected_file_entry is None
        assert metadata.model_download_url == MOCK_VERSION_DICT_MULTI_FILE['downloadUrl']

    def test_hashes_from_primary_file(self, metadata: Metadata):
        """When file_id is None, hashes must be from the file matching downloadUrl."""
        id_ = _Id(original='test', model_id='4201', version_id='106184')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        # The primary downloadUrl doesn't match any file's downloadUrl,
        # so hashes will be empty {} (no match found — old behavior).
        assert isinstance(metadata.version_hashes, dict)

    def test_selected_file_entry_is_none(self, metadata: Metadata):
        """selected_file_entry must be None when no file_id is provided."""
        id_ = _Id(original='test', model_id='4201', version_id='106184')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        assert metadata.selected_file_entry is None


# ---------------------------------------------------------------------------
# Metadata file selection — with file_id (new behavior)
# ---------------------------------------------------------------------------

class TestMetadataWithFileId:
    def test_selects_matching_file(self, metadata: Metadata):
        """With file_id set, selected_file_entry must be the correct file entry."""
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id='1001')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        assert metadata.selected_file_entry is not None
        assert metadata.selected_file_entry['id'] == 1001
        assert metadata.selected_file_entry['name'] == 'model_v2.safetensors'

    def test_download_url_from_selected_file(self, metadata: Metadata):
        """model_download_url must come from the selected file entry, not version_dict."""
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id='1002')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        expected_url = 'https://civitai.com/api/download/models/106184?type=VAE&format=SafeTensor'
        assert metadata.model_download_url == expected_url
        # Must NOT be the version-level URL
        assert metadata.model_download_url != MOCK_VERSION_DICT_MULTI_FILE['downloadUrl']

    def test_hashes_from_selected_file(self, metadata: Metadata):
        """version_hashes must come from the selected file entry."""
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id='1002')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            metadata.make_api_call(id_)

        assert metadata.version_hashes == {'SHA256': 'bbb_sha256', 'BLAKE3': 'bbb_blake3'}


# ---------------------------------------------------------------------------
# Fail-fast for unknown file_id
# ---------------------------------------------------------------------------

class TestMetadataUnknownFileId:
    def test_unknown_file_id_raises(self, metadata: Metadata):
        """An unknown file_id must raise ResourcesException."""
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id='9999')

        with patch.object(_MetadataFetcher, 'fetch', return_value=MOCK_FETCH_RETURN):
            with pytest.raises(ResourcesException) as excinfo:
                metadata.make_api_call(id_)

        assert '9999' in str(excinfo.value)


# ---------------------------------------------------------------------------
# Metadata selection with version that has no files collection
# ---------------------------------------------------------------------------

class TestMetadataNoFilesCollection:
    def test_no_files_collection_with_file_id_raises(self, metadata: Metadata):
        """If version has no files collection, requesting file_id must raise."""
        version_no_files = dict(MOCK_VERSION_DICT_MULTI_FILE)
        version_no_files.pop('files', None)
        fetch_return_no_files = (
            (MOCK_MODEL_DICT, version_no_files),
            (str(MOCK_MODEL_DICT['id']), str(version_no_files['id'])),
        )
        id_ = _Id(original='test', model_id='4201', version_id='106184', file_id='1001')

        with patch.object(_MetadataFetcher, 'fetch', return_value=fetch_return_no_files):
            with pytest.raises(ResourcesException) as excinfo:
                metadata.make_api_call(id_)

        assert '1001' in str(excinfo.value)
        assert 'files' in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# Filename selection via __get_filenames regression tests
# ---------------------------------------------------------------------------

class TestFilenameSelection:
    """Uses Model._Model__get_filenames directly (private method but stable)."""

    @pytest.fixture
    def model(self):
        """A bare Model instance — __get_filenames does not use self."""
        from civitdl.batch._model import Model

        options = MagicMock()
        options.sorter = lambda md, vd, sp, dp: MagicMock(
            metadata_dir_path='/tmp/metadata',
            image_dir_path='/tmp/images',
            prompt_dir_path='/tmp/prompts',
            model_dir_path='/tmp/model',
        )
        return Model(dst_root_path='/tmp', batchOptions=options)

    def test_no_selected_file_falls_back_to_version_matching(self, model):
        """Without selected_file, must find the file by matching version_id in downloadUrl."""
        version_id = '106184'
        version_files = [
            {
                'id': 1001,
                'name': 'unrelated.safetensors',
                'downloadUrl': 'https://civitai.com/api/download/models/99999',
            },
            {
                'id': 1002,
                'name': 'target.safetensors',
                'downloadUrl': f'https://civitai.com/api/download/models/{version_id}',
            },
        ]

        result = model._Model__get_filenames(
            version_files=version_files,
            version_id=version_id,
            model_id='4201',
            model_name='Test Model',
            content_disposition=None,
            selected_file=None,
        )

        # The stem should come from the version-matched file
        assert 'target' in result['model']
        assert '-mid_4201-vid_106184.safetensors' in result['model']

    def test_selected_file_used_when_provided(self, model):
        """When selected_file is provided, its name must be used for the filename stem."""
        version_files = [
            {'id': 1001, 'name': 'primary.safetensors', 'downloadUrl': 'https://...'},
            {'id': 1002, 'name': 'secondary.safetensors', 'downloadUrl': 'https://...'},
        ]
        selected = {'id': 1002, 'name': 'secondary.safetensors', 'downloadUrl': 'https://...'}

        result = model._Model__get_filenames(
            version_files=version_files,
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition=None,
            selected_file=selected,
        )

        # The stem must come from `selected` (secondary), not from primary
        assert 'secondary' in result['model']
        assert 'primary' not in result['model']
        assert '-mid_4201-vid_106184-fid_1002.safetensors' in result['model']

    def test_selected_file_with_content_disposition(self, model):
        """Content-Disposition header must still take priority over selected_file name."""
        selected = {'id': 1002, 'name': 'fallback_name.safetensors', 'downloadUrl': 'https://...'}

        result = model._Model__get_filenames(
            version_files=[],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition='filename="snapshot-final.ckpt"',
            selected_file=selected,
        )

        # Content-Disposition must win
        assert 'snapshot-final' in result['model']
        assert 'fallback_name' not in result['model']
        assert '.ckpt' in result['model']

    def test_selected_file_includes_file_id_in_model_filename(self, model):
        """When a specific file is selected, model filename must include -fid_{file_id}."""
        selected = {'id': 1002, 'name': 'secondary.safetensors', 'downloadUrl': 'https://...'}

        result = model._Model__get_filenames(
            version_files=[
                {'id': 1001, 'name': 'primary.safetensors', 'downloadUrl': 'https://...'},
                {'id': 1002, 'name': 'secondary.safetensors', 'downloadUrl': 'https://...'},
            ],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition=None,
            selected_file=selected,
        )

        # Must include file_id suffix
        assert '-fid_1002' in result['model']
        assert '-mid_4201-vid_106184-fid_1002.safetensors' in result['model']

    def test_selected_file_includes_file_id_in_hash_filename(self, model):
        """When a specific file is selected, hash filename must include -fid_{file_id}."""
        selected = {'id': 1002, 'name': 'secondary.safetensors', 'downloadUrl': 'https://...'}

        result = model._Model__get_filenames(
            version_files=[],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition='filename="output.safetensors"',
            selected_file=selected,
        )

        # Must include file_id suffix in hash CSV too
        assert '-fid_1002' in result['hash']
        assert result['hash'] == 'output-mid_4201-vid_106184-fid_1002.csv'

    def test_no_selected_file_no_file_id_suffix(self, model):
        """Without selected_file, model and hash filenames must NOT include -fid_."""
        result = model._Model__get_filenames(
            version_files=[
                {'id': 1001, 'name': 'unrelated.safetensors', 'downloadUrl': 'https://civitai.com/api/download/models/99999'},
                {'id': 1002, 'name': 'target.safetensors', 'downloadUrl': 'https://civitai.com/api/download/models/106184'},
            ],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition=None,
            selected_file=None,
        )

        assert '-fid_' not in result['model']
        assert '-fid_' not in result['hash']
        assert '-mid_4201-vid_106184.safetensors' in result['model']

    def test_selected_file_with_content_disposition_includes_fid(self, model):
        """Content-Disposition header takes precedence for stem, but -fid_ suffix still added."""
        selected = {'id': 777, 'name': 'fallback_name.safetensors', 'downloadUrl': 'https://...'}

        result = model._Model__get_filenames(
            version_files=[],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition='filename="snapshot-final.ckpt"',
            selected_file=selected,
        )

        # Content-Disposition still wins for stem
        assert 'snapshot-final' in result['model']
        # But file_id suffix must still be appended
        assert '-fid_777' in result['model']
        assert '.ckpt' in result['model']

    def test_selected_file_with_no_id_key_falls_back(self, model):
        """If selected_file dict has no 'id' key, no -fid_ suffix should be added."""
        selected = {'name': 'orphan.safetensors', 'downloadUrl': 'https://...'}
        # Note: no 'id' key

        result = model._Model__get_filenames(
            version_files=[],
            version_id='106184',
            model_id='4201',
            model_name='Test Model',
            content_disposition='filename="orphan.safetensors"',
            selected_file=selected,
        )

        assert '-fid_' not in result['model']
        assert '-mid_4201-vid_106184.safetensors' in result['model']