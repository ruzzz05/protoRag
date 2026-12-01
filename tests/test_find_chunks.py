"""protoRag encuentra los chunks en carpetas por fuente y en el formato antiguo."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import ingest  # noqa: E402


def make(root: Path, *parts: str) -> Path:
    folder = root.joinpath(*parts)
    folder.mkdir(parents=True)
    path = folder / "chunks_v3.json"
    path.write_text("[]", encoding="utf-8")
    return path


class FindChunkFiles(unittest.TestCase):
    def test_flat_and_per_source_folders(self):
        root = Path(tempfile.mkdtemp(prefix="protoRag_data_"))
        old = make(root, "1111.1111v1")
        nested = make(root, "arxiv", "2222.2222v2")
        self.assertEqual(ingest.find_chunk_files(root), [old, nested])

    def test_duplicate_prefers_per_source_folder(self):
        root = Path(tempfile.mkdtemp(prefix="protoRag_data_"))
        make(root, "1111.1111v1")
        nested = make(root, "arxiv", "1111.1111v1")
        self.assertEqual(ingest.find_chunk_files(root), [nested])


class DataFolder(unittest.TestCase):
    def test_default_data_folder_is_called_outputs(self):
        self.assertEqual(config._default_data_dir().name, "outputs")


if __name__ == "__main__":
    unittest.main()
