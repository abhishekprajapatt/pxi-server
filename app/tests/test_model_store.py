from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_store


class _ObjectBody(io.BytesIO):
    def iter_chunks(self, chunk_size: int) -> list[bytes]:
        chunks = []
        while chunk := self.read(chunk_size):
            chunks.append(chunk)
        return chunks


class _FakeR2Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str,
    ) -> None:
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, _ObjectBody]:
        return {"Body": _ObjectBody(self.objects[(Bucket, Key)])}


class ModelStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _FakeR2Client()
        self.environment = patch.dict(
            os.environ,
            {
                "PXI_R2_ACCOUNT_ID": "0123456789abcdef0123456789abcdef",
                "PXI_R2_BUCKET": "pxi-models",
                "PXI_R2_ACCESS_KEY_ID": "access-key",
                "PXI_R2_SECRET_ACCESS_KEY": "secret-key",
                "PXI_R2_PREFIX": "pxi/models",
                "PXI_APP_SERVER_URL": "https://pxi.example.com",
                "PXI_MODEL_DEPLOYMENT_KEY": "k" * 48,
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_training_release_is_published_then_synced_for_app(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            release_dir = Path(temp_dir) / "pxi-800m-20261013t000000000000z"
            release_dir.mkdir()
            release_files = {
                "config.json": b'{"hidden_dim":1280}',
                "tokenizer.json": b'{"model":{}}',
                "model.msgpack": b"trained-weights",
                "training_metadata.json": b'{"epochs":2}',
            }
            for filename, content in release_files.items():
                (release_dir / filename).write_bytes(content)

            with (
                patch.object(model_store, "_client", return_value=self.client),
                patch.object(model_store, "_activate_app_release") as activate,
            ):
                release_id = model_store.publish_model_release(release_dir)
                cache_root = Path(temp_dir) / "app-disk"
                synced_release = model_store.sync_current_model_release(
                    cache_root,
                    expected_release_id=release_id,
                )

            self.assertEqual(synced_release, release_id)
            activate.assert_called_once_with(
                "https://pxi.example.com",
                "k" * 48,
                release_id,
            )
            for filename, content in release_files.items():
                self.assertEqual(
                    (cache_root / "models" / "releases" / release_id / filename)
                    .read_bytes(),
                    content,
                )
            registry = json.loads(
                (cache_root / "models" / "training_registry.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(registry["current_model"], release_id)


if __name__ == "__main__":
    unittest.main()
