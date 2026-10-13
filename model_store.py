"""Publish and fetch immutable PXI model releases through private Cloudflare R2."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


_RELEASE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,159}$")
_RELEASE_FILES = (
    "config.json",
    "tokenizer.json",
    "model.msgpack",
    "training_metadata.json",
)
_MAX_RELEASE_FILE_SIZE = 10 * 1024 * 1024 * 1024


class ModelStoreError(RuntimeError):
    """Raised when a model release cannot be safely published or downloaded."""


def _storage_config() -> tuple[str, str, str, str, str] | None:
    account_id = os.environ.get("PXI_R2_ACCOUNT_ID", "").strip()
    bucket = os.environ.get("PXI_R2_BUCKET", "").strip()
    access_key = os.environ.get("PXI_R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("PXI_R2_SECRET_ACCESS_KEY", "").strip()
    prefix = os.environ.get("PXI_R2_PREFIX", "pxi/models").strip().strip("/")
    configured = (account_id, bucket, access_key, secret_key)
    if not any(configured):
        return None
    if not all(configured):
        raise ModelStoreError(
            "R2 model storage requires PXI_R2_ACCOUNT_ID, PXI_R2_BUCKET, "
            "PXI_R2_ACCESS_KEY_ID, and PXI_R2_SECRET_ACCESS_KEY."
        )
    if not re.fullmatch(r"[a-zA-Z0-9-]{10,64}", account_id):
        raise ModelStoreError("PXI_R2_ACCOUNT_ID has an invalid format.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        raise ModelStoreError("PXI_R2_BUCKET has an invalid format.")
    if prefix and any(part in {".", ".."} for part in prefix.split("/")):
        raise ModelStoreError("PXI_R2_PREFIX cannot contain dot path segments.")
    return account_id, bucket, access_key, secret_key, prefix


def _client(config: tuple[str, str, str, str, str]) -> Any:
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise ModelStoreError(
            "R2 storage is configured but boto3 is not installed."
        ) from error

    account_id, _bucket, access_key, secret_key, _prefix = config
    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 4, "mode": "standard"},
        ),
    )


def _object_key(prefix: str, *parts: str) -> str:
    path = "/".join(part.strip("/") for part in (prefix, *parts) if part.strip("/"))
    if not path or any(part in {".", ".."} for part in path.split("/")):
        raise ModelStoreError("Invalid R2 model object key.")
    return path


def publish_model_release(release_dir: str | Path) -> str:
    """Upload one complete release, publishing the current pointer last."""
    config = _storage_config()
    if config is None:
        raise ModelStoreError("Configure Cloudflare R2 before publishing a model.")
    app_url, deployment_key = _activation_config()

    release_path = Path(release_dir).resolve()
    release_id = release_path.name
    if not _RELEASE_ID_PATTERN.fullmatch(release_id) or not release_path.is_dir():
        raise ModelStoreError("The model release directory or ID is invalid.")

    client = _client(config)
    _account_id, bucket, _access_key, _secret_key, prefix = config
    files: dict[str, dict[str, Any]] = {}
    try:
        for filename in _RELEASE_FILES:
            file_path = release_path / filename
            if not file_path.is_file():
                if filename == "training_metadata.json":
                    continue
                raise ModelStoreError(
                    f"Model release is missing required file: {filename}."
                )
            if not file_path.resolve().is_relative_to(release_path):
                raise ModelStoreError(
                    f"Model release file escapes its release directory: {filename}."
                )
            digest = hashlib.sha256()
            size = file_path.stat().st_size
            if size > _MAX_RELEASE_FILE_SIZE:
                raise ModelStoreError(
                    f"Model release file exceeds the supported size: {filename}."
                )
            with file_path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            key = _object_key(prefix, "releases", release_id, filename)
            client.upload_file(str(file_path), bucket, key)
            files[filename] = {"sha256": digest.hexdigest(), "size": size}

        manifest = {
            "schema_version": 1,
            "release_id": release_id,
            "files": files,
        }
        manifest_key = _object_key(prefix, "releases", release_id, "manifest.json")
        client.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
            ContentType="application/json",
        )
        pointer = {
            "schema_version": 1,
            "release_id": release_id,
            "manifest_key": manifest_key,
        }
        client.put_object(
            Bucket=bucket,
            Key=_object_key(prefix, "current.json"),
            Body=json.dumps(pointer, separators=(",", ":")).encode("utf-8"),
            ContentType="application/json",
        )
        _activate_app_release(app_url, deployment_key, release_id)
    except ModelStoreError:
        raise
    except Exception as error:
        raise ModelStoreError(
            "Could not publish the trained model release to Cloudflare R2."
        ) from error
    return release_id


def sync_current_model_release(
    model_root: str | Path,
    *,
    expected_release_id: str | None = None,
) -> str | None:
    """Download and verify the current R2 release into ``model_root/models``."""
    config = _storage_config()
    if config is None:
        return None

    _account_id, bucket, _access_key, _secret_key, prefix = config
    client = _client(config)
    models_dir = (Path(model_root).resolve() / "models").resolve()
    releases_dir = (models_dir / "releases").resolve()
    try:
        response = client.get_object(
            Bucket=bucket,
            Key=_object_key(prefix, "current.json"),
        )
    except Exception as error:
        error_code = (
            error.response.get("Error", {}).get("Code")
            if hasattr(error, "response")
            else None
        )
        if error_code in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise ModelStoreError(
            "Could not read the current model pointer from Cloudflare R2."
        ) from error
    try:
        pointer = json.loads(response["Body"].read(64 * 1024 + 1))
        if not isinstance(pointer, dict) or pointer.get("schema_version") != 1:
            raise ModelStoreError("The R2 current-model pointer is invalid.")
        release_id = pointer.get("release_id")
        if (
            not isinstance(release_id, str)
            or not _RELEASE_ID_PATTERN.fullmatch(release_id)
        ):
            raise ModelStoreError("The R2 current-model release ID is invalid.")
        if expected_release_id and release_id != expected_release_id:
            raise ModelStoreError(
                "The R2 current release does not match the requested activation."
            )
        expected_manifest_key = _object_key(
            prefix, "releases", release_id, "manifest.json"
        )
        if pointer.get("manifest_key") != expected_manifest_key:
            raise ModelStoreError("The R2 model manifest path is invalid.")
        manifest_response = client.get_object(
            Bucket=bucket,
            Key=expected_manifest_key,
        )
        manifest = json.loads(manifest_response["Body"].read(256 * 1024 + 1))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
            or manifest.get("release_id") != release_id
            or not isinstance(manifest.get("files"), dict)
        ):
            raise ModelStoreError("The R2 model release manifest is invalid.")

        release_dir = (releases_dir / release_id).resolve()
        if not release_dir.is_relative_to(releases_dir):
            raise ModelStoreError("The R2 model release path is invalid.")
        if _local_release_is_valid(release_dir, manifest["files"]):
            _write_registry(models_dir, release_id)
            _mark_and_prune_r2_cache(releases_dir, release_id)
            return release_id

        release_dir.mkdir(parents=True, exist_ok=True)
        for filename in _RELEASE_FILES:
            file_metadata = manifest["files"].get(filename)
            if file_metadata is None and filename == "training_metadata.json":
                continue
            if (
                not isinstance(file_metadata, dict)
                or not isinstance(file_metadata.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", file_metadata["sha256"])
                or not isinstance(file_metadata.get("size"), int)
                or file_metadata["size"] < 0
                or file_metadata["size"] > _MAX_RELEASE_FILE_SIZE
            ):
                raise ModelStoreError(
                    f"The R2 manifest contains invalid metadata for {filename}."
                )
            object_key = _object_key(prefix, "releases", release_id, filename)
            file_response = client.get_object(Bucket=bucket, Key=object_key)
            body = file_response["Body"]
            temporary_path: Path | None = None
            try:
                digest = hashlib.sha256()
                size = 0
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=release_dir,
                    prefix=f".{filename}.",
                    suffix=".tmp",
                    delete=False,
                ) as target:
                    temporary_path = Path(target.name)
                    for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if (
                            size > file_metadata["size"]
                            or size > _MAX_RELEASE_FILE_SIZE
                        ):
                            raise ModelStoreError(
                                f"The R2 object exceeds its declared size: {filename}."
                            )
                        digest.update(chunk)
                        target.write(chunk)
                if (
                    size != file_metadata["size"]
                    or digest.hexdigest() != file_metadata["sha256"]
                ):
                    raise ModelStoreError(
                        f"Integrity verification failed for model file {filename}."
                    )
                temporary_path.replace(release_dir / filename)
                temporary_path = None
            finally:
                body.close()
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

        required_files = ("config.json", "tokenizer.json", "model.msgpack")
        if not all((release_dir / filename).is_file() for filename in required_files):
            raise ModelStoreError("The downloaded model release is incomplete.")
        _write_registry(models_dir, release_id)
        _mark_and_prune_r2_cache(releases_dir, release_id)
        return release_id
    except ModelStoreError:
        raise
    except Exception as error:
        raise ModelStoreError(
            "Could not synchronize the current model release from Cloudflare R2."
        ) from error


def _local_release_is_valid(
    release_dir: Path,
    files: dict[str, Any],
) -> bool:
    for filename in ("config.json", "tokenizer.json", "model.msgpack"):
        metadata = files.get(filename)
        if not isinstance(metadata, dict):
            return False
        file_path = release_dir / filename
        if not file_path.is_file() or file_path.stat().st_size != metadata.get("size"):
            return False
        digest = hashlib.sha256()
        with file_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != metadata.get("sha256"):
            return False
    return True


def _write_registry(models_dir: Path, release_id: str) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    registry = {
        "models": [
            {
                "id": release_id,
                "name": "PXI",
                "path": f"models/releases/{release_id}",
                "status": "trained",
            }
        ],
        "current_model": release_id,
    }
    registry_path = models_dir / "training_registry.json"
    temporary_path = registry_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    os.replace(temporary_path, registry_path)


def _mark_and_prune_r2_cache(releases_dir: Path, current_release_id: str) -> None:
    current_dir = releases_dir / current_release_id
    (current_dir / ".r2-managed").touch()
    for candidate in releases_dir.iterdir():
        if candidate.name == current_release_id or not candidate.is_dir():
            continue
        if not _RELEASE_ID_PATTERN.fullmatch(candidate.name):
            continue
        resolved = candidate.resolve()
        if (
            not resolved.is_relative_to(releases_dir)
            or not (resolved / ".r2-managed").is_file()
        ):
            continue
        shutil.rmtree(resolved)


def _activation_config() -> tuple[str, str]:
    app_url = os.environ.get("PXI_APP_SERVER_URL", "").strip().rstrip("/")
    deployment_key = os.environ.get("PXI_MODEL_DEPLOYMENT_KEY", "").strip()
    parsed_url = urlsplit(app_url)
    if (
        parsed_url.scheme != "https"
        or not parsed_url.hostname
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ModelStoreError(
            "Set PXI_APP_SERVER_URL to the HTTPS URL of the App Server."
        )
    if len(deployment_key) < 32 or not deployment_key.isascii():
        raise ModelStoreError(
            "PXI_MODEL_DEPLOYMENT_KEY must be at least 32 ASCII characters."
        )
    return app_url, deployment_key


def _activate_app_release(
    app_url: str,
    deployment_key: str,
    release_id: str,
) -> None:
    request = Request(
        f"{app_url}/internal/model-releases/activate",
        data=json.dumps({"release_id": release_id}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {deployment_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            if not 200 <= response.status < 300:
                raise ModelStoreError(
                    f"App Server rejected model activation (HTTP {response.status})."
                )
    except HTTPError as error:
        raise ModelStoreError(
            f"App Server rejected model activation (HTTP {error.code})."
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise ModelStoreError(
            "The trained model was uploaded, but the App Server could not be reached "
            "to activate it."
        ) from error
