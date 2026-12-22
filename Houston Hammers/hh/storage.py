"""Media storage. `local` for development; `s3` (any S3-compatible bucket) for
production, because Instagram must fetch media from a public HTTPS URL."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

import hashlib
import hmac
import time
from urllib.parse import quote

from hh.config import PROJECT_ROOT, Settings, get_settings


class Storage(Protocol):
    def put_file(self, key: str, path: Path, content_type: str | None = None) -> str: ...
    def fetch(self, key: str, dest: Path) -> Path: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...
    def public_url(self, key: str) -> str | None: ...
    def publish_url(self, key: str, ttl_seconds: int = 7200) -> str | None: ...


def sign_media(secret: str, key: str, exp: int) -> str:
    return hmac.new(secret.encode(), f"{key}|{exp}".encode(), hashlib.sha256).hexdigest()


class LocalStorage:
    def __init__(self, root: Path, public_base_url: str | None = None, secret: str | None = None):
        self.root = root
        self.public_base_url = public_base_url
        self.secret = secret
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise ValueError("key escapes storage root")
        return p

    def put_file(self, key: str, path: Path, content_type: str | None = None) -> str:
        dest = self._p(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        return key

    def fetch(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._p(key), dest)
        return dest

    def local_path(self, key: str) -> Path:
        return self._p(key)

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def public_url(self, key: str) -> str | None:
        return None  # local files are never public; use publish_url() (signed, expiring)


    def publish_url(self, key: str, ttl_seconds: int = 7200) -> str | None:
        """Expiring signed URL served by this backend at /media/<key>."""
        if not (self.public_base_url and self.secret):
            return None
        exp = int(time.time()) + ttl_seconds
        sig = sign_media(self.secret, key, exp)
        return f"{self.public_base_url.rstrip('/')}/media/{quote(key)}?exp={exp}&sig={sig}"


class S3Storage:
    def __init__(self, s: Settings):
        import boto3  # lazy: only needed in production

        self.bucket = s.s3_bucket
        self.base = (s.s3_public_base_url or "").rstrip("/")
        self.client = boto3.client(
            "s3", endpoint_url=s.s3_endpoint_url, region_name=s.s3_region,
            aws_access_key_id=s.s3_access_key_id, aws_secret_access_key=s.s3_secret_access_key,
        )

    def put_file(self, key: str, path: Path, content_type: str | None = None) -> str:
        extra = {"ContentType": content_type} if content_type else {}
        self.client.upload_file(str(path), self.bucket, key, ExtraArgs=extra or None)
        return key

    def fetch(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(dest))
        return dest

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:  # noqa: BLE001
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def public_url(self, key: str) -> str | None:
        return f"{self.base}/{key}" if self.base else None

    def publish_url(self, key: str, ttl_seconds: int = 7200) -> str | None:
        return self.client.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=ttl_seconds)


def get_storage(s: Settings | None = None) -> Storage:
    s = s or get_settings()
    if s.storage_backend.lower() == "s3":
        return S3Storage(s)
    data = Path(s.data_dir)
    root = data if data.is_absolute() else PROJECT_ROOT / data
    return LocalStorage(root / "storage", s.hh_public_base_url, s.hh_secret_key)
