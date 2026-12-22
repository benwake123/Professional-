"""Google Drive access (read-only). `DriveClient` is a protocol so tests and
other back ends (e.g. Dropbox) can be swapped in."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from hh.config import Settings

SCOPES = ["https://www.googleapis.com/auth/drive.readonly", "https://www.googleapis.com/auth/spreadsheets.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"


@dataclass
class DriveFile:
    id: str
    name: str
    mime_type: str
    size: int
    revision: str          # md5 checksum when available, else modifiedTime
    path: tuple[str, ...]  # folder names below the root, e.g. ("Incoming Content", "Match Footage")


class DriveClient(Protocol):
    def walk(self) -> Iterator[DriveFile]: ...
    def download(self, file_id: str, dest: Path) -> Path: ...


def google_credentials(s: Settings):
    from google.oauth2 import service_account

    return service_account.Credentials.from_service_account_file(s.google_service_account_file, scopes=SCOPES)


class GoogleDriveClient:
    def __init__(self, s: Settings):
        from googleapiclient.discovery import build

        self.s = s
        self.svc = build("drive", "v3", credentials=google_credentials(s), cache_discovery=False)

    def _list(self, parent: str) -> Iterator[dict]:
        token = None
        kwargs = {"supportsAllDrives": True, "includeItemsFromAllDrives": True}
        if self.s.google_shared_drive_id:
            kwargs.update(corpora="drive", driveId=self.s.google_shared_drive_id)
        while True:
            resp = self.svc.files().list(
                q=f"'{parent}' in parents and trashed=false",
                fields="nextPageToken, files(id,name,mimeType,size,md5Checksum,modifiedTime)",
                pageSize=200, pageToken=token, **kwargs,
            ).execute()
            yield from resp.get("files", [])
            token = resp.get("nextPageToken")
            if not token:
                return

    def walk(self) -> Iterator[DriveFile]:
        stack: list[tuple[str, tuple[str, ...]]] = [(self.s.google_drive_root_folder_id, ())]
        while stack:
            folder, path = stack.pop()
            for f in self._list(folder):
                if f["mimeType"] == FOLDER_MIME:
                    stack.append((f["id"], path + (f["name"],)))
                elif not f["mimeType"].startswith("application/vnd.google-apps."):
                    yield DriveFile(
                        id=f["id"], name=f["name"], mime_type=f["mimeType"], size=int(f.get("size", 0)),
                        revision=f.get("md5Checksum") or f["modifiedTime"], path=path,
                    )

    def download(self, file_id: str, dest: Path) -> Path:
        from googleapiclient.http import MediaIoBaseDownload

        dest.parent.mkdir(parents=True, exist_ok=True)
        req = self.svc.files().get_media(fileId=file_id, supportsAllDrives=True)
        with open(dest, "wb") as fh:
            dl = MediaIoBaseDownload(fh, req, chunksize=32 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk()
        return dest

    def verify(self) -> str:
        meta = self.svc.files().get(fileId=self.s.google_drive_root_folder_id, fields="name", supportsAllDrives=True).execute()
        return meta["name"]
