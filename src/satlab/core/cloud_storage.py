"""Small Google Cloud Storage JSON API client with generation preconditions."""

import json
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


class Changed(ValueError):
    """The remote generation changed before the requested write."""


class GoogleStorage:
    def __init__(self, bucket, *, cloud=False):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket):
            raise ValueError("Use a plain Cloud Storage bucket name")
        self.bucket = bucket
        self.cloud = cloud
        self.token = None
        self.refresh_at = 0

    def _credentials(self):
        if self.cloud and time.monotonic() >= self.refresh_at:
            request = Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"},
            )
            with urlopen(request, timeout=10) as response:
                credentials = json.load(response)
            self.token = credentials["access_token"]
            self.refresh_at = time.monotonic() + max(0, credentials["expires_in"] - 60)
        elif not self.cloud and self.token is None:
            self.token = subprocess.check_output(
                [
                    shutil.which("gcloud.cmd") or "gcloud",
                    "auth",
                    "print-access-token",
                    "--quiet",
                ],
                text=True,
                timeout=30,
            ).strip()
        return self.token

    def _request(self, url, *, data=None):
        request = Request(
            url,
            data=data,
            headers={
                "Authorization": "Bearer " + self._credentials(),
                "Content-Type": "application/octet-stream",
            },
        )
        try:
            with urlopen(request, timeout=30) as response:
                return response.read(134_217_729)
        except HTTPError as exc:
            if exc.code == 404 and data is None:
                return None
            if exc.code == 412:
                raise Changed("Cloud object changed") from exc
            raise ValueError(f"Cloud Storage returned HTTP {exc.code}") from exc

    def get(self, key):
        base = f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{quote(key, safe='')}"
        metadata = self._request(base + "?fields=generation,size")
        if metadata is None:
            return None
        record = json.loads(metadata)
        generation = int(record["generation"])
        size = int(record["size"])
        if size > 134_217_728:
            raise ValueError("Cloud object exceeds the download limit")
        body = self._request(f"{base}?alt=media&generation={generation}")
        if body is None or len(body) != size:
            raise Changed("Cloud object changed during download")
        return body, generation

    def put(self, key, body, generation):
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{self.bucket}/o"
            f"?uploadType=media&name={quote(key, safe='')}&ifGenerationMatch={generation}"
        )
        return int(json.loads(self._request(url, data=body))["generation"])

    def delete(self, key):
        url = f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{quote(key, safe='')}"
        request = Request(
            url,
            method="DELETE",
            headers={"Authorization": "Bearer " + self._credentials()},
        )
        try:
            with urlopen(request, timeout=30):
                pass
        except HTTPError as exc:
            if exc.code != 404:
                raise ValueError(f"Cloud Storage returned HTTP {exc.code}") from exc
