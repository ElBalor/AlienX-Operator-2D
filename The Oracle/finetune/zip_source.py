"""Read images out of a zip that lives inside a Hugging Face dataset repo.

Some image corpora are published as one enormous zip next to a JSON manifest
instead of parquet shards. ``datasets`` cannot stream those: a zip of images has
no arrow schema, and a repository whose card declares a ``ClassLabel`` makes the
loader read the top-level folder (``train/``) as a class name. The SuSy dataset
is the case that matters here, and its zip also mixes packaging styles - four
classes are parquet files storing image bytes, two are loose PNG members.

This module keeps that mess out of the builder: it opens the zip with HTTP range
requests (a 15 GB archive is never downloaded whole), lists members, and yields
decoded images one at a time. A local path works too, which is what the tests
use.
"""

from __future__ import annotations

import io
import os
import random
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

from PIL import Image

CHUNK = 4 << 20
"""Range size. The cache keeps a handful of these, so reads should be ordered."""

_RETRIES = 4


def resolve_archive_url(dataset: str, path: str, revision: str = "main") -> str:
    """Build the download URL for one file inside a Hub dataset repository.

    An existing local path is returned unchanged, so a mirrored archive (and
    the tests) can stand in for the Hub file.
    """
    if Path(path).is_file():
        return str(path)
    return f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"


class RemoteZipFile(io.RawIOBase):
    """A seekable, read-only file over HTTP range requests.

    ``zipfile`` walks to the end of the archive for the central directory and
    then jumps backwards for every member, so this only works if the server
    honours ``Range``. Hugging Face's CDN does (it answers 206); a server that
    answers 200 gets a clear error instead of a mysterious decode failure.
    """

    def __init__(self, url: str, token: str | None = None, chunk: int = CHUNK,
                 timeout: float = 60.0):
        self.url = url
        self.chunk = chunk
        self.timeout = timeout
        self._headers = {"User-Agent": "oracle-finetune/0.1"}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"
        self._chunks: dict[int, bytes] = {}
        self._pos = 0
        request = urllib.request.Request(url, headers=self._headers, method="HEAD")
        with self._open(request) as response:
            length = response.headers.get("Content-Length")
            if length is None:
                raise RuntimeError(f"{url} did not report a Content-Length; "
                                   "cannot open it as a remote zip")
            self._size = int(length)

    # -- plumbing ---------------------------------------------------------
    def _open(self, request):
        last: Exception | None = None
        for attempt in range(_RETRIES):
            try:
                return urllib.request.urlopen(request, timeout=self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"could not reach {request.full_url}: {last}")

    def _fetch(self, start: int, length: int) -> bytes:
        """Read ``length`` bytes at ``start``, retrying short responses.

        The CDN occasionally closes a range body early; ``http.client`` then
        raises IncompleteRead with the bytes it did receive, so the request is
        resumed from where it stopped rather than restarted.
        """
        want = min(length, self._size - start)
        if want <= 0:
            return b""
        collected = bytearray()
        while len(collected) < want:
            offset = start + len(collected)
            request = urllib.request.Request(
                self.url,
                headers={**self._headers, "Range": f"bytes={offset}-{offset + want - len(collected) - 1}"},
            )
            try:
                with self._open(request) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"{self.url} ignored the Range header (HTTP {response.status}); "
                            "the archive cannot be read remotely")
                    collected.extend(response.read())
            except Exception as exc:  # partial bodies raise from response.read()
                partial = getattr(exc, "partial", None)
                if partial:
                    collected.extend(partial)
                elif isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                    break
                elif len(collected) >= want:
                    break
                elif isinstance(exc, RuntimeError):
                    raise
                else:
                    time.sleep(1)
                if not partial and len(collected) < want:
                    # Nothing arrived; let _open's own retry budget handle it.
                    time.sleep(1)
            if len(collected) >= want:
                break
        return bytes(collected)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self._pos = offset
        elif whence == os.SEEK_CUR:
            self._pos += offset
        elif whence == os.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        return self._pos

    def readinto(self, buffer) -> int:
        size = len(buffer)
        if self._pos >= self._size or size <= 0:
            return 0
        index = self._pos // self.chunk
        data = self._chunks.get(index)
        if data is None:
            data = self._fetch(index * self.chunk, self.chunk)
            if len(self._chunks) > 8:
                self._chunks.pop(next(iter(self._chunks)))
            self._chunks[index] = data
        start = self._pos - index * self.chunk
        piece = data[start:start + size]
        buffer[:len(piece)] = piece
        self._pos += len(piece)
        return len(piece)


def open_archive(target: str | Path, token: str | None = None) -> zipfile.ZipFile:
    """Open a zip by local path or http(s) URL."""
    text = str(target)
    if text.startswith(("http://", "https://")):
        stream = io.BufferedReader(RemoteZipFile(text, token=token), buffer_size=1 << 20)
        return zipfile.ZipFile(stream)
    return zipfile.ZipFile(text)


def file_members(archive: zipfile.ZipFile) -> list[str]:
    """Every real file, without the directory entries."""
    return [info.filename for info in archive.infolist() if not info.filename.endswith("/")]


def member_class(name: str) -> str:
    """The class folder of a member, ignoring a leading split directory."""
    parts = [part for part in name.split("/") if part]
    if len(parts) < 2:
        return ""
    return parts[1] if len(parts) >= 3 else parts[0]


def member_size(archive: zipfile.ZipFile, name: str) -> int:
    return archive.getinfo(name).file_size


def read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    """Read one small member (a single image) into memory."""
    with archive.open(name) as handle:
        return handle.read()


def download_member(archive: zipfile.ZipFile, name: str, directory: Path,
                    progress: bool = True) -> Path:
    """Materialise one member on local disk.

    Parquet members have to be seekable, and a deflated member cannot be read
    out of order, so the whole entry is written once and then read with arrow.
    """
    destination = Path(directory) / os.path.basename(name)
    size = member_size(archive, name)
    started = time.time()
    if progress:
        print(f"  downloading {name} ({size / 1e6:.0f} MB)", flush=True)
    with archive.open(name) as source, destination.open("wb") as sink:
        while True:
            block = source.read(8 << 20)
            if not block:
                break
            sink.write(block)
    if progress:
        elapsed = max(time.time() - started, 1e-6)
        print(f"  fetched {destination.name} {size / 1e6:.0f} MB "
              f"at {size / 1e6 / elapsed:.1f} MB/s", flush=True)
    return destination


def _to_bytes(value) -> bytes | None:
    """Normalise the ways a parquet row can carry an encoded image."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return bytes(value["bytes"])
        if value.get("path"):
            return Path(value["path"]).read_bytes()
    return None


def parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return [field.name for field in pq.ParquetFile(str(path)).schema_arrow]


def parquet_image_column(path: Path, preferred: str | None = None) -> str:
    """Pick the column that stores encoded image bytes."""
    import pyarrow.parquet as pq

    schema = pq.ParquetFile(str(path)).schema_arrow
    if preferred:
        if preferred not in [field.name for field in schema]:
            raise ValueError(f"{path.name} has no column {preferred!r}; "
                             f"available: {[field.name for field in schema]}")
        return preferred
    for field in schema:
        if str(field.type) in {"binary", "large_binary"}:
            return field.name
    raise ValueError(f"{path.name} has no binary column to read images from; "
                     f"columns: {[field.name for field in schema]}")


def parquet_row_count(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(str(path)).metadata.num_rows


def parquet_images(path: Path, indices: set[int] | None = None,
                   image_column: str | None = None,
                   batch_size: int = 128) -> Iterator[tuple[int, bytes]]:
    """Yield ``(row_index, encoded_bytes)`` for the requested rows.

    ``indices`` is a sorted set, so a sampled subset costs one sequential pass
    rather than random seeks - the same trick the zip member reads use.
    """
    import pyarrow.parquet as pq

    column = image_column or parquet_image_column(path)
    handle = pq.ParquetFile(str(path))
    seen = 0
    for batch in handle.iter_batches(batch_size=batch_size, columns=[column]):
        values = batch.column(0).to_pylist()
        for offset, value in enumerate(values):
            index = seen + offset
            if indices is None or index in indices:
                payload = _to_bytes(value)
                if payload:
                    yield index, payload
        seen += len(values)
        if indices is not None and seen > max(indices, default=-1):
            break


def decode(payload: bytes) -> Image.Image:
    return Image.open(io.BytesIO(payload)).convert("RGB")


def sample_indices(total: int, limit: int, rng: random.Random) -> set[int]:
    """Deterministic, order-independent subset of ``range(total)``."""
    limit = min(limit, total)
    return set(rng.sample(range(total), limit))
