"""Optional C++ memory scorer with an equivalent pure-Python fallback."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
from pathlib import Path
from typing import Sequence


_UINT64 = ctypes.c_uint64
_SIZE_T = ctypes.c_size_t
_UINT32 = ctypes.c_uint32


def _token_ids(text: str) -> list[int]:
    tokens = set(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))
    return sorted({
        int.from_bytes(
            hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
            byteorder="little",
        )
        for token in tokens
    })


class NativeMemoryRanker:
    """Rank token overlap in native C++ when its optional library is built."""

    def __init__(self, library_path: str | Path | None = None) -> None:
        configured_path = library_path or os.environ.get(
            "PRAJAPATT_NATIVE_LIBRARY"
        )
        self._library = self._load_library(configured_path)

    @staticmethod
    def _default_library_path() -> Path:
        system = platform.system()
        if system == "Windows":
            filename = "prajapatt_memory_ranker.dll"
        elif system == "Darwin":
            filename = "libprajapatt_memory_ranker.dylib"
        else:
            filename = "libprajapatt_memory_ranker.so"
        return Path(__file__).resolve().parents[2] / "native" / "build" / filename

    @classmethod
    def _load_library(cls, library_path: str | Path | None):
        if library_path:
            path = Path(library_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Configured native memory library does not exist: {path}"
                )
        else:
            base_path = cls._default_library_path()
            candidates = [
                base_path,
                *(base_path.parent / configuration / base_path.name for configuration in (
                    "Debug",
                    "Release",
                    "RelWithDebInfo",
                    "MinSizeRel",
                )),
            ]
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            return None

        library = ctypes.CDLL(str(path))
        scorer = library.prajapatt_score_overlap
        scorer.argtypes = [
            ctypes.POINTER(_UINT64),
            _SIZE_T,
            ctypes.POINTER(_UINT64),
            _SIZE_T,
            ctypes.POINTER(_SIZE_T),
            _SIZE_T,
            ctypes.POINTER(_UINT32),
        ]
        scorer.restype = ctypes.c_int
        return library

    @property
    def native_available(self) -> bool:
        return self._library is not None

    def scores(self, query: str, documents: Sequence[str]) -> list[int]:
        query_ids = _token_ids(query)
        document_ids = [_token_ids(document) for document in documents]
        if not self._library:
            return [
                len(set(query_ids).intersection(document))
                for document in document_ids
            ]

        flattened: list[int] = []
        offsets = [0]
        for document in document_ids:
            flattened.extend(document)
            offsets.append(len(flattened))

        query_array = (_UINT64 * len(query_ids))(*query_ids)
        document_array = (_UINT64 * len(flattened))(*flattened)
        offset_array = (_SIZE_T * len(offsets))(*offsets)
        output_array = (_UINT32 * len(documents))()
        status = self._library.prajapatt_score_overlap(
            query_array if query_ids else None,
            len(query_ids),
            document_array if flattened else None,
            len(flattened),
            offset_array if documents else None,
            len(documents),
            output_array if documents else None,
        )
        if status != 0:
            raise RuntimeError(
                f"Native C++ memory scorer rejected input (status {status})."
            )
        return list(output_array)
