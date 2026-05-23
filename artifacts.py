"""Content-addressable artifact store.

Memory holds only the handle ("art:<prefix>"). Raw bytes live here, parallel
to memory. Decision only sees bytes when Perception explicitly attaches them
to a goal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from schemas import Artifact

STATE_DIR = Path(__file__).parent / "state"
ARTIFACTS_DIR = STATE_DIR / "artifacts"


class ArtifactStore:
    def __init__(self, root: Path = ARTIFACTS_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, art_id: str) -> tuple[Path, Path]:
        prefix = art_id.removeprefix("art:")
        return self.root / f"{prefix}.bin", self.root / f"{prefix}.json"

    def put(self, blob: bytes, *, content_type: str, source: str, descriptor: str) -> str:
        digest = hashlib.sha256(blob).hexdigest()[:16]
        art_id = f"art:{digest}"
        bin_path, meta_path = self._paths(art_id)
        if not bin_path.exists():
            bin_path.write_bytes(blob)
        meta = Artifact(
            id=art_id,
            content_type=content_type,
            size_bytes=len(blob),
            source=source,
            descriptor=descriptor,
        )
        meta_path.write_text(meta.model_dump_json(indent=2))
        return art_id

    def get_bytes(self, art_id: str) -> bytes:
        bin_path, _ = self._paths(art_id)
        return bin_path.read_bytes()

    def get_meta(self, art_id: str) -> Artifact:
        _, meta_path = self._paths(art_id)
        return Artifact.model_validate_json(meta_path.read_text())

    def exists(self, art_id: str) -> bool:
        bin_path, _ = self._paths(art_id)
        return bin_path.exists()


artifacts = ArtifactStore()
