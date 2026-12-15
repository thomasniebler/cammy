"""Persistent store of enrolled face identities (one JSON file per identity).

Lives in ``common`` because both the face pipeline and the face process proxy
(which only reads it) use it; neither module may import the other.

CODEMAP:
- IdentityStore: save/delete/get/list identities in ~/.config/cammy/identities
  (``reload()`` re-reads the files, for a reader whose files are written by another process)
"""

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logging import setup_logger
from .types import is_valid_identity_name

logger = setup_logger(__name__)


class IdentityStore:
    """Store for identity face embeddings."""

    def __init__(self, storage_dir: Optional[Path] = None):
        """Initialize identity store.

        Args:
            storage_dir: Directory for storing identity data
        """
        self._storage_dir = storage_dir or (
            Path.home() / ".config" / "cammy" / "identities"
        )
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._identities: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._load_all()

    def _load_all(self) -> None:
        """Load all identities from storage."""
        for identity_file in self._storage_dir.glob("*.json"):
            try:
                with open(identity_file, "r") as f:
                    data = json.load(f)
                    name = identity_file.stem
                    self._identities[name] = data
                    logger.info(f"Loaded identity: {name}")
            except Exception as e:
                logger.warning(f"Failed to load {identity_file}: {e}")

    def reload(self) -> None:
        """Replace the cached identities with what is on disk now.

        For a store whose files are written by another process: identities that were
        deleted there disappear here too (``_load_all`` alone only adds and overwrites).
        """
        with self._lock:
            self._identities = {}
            self._load_all()

    def _load_identity(self, name: str) -> Optional[Dict[str, Any]]:
        """Load a single identity."""
        identity_file = self._storage_dir / f"{name}.json"
        if not identity_file.exists():
            return None

        try:
            with open(identity_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load identity {name}: {e}")
            return None

    def save_identity(self, name: str, data: Dict[str, Any]) -> bool:
        """Save an identity.

        Args:
            name: Identity name
            data: Identity data with embeddings

        Returns:
            True if successful
        """
        if not is_valid_identity_name(name):
            logger.error(f"Rejected invalid identity name: {name!r}")
            return False
        with self._lock:
            try:
                identity_file = self._storage_dir / f"{name}.json"
                with open(identity_file, "w") as f:
                    json.dump(data, f, indent=2)
                self._identities[name] = data
                logger.info(f"Saved identity: {name}")
                return True
            except Exception as e:
                logger.error(f"Failed to save identity {name}: {e}")
                return False

    def delete_identity(self, name: str) -> bool:
        """Delete an identity.

        Args:
            name: Identity name

        Returns:
            True if successful
        """
        if not is_valid_identity_name(name):
            return False
        with self._lock:
            identity_file = self._storage_dir / f"{name}.json"
            try:
                if identity_file.exists():
                    identity_file.unlink()
                self._identities.pop(name, None)
                logger.info(f"Deleted identity: {name}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete identity {name}: {e}")
                return False

    def get_identity(self, name: str) -> Optional[Dict[str, Any]]:
        """Get an identity."""
        with self._lock:
            return self._identities.get(name)

    def get_all_identities(self) -> Dict[str, Dict[str, Any]]:
        """Get all identities."""
        with self._lock:
            return self._identities.copy()

    def list_identities(self) -> List[str]:
        """List all identity names."""
        with self._lock:
            return list(self._identities.keys())

    @property
    def storage_dir(self) -> Path:
        """Get storage directory."""
        return self._storage_dir
