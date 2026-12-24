"""T0 Declarative Model Family Registry loader (pure Python stdlib)."""

from __future__ import annotations

import functools
import json
import pathlib
from typing import Any

_REGISTRY_PATH = pathlib.Path(__file__).with_name("registry.json")


@functools.lru_cache(maxsize=1)
def load_registry() -> dict[str, Any]:
    """Load the declarative T0 model family registry JSON once."""
    with _REGISTRY_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def list_families() -> list[str]:
    """Return sorted canonical family names defined in registry.json."""
    return sorted(load_registry()["families"].keys())


def resolve_family_name(model_type: str) -> str:
    """Resolve a Hugging Face model_type or alias to a canonical family key."""
    reg = load_registry()
    key = model_type.lower().strip()
    if key in reg["families"]:
        return key
    alias = reg.get("aliases", {}).get(key)
    if alias and alias in reg["families"]:
        return alias
    raise KeyError(
        f"Unsupported model_type {model_type!r}. Supported families: {', '.join(list_families())}"
    )


def get_family_spec(model_type: str) -> dict[str, Any]:
    """Return a shallow copy of the declarative family spec for ``model_type``."""
    canonical = resolve_family_name(model_type)
    spec = dict(load_registry()["families"][canonical])
    spec["canonical_family"] = canonical
    return spec
