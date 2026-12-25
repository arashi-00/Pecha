"""Forward-only schema migrations (ADR-022, §5.13).

Schema 2 is additive: it introduces ``artifacts``, ``graphs``, ``inference_runs``,
``workflows``, ``workflow_runs``, ``model_refs`` and facial indexes alongside the
1.0 keys. A plain 1.0 project therefore stays readable and writable as version 1;
it is upgraded only when Phase 2 content is actually added, or when the user
explicitly asks for the upgrade. Pecha 1.0 refuses version 2 with an upgrade
message because its own ``SUPPORTED_VERSION`` is 1.
"""

from __future__ import annotations

from typing import Any, Callable

from pecha.domain.errors import DataIntegrityError

Migration = Callable[[dict[str, Any]], dict[str, Any]]

_V2_ARRAYS = {
    "artifacts": list,
    "graphs": list,
    "inference_runs": list,
    "workflows": list,
    "workflow_runs": list,
    "model_refs": list,
    "faces": list,
    "landmarks": list,
    "segmentations": list,
    "measurements": list,
    "reviews": list,
    "exports": list,
}


def migrate_v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Return a schema-2 copy of a 1.0 manifest with empty additive indexes."""
    upgraded = dict(data)
    for key, factory in _V2_ARRAYS.items():
        upgraded.setdefault(key, factory())
    upgraded.setdefault("facial_settings", {})
    upgraded["schema_version"] = 2
    return upgraded


MIGRATIONS: dict[int, Migration] = {1: migrate_v1_to_v2}
SUPPORTED_VERSION = 2

# A 1.0 manifest remains valid in place: migrating every project on open would
# violate the additivity promise and change the on-disk version behind the
# user's back. ``upgrade_manifest`` is the explicit path used when v2 content is
# committed or when the user chooses "Upgrade project".
AUTO_MIGRATE_ON_LOAD = False


def migrate_manifest(
    data: dict[str, Any], *, force: bool = False
) -> tuple[dict[str, Any], bool]:
    """Migrate a manifest to the supported version. Returns ``(data, changed)``.

    With ``force=False`` (the default) a project that is already at a supported
    version is returned unchanged. With ``force=True`` every registered step is
    applied, which is how the project is upgraded to schema 2.
    """
    version = int(data.get("schema_version", 1))
    if version > SUPPORTED_VERSION:
        raise DataIntegrityError(
            f"Project schema version {version} is newer than supported version "
            f"{SUPPORTED_VERSION}; please upgrade Pecha"
        )
    if version == SUPPORTED_VERSION and not force:
        return data, False
    if not force and not AUTO_MIGRATE_ON_LOAD:
        return data, False
    changed = False
    while version < SUPPORTED_VERSION:
        migration = MIGRATIONS.get(version)
        if migration is None:
            raise DataIntegrityError(f"No migration path from schema version {version}")
        data = migration(data)
        version += 1
        data["schema_version"] = version
        changed = True
    return data, changed


def upgrade_manifest(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Explicitly upgrade a manifest to the current schema version."""
    return migrate_manifest(data, force=True)
