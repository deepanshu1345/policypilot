"""Who may read what (contract C-2), and which groups a demo user has (C-3).

The ACL is a separate file rather than front matter on purpose: permissions are
reviewed as a set. Having them in one place means a reviewer can see every
restricted document at once, instead of opening forty files to find out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

PUBLIC = "all"


class AclError(ValueError):
    pass


def _clean_groups(value: object, where: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise AclError(f"{where}: groups must be a non-empty list")

    groups: list[str] = []
    for group in value:
        name = str(group).strip().lower()
        if not name:
            raise AclError(f"{where}: empty group name")
        if "," in name or " " in name:
            raise AclError(f"{where}: group {group!r} may not contain a comma or a space")
        if name not in groups:
            groups.append(name)
    return groups


@dataclass
class AccessControl:
    default_groups: list[str]
    by_path: dict[str, list[str]]

    def groups_for(self, path: str) -> list[str]:
        return self.by_path.get(path, self.default_groups)

    @property
    def restricted_paths(self) -> list[str]:
        return sorted(path for path, groups in self.by_path.items() if PUBLIC not in groups)

    def is_restricted(self, path: str) -> bool:
        return PUBLIC not in self.groups_for(path)


def load_acl(file: Path) -> AccessControl:
    if not file.exists():
        log.warning("no ACL file at %s; every document will be readable by %r", file, PUBLIC)
        return AccessControl(default_groups=[PUBLIC], by_path={})

    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise AclError(f"{file}: expected a mapping")

    defaults = data.get("defaults") or {}
    default_groups = _clean_groups(defaults.get("groups", [PUBLIC]), f"{file}: defaults")

    documents = data.get("documents") or {}
    if not isinstance(documents, dict):
        raise AclError(f"{file}: 'documents' must be a mapping of path to groups")

    by_path = {
        str(path).strip(): _clean_groups(groups, f"{file}: {path}")
        for path, groups in documents.items()
    }
    return AccessControl(default_groups=default_groups, by_path=by_path)


def load_users(file: Path) -> dict[str, list[str]]:
    """Demo identities. This is not authentication and the README says so."""
    if not file.exists():
        log.warning("no users file at %s; every caller gets %r only", file, PUBLIC)
        return {}

    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    users = data.get("users") if isinstance(data, dict) else None
    if not isinstance(users, dict):
        raise AclError(f"{file}: expected 'users' to be a mapping of name to groups")

    resolved = {
        str(name).strip().lower(): _clean_groups(groups, f"{file}: {name}")
        for name, groups in users.items()
    }
    for name, groups in resolved.items():
        if PUBLIC not in groups:
            raise AclError(f"{file}: user {name!r} is missing the {PUBLIC!r} group")
    return resolved
