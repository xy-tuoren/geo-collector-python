"""Fast-Path Playbooks: compile verified Agent takeover traces into 0-token replayable routes.

A Playbook records semantic selectors or bounded SHA256 visual templates alongside
before/after page guards (never unguarded absolute tap coordinates). Playbooks are
staged during Agent takeover, promoted into `<rule_dir>/playbooks.json`
only after full task acceptance, and replayed deterministically by `StepEngine` with
automatic 3-failure demotion and portable team bundle sync.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .actions import controlled
from .goals import prune_route
from .rules import (
    FAILURE_LIMIT,
    VERSION_HISTORY,
    _recipe_template_files,
    _recipe_uses_template,
    rule_eligible,
    validate_recipe,
)
from .storage import file_lock, read_json, write_json


PLAYBOOK_SCHEMA_VERSION = 1


def _playbook_key(package: str, step: str) -> str:
    return f"{package}:{step}"


def _playbook_signature(entry: str | None, activity: str, route: list[dict], screen_size: list[int]) -> str:
    payload = {
        "entry": entry or "",
        "activity": activity or "",
        "route": route,
        "screen_size": list(screen_size) if _recipe_uses_template({"route": route}) else [],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compile_playbook(
    package: str,
    step: str,
    route: list[dict],
    context: dict,
    *,
    entry: str | None = None,
    source: str = "agent_session",
    intents: list[str] | None = None,
    media_masks: list[list[int]] | None = None,
) -> dict:
    """Compile a verified exploration trace into a guard-checked Fast-Path Playbook.

    Irreversible/controlled steps (such as `.send`) are never compiled into
    multi-hop playbooks; they remain protected by the send lock and single-target rules.
    """
    if not package or not step:
        raise ValueError("Playbook 必须绑定应用包名与目标步骤")
    if controlled(step) or step.endswith(".send"):
        raise ValueError("发送或不可逆步骤不能编译为自动回放 Playbook")
    if not isinstance(route, list) or not route:
        raise ValueError("Playbook 至少需要 1 个已验证动作")
    clean_hops: list[dict] = []
    step_intents: list[str] = []
    for idx, hop in enumerate(route):
        if not isinstance(hop, dict) or not {"action", "before", "after"} <= set(hop):
            raise ValueError("Playbook 动作缺少 action/before/after 证据")
        clean_hops.append({"action": hop["action"], "before": hop["before"], "after": hop["after"]})
        raw_intent = (intents[idx] if intents and idx < len(intents) else hop.get("intent")) or ""
        step_intents.append(str(raw_intent)[:120])
    pruned = prune_route(clean_hops)
    if not pruned:
        raise ValueError("剪枝后的 Playbook 为空，未生成可复用路径")
    validate_recipe({"route": pruned})
    activity = str(context.get("activity") or "")
    screen_size = [int(v) for v in (context.get("logical_size") or [])]
    version = str(context.get("version") or "")
    pb_id = _playbook_signature(entry, activity, pruned, screen_size)
    compiled_steps = []
    for hop in pruned:
        intent = ""
        for orig, orig_intent in zip(clean_hops, step_intents):
            if orig["action"] == hop["action"] and orig["before"] == hop["before"]:
                intent = orig_intent
                break
        compiled_steps.append({
            "action": hop["action"],
            "before": hop["before"],
            "after": hop["after"],
            **({"intent": intent} if intent else {}),
        })
    now = time.time()
    return {
        "id": pb_id,
        "package": package,
        "step": step,
        **({"entry": entry} if entry else {}),
        "activity": activity,
        "app_version": version,
        "verified_versions": [version] if version else [],
        "screen_size": screen_size,
        "source": str(source or "agent_session"),
        "active": True,
        "steps": compiled_steps,
        "recipe": {"route": pruned},
        **({"media_masks": [list(map(int, box)) for box in media_masks]} if media_masks else {}),
        "successes": 0,
        "failures": 0,
        "blocked_versions": [],
        "created_at": now,
        "verified_at": now,
        "last_success_at": 0.0,
    }


def validate_playbook_entry(item: dict) -> dict:
    """Validate a stored or imported Playbook record strictly before loading or merging."""
    if not isinstance(item, dict):
        raise ValueError("Playbook 条目必须是对象")
    package = str(item.get("package") or "")
    step = str(item.get("step") or "")
    if not package or not step:
        raise ValueError("Playbook 缺少 package 或 step")
    if controlled(step) or step.endswith(".send"):
        raise ValueError(f"禁止导入或保存发送类 Playbook：{step}")
    steps = item.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        raise ValueError(f"Playbook 步骤数量无效：{step}")
    route = []
    for hop in steps:
        if not isinstance(hop, dict) or not {"action", "before", "after"} <= set(hop):
            raise ValueError(f"Playbook 缺少动作或前后页面守卫：{step}")
        route.append({"action": hop["action"], "before": hop["before"], "after": hop["after"]})
    validate_recipe({"route": route})
    screen_size = item.get("screen_size") or []
    if screen_size and (not isinstance(screen_size, list) or len(screen_size) != 2
                        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in screen_size)):
        raise ValueError(f"Playbook 屏幕尺寸无效：{step}")
    for field in ("verified_versions", "blocked_versions"):
        vals = item.get(field, [])
        if not isinstance(vals, list) or any(not isinstance(v, str) for v in vals):
            raise ValueError(f"Playbook 版本字段无效：{step}")
    return {**item, "recipe": {"route": route}}


def playbook_template_files(playbook: dict) -> set[str]:
    return _recipe_template_files(playbook.get("recipe") or {"route": playbook.get("steps") or []})


class PlaybookStore:
    """Thread/process-safe local Fast-Path Playbook store (`<rule_dir>/playbooks.json`)."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.file = self.root / "playbooks.json"
        self.assets = self.root / "templates"
        self._lock = self.root / ".playbooks.lock"

    def all(self) -> dict:
        if not self.file.exists():
            return {"version": PLAYBOOK_SCHEMA_VERSION, "playbooks": {}}
        data = read_json(self.file)
        if not isinstance(data, dict) or not isinstance(data.get("playbooks"), dict):
            return {"version": PLAYBOOK_SCHEMA_VERSION, "playbooks": {}}
        return data

    def _ratio_diff(self, pb: dict, observation) -> float:
        if observation is None:
            return 0.0
        size = pb.get("screen_size") or observation.logical_size
        if len(size) != 2 or not all(size):
            return 0.0
        return abs((size[0] / size[1]) / (observation.logical_size[0] / observation.logical_size[1]) - 1.0)

    def candidates(self, package: str, step: str, observation=None, *, entry: str | None = None, catalog=None) -> list[dict]:
        """Return compatible active Playbooks ranked by verified version, aspect ratio, and recency."""
        data = catalog if catalog is not None else self.all()
        bucket = data.get("playbooks", {}).get(_playbook_key(package, step), [])
        if not isinstance(bucket, list) or not bucket:
            return []
        version = observation.version if observation is not None else None
        from .platforms import PACKAGES
        siblings = [name for name, pkg in PACKAGES.items() if pkg == package]

        def compatible(pb: dict) -> bool:
            if not rule_eligible(pb, version):
                return False
            if entry and pb.get("entry") and entry != pb["entry"]:
                return False
            if entry and not pb.get("entry") and len(siblings) > 1 and not step.startswith(entry + "."):
                return False
            if observation is None:
                return True
            if pb.get("activity") and pb.get("activity") != observation.activity:
                return False
            recipe = pb.get("recipe") or {"route": [{"action": s["action"], "before": s["before"], "after": s["after"]} for s in pb.get("steps", [])]}
            tol = 0.02 if _recipe_uses_template(recipe) else 0.15
            return self._ratio_diff(pb, observation) <= tol

        def rank(pb: dict):
            known = version is not None and (pb.get("app_version") == version or version in pb.get("verified_versions", []))
            exact_ratio = self._ratio_diff(pb, observation) <= 0.02
            return (
                0 if known else 1,
                0 if exact_ratio else 1,
                int(pb.get("failures", 0)),
                -(float(pb.get("last_success_at") or pb.get("verified_at") or 0.0)),
            )

        matched = []
        for pb in bucket:
            try:
                normalized = validate_playbook_entry(pb)
            except ValueError:
                continue
            if compatible(normalized):
                matched.append(normalized)
        return sorted(matched, key=rank)

    def promote(
        self,
        package: str,
        step: str,
        route: list[dict],
        context: dict,
        *,
        entry: str | None = None,
        source: str = "agent_session",
        intents: list[str] | None = None,
        media_masks: list[list[int]] | None = None,
        adoption_id: str | None = None,
    ) -> dict:
        """Promote a verified trace into `playbooks.json` idempotently."""
        compiled = compile_playbook(
            package,
            step,
            route,
            context,
            entry=entry,
            source=source,
            intents=intents,
            media_masks=media_masks,
        )
        if adoption_id:
            compiled["adoption_id"] = adoption_id
        key = _playbook_key(package, step)
        with file_lock(self._lock):
            data = self.all()
            bucket = data.setdefault("playbooks", {}).setdefault(key, [])
            if adoption_id and any(item.get("adoption_id") == adoption_id for item in bucket):
                return next(item for item in bucket if item.get("adoption_id") == adoption_id)
            existing = next((item for item in bucket if item.get("id") == compiled["id"]), None)
            if existing is not None:
                versions = list(dict.fromkeys([*existing.get("verified_versions", []), *compiled.get("verified_versions", [])]))
                existing.update(
                    active=True,
                    failures=0,
                    verified_at=time.time(),
                    verified_versions=versions[-VERSION_HISTORY:],
                    steps=compiled["steps"],
                    recipe=compiled["recipe"],
                    source=compiled["source"],
                )
                if compiled.get("media_masks"):
                    existing["media_masks"] = compiled["media_masks"]
                if adoption_id:
                    existing["adoption_id"] = adoption_id
                existing.pop("invalidated_version", None)
                saved = existing
            else:
                compiled["revision"] = max((int(item.get("revision", 0)) for item in bucket), default=0) + 1
                bucket.insert(0, compiled)
                saved = compiled
            write_json(self.file, data)
            return saved

    def record_success(
        self,
        package: str,
        step: str,
        playbook_id: str,
        observation,
        *,
        adoption_id: str | None = None,
    ) -> None:
        key = _playbook_key(package, step)
        version = getattr(observation, "version", "") or ""
        with file_lock(self._lock):
            data = self.all()
            bucket = data.get("playbooks", {}).get(key, [])
            changed = False
            for item in bucket:
                if item.get("id") != playbook_id:
                    continue
                if not rule_eligible(item, version or None):
                    continue
                if adoption_id:
                    receipts = item.setdefault("success_receipts", [])
                    if adoption_id in receipts:
                        continue
                    receipts.append(adoption_id)
                versions = [v for v in item.get("verified_versions", [item.get("app_version")]) if v and v != version]
                if version:
                    item.get("version_failures", {}).pop(version, None)
                    versions.append(version)
                if prev := item.pop("invalidated_version", None):
                    item["blocked_versions"] = sorted({prev, *item.get("blocked_versions", [])})
                item.update(
                    active=True,
                    failures=0,
                    successes=int(item.get("successes", 0)) + 1,
                    last_success_at=time.time(),
                    verified_versions=versions[-VERSION_HISTORY:],
                )
                changed = True
            if changed:
                write_json(self.file, data)

    def invalidate(
        self,
        package: str,
        step: str,
        reason: str,
        playbook_id: str | None = None,
        version: str | None = None,
        *,
        immediate: bool = False,
    ) -> None:
        """Record a replay failure; automatically demote/disable after FAILURE_LIMIT (3) failures."""
        key = _playbook_key(package, step)
        with file_lock(self._lock):
            data = self.all()
            bucket = data.get("playbooks", {}).get(key, [])
            changed = False
            for item in bucket:
                if playbook_id is not None and item.get("id") != playbook_id:
                    continue
                failures = int(item.get("failures", 0)) + 1
                if version:
                    counts = item.setdefault("version_failures", {})
                    failures = counts[version] = int(counts.get(version, 0)) + 1
                item.update(failures=failures, last_failure_at=time.time(), last_error=reason)
                if immediate or failures >= FAILURE_LIMIT:
                    item.update(active=False, invalidated_at=time.time(), reason=reason)
                    if version:
                        prev = item.get("invalidated_version")
                        item["blocked_versions"] = sorted(
                            {version, *item.get("blocked_versions", [])} | ({prev} if prev else set())
                        )
                        item["invalidated_version"] = version
                    else:
                        item.pop("invalidated_version", None)
                changed = True
            if changed:
                write_json(self.file, data)

    def health(self) -> list[dict]:
        rows = []
        for key, bucket in self.all().get("playbooks", {}).items():
            for item in bucket:
                rows.append({
                    "id": item.get("id"),
                    "step": key,
                    "revision": item.get("revision", 1),
                    "active": bool(item.get("active")),
                    **({"entry": item["entry"]} if item.get("entry") else {}),
                    "source": item.get("source"),
                    "steps": len(item.get("steps") or []),
                    "app_version": item.get("app_version"),
                    "verified_versions": item.get("verified_versions", []),
                    "activity": item.get("activity"),
                    "successes": int(item.get("successes", 0)),
                    "failures": int(item.get("failures", 0)),
                    "last_error": item.get("last_error") or item.get("reason"),
                    "invalidated_version": item.get("invalidated_version"),
                })
        return rows

    def export_entries(self, *, packages: set[str] | None = None) -> tuple[list[dict], dict[str, bytes]]:
        """Return portable active playbooks + referenced template bytes for bundle export."""
        with file_lock(self._lock):
            data = self.all()
            exported: list[dict] = []
            templates: dict[str, bytes] = {}
            for key, bucket in data.get("playbooks", {}).items():
                pkg = key.split(":", 1)[0]
                if packages and pkg not in packages:
                    continue
                for item in bucket:
                    if not item.get("active"):
                        continue
                    try:
                        validated = validate_playbook_entry(item)
                    except ValueError:
                        continue
                    needed = playbook_template_files(validated)
                    missing = False
                    staged: dict[str, bytes] = {}
                    for fname in needed:
                        if Path(fname).name != fname:
                            missing = True
                            break
                        asset_path = (self.assets / fname).resolve()
                        if not asset_path.is_relative_to(self.assets) or not asset_path.is_file():
                            missing = True
                            break
                        staged[fname] = asset_path.read_bytes()
                    if missing:
                        continue
                    templates.update(staged)
                    versions = [v for v in validated.get("verified_versions", [validated.get("app_version")]) if v]
                    exported.append({
                        "id": validated.get("id"),
                        "package": validated["package"],
                        "step": validated["step"],
                        **({"entry": validated["entry"]} if validated.get("entry") else {}),
                        "activity": validated.get("activity", ""),
                        "app_version": validated.get("app_version", ""),
                        "verified_versions": versions[-VERSION_HISTORY:],
                        "blocked_versions": list(validated.get("blocked_versions", [])),
                        "screen_size": list(validated.get("screen_size") or []),
                        "source": validated.get("source", "bundle"),
                        "steps": validated["steps"],
                        **({"media_masks": validated["media_masks"]} if validated.get("media_masks") else {}),
                    })
            return exported, templates

    def merge_entries(self, incoming: list[dict], *, replace: bool = False) -> dict:
        """Validate and merge imported Playbook records without losing local counters."""
        validated_list = [validate_playbook_entry(item) for item in incoming]
        added = merged = replaced = 0
        now = time.time()
        with file_lock(self._lock):
            data = self.all()
            playbooks = data.setdefault("playbooks", {})
            for item in validated_list:
                key = _playbook_key(item["package"], item["step"])
                bucket = playbooks.setdefault(key, [])
                pb_id = item.get("id") or _playbook_signature(
                    item.get("entry"), item.get("activity", ""), item["recipe"]["route"], item.get("screen_size") or []
                )
                versions = [v for v in (item.get("verified_versions") or [item.get("app_version")]) if v]
                existing = next((row for row in bucket if row.get("id") == pb_id), None)
                if existing is not None:
                    combined = list(dict.fromkeys([*existing.get("verified_versions", []), *versions]))
                    existing["verified_versions"] = combined[-VERSION_HISTORY:]
                    existing["blocked_versions"] = sorted(
                        set(existing.get("blocked_versions", [])) | set(item.get("blocked_versions", []))
                    )
                    existing["active"] = True
                    if replace:
                        existing["steps"] = item["steps"]
                        existing["recipe"] = item["recipe"]
                        replaced += 1
                    else:
                        merged += 1
                    continue
                fresh = {
                    "id": pb_id,
                    "revision": max((int(r.get("revision", 0)) for r in bucket), default=0) + 1,
                    "package": item["package"],
                    "step": item["step"],
                    **({"entry": item["entry"]} if item.get("entry") else {}),
                    "activity": item.get("activity", ""),
                    "app_version": item.get("app_version", ""),
                    "verified_versions": versions[-VERSION_HISTORY:],
                    "blocked_versions": list(item.get("blocked_versions", [])),
                    "screen_size": list(item.get("screen_size") or []),
                    "source": item.get("source", "bundle"),
                    "active": True,
                    "steps": item["steps"],
                    "recipe": item["recipe"],
                    **({"media_masks": item["media_masks"]} if item.get("media_masks") else {}),
                    "successes": 0,
                    "failures": 0,
                    "created_at": now,
                    "verified_at": now,
                    "last_success_at": 0.0,
                }
                if replace:
                    bucket.insert(0, fresh)
                else:
                    bucket.append(fresh)
                added += 1
            if validated_list:
                write_json(self.file, data)
        return {"playbooks_added": added, "playbooks_merged": merged, "playbooks_replaced": replaced}
