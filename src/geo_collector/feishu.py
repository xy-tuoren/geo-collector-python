"""Feishu Bitable (飞书多维表格) bidirectional sync for geo-collector.

Supports both:
1. The recommended longitudinal dual-table schema:
   - `GEO问题库` (question bank: 产品 / 品牌词 / 通用名 / 问题类型 / 提问 / 监测状态 / 运营备注)
   - `GEO采集监测流水` (1 row per question × platform × round, linked via `关联问题`, infinite rounds, plus per-comparison `是否上传至品牌中心` / `是否已上月报`)
2. Legacy wide-table compatibility (e.g. `小荷AI效果测试` with `上线前` + `上线后1..30` columns),
   auto-detected from the target table's live field schema.

Uses only the Python standard library and never prints raw secrets.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen
import uuid

from .extract import extract_run, normalize_question
from .evaluation import Outbox
from .storage import read_json


DEFAULT_CONFIG_PATH = Path(".geo-collector") / "feishu.json"
DEFAULT_BASE_API = "https://base-api.feishu.cn"
DEFAULT_OPEN_API = "https://open.feishu.cn"
SHANGHAI_TZ = timezone(timedelta(hours=8))

DEFAULT_ENTRY_TO_PLATFORM: dict[str, str] = {
    "xiaohe": "小荷AI医生APP",
    "douyin": "抖音搜索框（小荷AI小程序）",
    "toutiao": "头条搜索框（小荷AI小程序）",
    "doubao": "豆包",
    "douyin-direct": "抖音小荷小程序",
    "qianwen": "千问",
    "kimi": "Kimi",
    "yuanbao": "腾讯元宝",
    "wenxin": "文心APP",
    "baidu-wenxin": "百度文心助手",
    "baidu-health": "百度健康（文心健康管家）",
}

PLATFORM_ALIASES: dict[str, str] = {
    "小荷ai医生app": "xiaohe",
    "小荷app": "xiaohe",
    "小荷": "xiaohe",
    "抖音搜索框（小荷ai小程序）": "douyin",
    "抖音搜索框(小荷ai小程序)": "douyin",
    "抖音搜索": "douyin",
    "头条搜索框（小荷ai小程序）": "toutiao",
    "头条搜索框(小荷ai小程序)": "toutiao",
    "头条搜索": "toutiao",
    "豆包": "doubao",
    "豆包app": "doubao",
    "抖音小荷小程序": "douyin-direct",
    "抖音小程序": "douyin-direct",
    "千问": "qianwen",
    "通义千问": "qianwen",
    "kimi": "kimi",
    "腾讯元宝": "yuanbao",
    "腾讯元宝app": "yuanbao",
    "元宝": "yuanbao",
    "yuanbao": "yuanbao",
    "文心app": "wenxin",
    "文心": "wenxin",
    "文心一言app": "wenxin",
    "文小言": "wenxin",
    "文小言app": "wenxin",
    "wenxin": "wenxin",
    "百度文心助手": "baidu-wenxin",
    "文心助手": "baidu-wenxin",
    "百度文心": "baidu-wenxin",
    "百度健康（文心健康管家）": "baidu-health",
    "百度健康(文心健康管家)": "baidu-health",
    "文心健康管家": "baidu-health",
    "百度健康": "baidu-health",
}

QUESTION_TYPE_ALIASES: dict[str, str] = {
    "吃什么药/用药推荐类": "吃什么药/用药推荐",
    "病因/诱因/判断类": "病因/诱因/判断",
    "疾病亚类/细分场景": "疾病亚型/细分场景",
    "药品类别/成分类": "药品类别/成分",
    "用法用量/见效/疗程类": "用法用量/见效/疗程",
}

_NORM_KEY_RE = re.compile(r"[\s（）()\[\]【】·・]+")
_BATCH_DATE_RE = re.compile(r"batch_(\d{4})(\d{2})(\d{2})-")
_DOSAGE_SUFFIX_RE = re.compile(
    r"(?:口服溶液|口服液|分散片|缓释片|肠溶片|咀嚼片|滴丸|颗粒|胶囊|片|散|软膏|乳膏|凝胶|栓|喷雾剂|气雾剂|混悬液|糖浆|丸|膏)$"
)
_PAREN_TAIL_RE = re.compile(r"[（(][^）)]{1,12}[）)]\s*$")
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;/；\n]+")


def _norm_key(value: str) -> str:
    return _NORM_KEY_RE.sub("", normalize_question(value)).casefold()


def make_log_unique_key(
    product: str,
    question: str,
    platform: str,
    stage: str,
    round_num: int,
) -> str:
    """Return a compact deterministic short-hash unique key: R{round}-{sha256[:12]}."""
    canonical = json.dumps(
        [_norm_key(product), _norm_key(question), _norm_key(platform), str(stage or "").strip(), int(round_num)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"R{int(round_num)}-{digest}"


def make_log_title(
    product: str,
    question: str,
    platform: str,
    round_num: int,
) -> str:
    """Human-readable unique primary title (`提问 · 平台 · R轮次 · 产品`) for frozen col 1 & Lookup matching."""
    short_plat = (
        str(platform or "")
        .replace("（小荷AI小程序）", "")
        .replace("(小荷AI小程序)", "")
        .replace("（文心健康管家）", "")
        .replace("(文心健康管家)", "")
        .strip()
    )
    parts = [normalize_question(question)]
    if short_plat:
        parts.append(short_plat)
    parts.append(f"R{int(round_num)}")
    if str(product or "").strip():
        parts.append(str(product).strip())
    return " · ".join(p for p in parts if p)


def canonicalize_question_type(raw: str, allowed_options: list[str] | None = None) -> str:
    cleaned = normalize_question(raw)
    if not cleaned:
        return ""
    if allowed_options and cleaned in allowed_options:
        return cleaned
    mapped = QUESTION_TYPE_ALIASES.get(cleaned, cleaned)
    if allowed_options:
        if mapped in allowed_options:
            return mapped
        norm_mapped = _norm_key(mapped)
        for opt in allowed_options:
            if _norm_key(opt) == norm_mapped:
                return opt
    return mapped


def mask_token(token: str) -> str:
    raw = str(token or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "***"
    return f"{raw[:6]}...{raw[-2:]}"


def parse_bitable_url(url: str) -> dict[str, str]:
    """Extract app_token, table_id, and view_id from a Feishu Bitable URL."""
    parsed = urlparse(str(url or "").strip())
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"无效的飞书多维表格链接：{url}")
    match = re.search(r"/base/([A-Za-z0-9]+)", parsed.path)
    if not match:
        raise ValueError(f"链接中未找到多维表格 app_token（/base/<token>）：{url}")
    query = parse_qs(parsed.query)
    result = {"app_token": match.group(1)}
    if query.get("table"):
        result["table_id"] = query["table"][0]
    if query.get("view"):
        result["view_id"] = query["view"][0]
    return result


def resolve_config_path(config_path: Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path).expanduser().resolve()
    env_path = os.environ.get("GEO_FEISHU_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_CONFIG_PATH.resolve()


def load_feishu_config(
    config_path: Path | None = None,
    *,
    url: str | None = None,
    app_token: str | None = None,
    table_id: str | None = None,
    view_id: str | None = None,
    question_table_id: str | None = None,
    token: str | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    path = resolve_config_path(config_path)
    data: dict[str, Any] = {}
    if path.is_file():
        loaded = read_json(path)
        if isinstance(loaded, dict):
            data.update(loaded)

    if os.environ.get("FEISHU_APP_TOKEN"):
        data["app_token"] = os.environ["FEISHU_APP_TOKEN"].strip()
    if os.environ.get("FEISHU_TABLE_ID"):
        data["default_table_id"] = os.environ["FEISHU_TABLE_ID"].strip()
    if os.environ.get("FEISHU_QUESTION_TABLE_ID"):
        data["question_table_id"] = os.environ["FEISHU_QUESTION_TABLE_ID"].strip()
    if os.environ.get("FEISHU_LOG_TABLE_ID"):
        data["log_table_id"] = os.environ["FEISHU_LOG_TABLE_ID"].strip()
    if os.environ.get("FEISHU_VIEW_ID"):
        data["default_view_id"] = os.environ["FEISHU_VIEW_ID"].strip()
    if os.environ.get("FEISHU_PERSONAL_BASE_TOKEN"):
        data["personal_base_token"] = os.environ["FEISHU_PERSONAL_BASE_TOKEN"].strip()
    if os.environ.get("FEISHU_APP_ID"):
        data["app_id"] = os.environ["FEISHU_APP_ID"].strip()
    if os.environ.get("FEISHU_APP_SECRET"):
        data["app_secret"] = os.environ["FEISHU_APP_SECRET"].strip()
    if os.environ.get("FEISHU_API_BASE"):
        data["api_base"] = os.environ["FEISHU_API_BASE"].strip()

    saved_table_id = str(data.get("default_table_id") or "")
    if url:
        parsed = parse_bitable_url(url)
        data["app_token"] = parsed["app_token"]
        if parsed.get("table_id"):
            if parsed["table_id"] != saved_table_id and not parsed.get("view_id"):
                data["default_view_id"] = ""
            data["default_table_id"] = parsed["table_id"]
        if parsed.get("view_id"):
            data["default_view_id"] = parsed["view_id"]

    if app_token:
        data["app_token"] = app_token.strip()
    if table_id:
        clean_tid = table_id.strip()
        if clean_tid != str(data.get("default_table_id") or "") and view_id is None:
            data["default_view_id"] = ""
        data["default_table_id"] = clean_tid
    if question_table_id:
        data["question_table_id"] = question_table_id.strip()
    if view_id is not None:
        data["default_view_id"] = view_id.strip()
    if token:
        data["personal_base_token"] = token.strip()
    if api_base:
        data["api_base"] = api_base.strip().rstrip("/")

    data.setdefault("api_base", DEFAULT_BASE_API)
    data["_config_path"] = str(path)
    return data


def save_feishu_config(
    config_path: Path | None = None,
    *,
    url: str | None = None,
    app_token: str | None = None,
    table_id: str | None = None,
    view_id: str | None = None,
    question_table_id: str | None = None,
    log_table_id: str | None = None,
    token: str | None = None,
    app_id: str | None = None,
    app_secret: str | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    path = resolve_config_path(config_path)
    existing: dict[str, Any] = {}
    if path.is_file():
        loaded = read_json(path)
        if isinstance(loaded, dict):
            existing.update(loaded)

    if url:
        parsed = parse_bitable_url(url)
        existing["app_token"] = parsed["app_token"]
        if parsed.get("table_id"):
            existing["default_table_id"] = parsed["table_id"]
        if parsed.get("view_id"):
            existing["default_view_id"] = parsed["view_id"]

    if app_token:
        existing["app_token"] = app_token.strip()
    if table_id:
        existing["default_table_id"] = table_id.strip()
    if question_table_id:
        existing["question_table_id"] = question_table_id.strip()
    if log_table_id:
        existing["log_table_id"] = log_table_id.strip()
        existing["default_table_id"] = log_table_id.strip()
    if view_id is not None:
        existing["default_view_id"] = view_id.strip()
    if token:
        existing["personal_base_token"] = token.strip()
    if app_id:
        existing["app_id"] = app_id.strip()
    if app_secret:
        existing["app_secret"] = app_secret.strip()
    if api_base:
        existing["api_base"] = api_base.strip().rstrip("/")
    existing.setdefault("api_base", DEFAULT_BASE_API)
    existing["updated_at"] = datetime.now(timezone.utc).isoformat()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return redact_config(existing, path)


def redact_config(cfg: dict[str, Any], path: Path | str | None = None) -> dict[str, Any]:
    return {
        "config_path": str(path or cfg.get("_config_path") or resolve_config_path()),
        "app_token": cfg.get("app_token", ""),
        "question_table_id": cfg.get("question_table_id", ""),
        "log_table_id": cfg.get("log_table_id", ""),
        "default_table_id": cfg.get("default_table_id") or cfg.get("log_table_id") or cfg.get("source_table_id") or "",
        "default_view_id": cfg.get("default_view_id") or cfg.get("log_view_id") or "",
        "source_table_id": cfg.get("source_table_id", ""),
        "api_base": cfg.get("api_base", DEFAULT_BASE_API),
        "auth_mode": (
            "personal_base_token"
            if cfg.get("personal_base_token")
            else ("tenant_app" if (cfg.get("app_id") and cfg.get("app_secret")) else "unconfigured")
        ),
        "token_configured": bool(cfg.get("personal_base_token")),
        "token_preview": mask_token(cfg.get("personal_base_token", "")),
        "app_id_configured": bool(cfg.get("app_id") and cfg.get("app_secret")),
    }


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    file_name: str,
    file_bytes: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    boundary = f"----GeoCollectorBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for key, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{val}\r\n".encode("utf-8"))
    safe_name = file_name.replace('"', "_")
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


_TRANSIENT_FEISHU_CODES = {2200, 1254290, 1254607, 1255002, 99991400}


class FeishuBitableClient:
    """Thin stdlib HTTP client for Feishu Bitable APIs."""

    def __init__(
        self,
        *,
        app_token: str,
        personal_base_token: str = "",
        app_id: str = "",
        app_secret: str = "",
        api_base: str = DEFAULT_BASE_API,
        timeout: int = 30,
    ) -> None:
        if not app_token:
            raise ValueError("缺少飞书多维表格 app_token，请通过 --url / --app-token 或 geo-collect feishu config 配置")
        self.app_token = app_token
        self.personal_base_token = personal_base_token.strip()
        self.app_id = app_id.strip()
        self.app_secret = app_secret.strip()
        self.timeout = timeout
        if self.personal_base_token:
            self.api_base = (api_base or DEFAULT_BASE_API).rstrip("/")
        else:
            self.api_base = (api_base or DEFAULT_OPEN_API).rstrip("/")
        self._cached_tenant_token: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any], *, timeout: int = 30) -> "FeishuBitableClient":
        return cls(
            app_token=str(cfg.get("app_token") or ""),
            personal_base_token=str(cfg.get("personal_base_token") or ""),
            app_id=str(cfg.get("app_id") or ""),
            app_secret=str(cfg.get("app_secret") or ""),
            api_base=str(cfg.get("api_base") or DEFAULT_BASE_API),
            timeout=timeout,
        )

    def _bearer_token(self) -> str:
        if self.personal_base_token:
            return self.personal_base_token
        if self._cached_tenant_token:
            return self._cached_tenant_token
        if self.app_id and self.app_secret:
            url = f"{DEFAULT_OPEN_API}/open-apis/auth/v3/tenant_access_token/internal"
            payload = json.dumps({"app_id": self.app_id, "app_secret": self.app_secret}).encode("utf-8")
            req = Request(url, data=payload, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
            body = self._urlopen_json(req)
            tok = body.get("tenant_access_token")
            if not tok:
                raise RuntimeError(f"获取飞书 tenant_access_token 失败：{body}")
            self._cached_tenant_token = str(tok)
            return self._cached_tenant_token
        raise ValueError("缺少飞书认证信息（personal_base_token 或 app_id/app_secret）")

    def _urlopen_json(self, req: Request, *, allow_retry: bool = True) -> dict[str, Any]:
        max_attempts = 4 if allow_retry else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                with urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
            except HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if allow_retry and exc.code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                    time.sleep(1.2 * (attempt + 1))
                    last_exc = exc
                    continue
                try:
                    parsed = json.loads(err_body)
                except ValueError:
                    parsed = {"raw": err_body[:400]}
                raise RuntimeError(f"飞书接口请求失败（HTTP {exc.code}）：{parsed}") from exc
            except URLError as exc:
                if allow_retry and attempt < max_attempts - 1:
                    time.sleep(1.2 * (attempt + 1))
                    last_exc = exc
                    continue
                raise RuntimeError(f"飞书接口网络错误：{exc.reason}") from exc
            try:
                data = json.loads(raw)
            except ValueError as exc:
                raise RuntimeError(f"飞书接口返回非 JSON：{raw[:300]}") from exc
            if isinstance(data, dict) and data.get("code", 0) != 0:
                code = data.get("code")
                if allow_retry and code in _TRANSIENT_FEISHU_CODES and attempt < max_attempts - 1:
                    time.sleep(1.5 * (attempt + 1))
                    last_exc = RuntimeError(f"code={code}:{data.get('msg')}")
                    continue
                raise RuntimeError(f"飞书接口返回错误（code={code}）：{data.get('msg') or data}")
            return data
        raise RuntimeError(f"飞书接口重试后仍失败：{last_exc}") from last_exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        base_override: str | None = None,
        allow_retry: bool | None = None,
    ) -> dict[str, Any]:
        root = (base_override or self.api_base).rstrip("/")
        qs = f"?{urlencode({k: v for k, v in (params or {}).items() if v is not None and v != ''})}" if params else ""
        url = f"{root}{path}{qs}"
        headers = {"Authorization": f"Bearer {self._bearer_token()}"}
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = Request(url, data=data, headers=headers, method=method)
        if allow_retry is None:
            is_non_idempotent_create = method.upper() == "POST" and (
                path.endswith("/records") or path.endswith("/records/batch_create") or path.endswith("/fields")
            )
            allow_retry = not is_non_idempotent_create
        return self._urlopen_json(req, allow_retry=allow_retry)

    def list_tables(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token = ""
        while True:
            res = self._request_json(
                "GET",
                f"/open-apis/bitable/v1/apps/{self.app_token}/tables",
                params={"page_size": 100, "page_token": page_token or None},
            )
            data = res.get("data") or {}
            items.extend(data.get("items") or [])
            if not data.get("has_more"):
                break
            page_token = str(data.get("page_token") or "")
        return items

    def list_fields(self, table_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token = ""
        while True:
            res = self._request_json(
                "GET",
                f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/fields",
                params={"page_size": 100, "page_token": page_token or None},
            )
            data = res.get("data") or {}
            items.extend(data.get("items") or [])
            if not data.get("has_more"):
                break
            page_token = str(data.get("page_token") or "")
        return items

    def list_records(
        self,
        table_id: str,
        *,
        view_id: str = "",
        field_names: list[str] | None = None,
        product_filter: str = "",
        page_size: int = 200,
    ) -> list[dict[str, Any]]:
        """List records via /records/search with optional field projection for wide tables."""
        items: list[dict[str, Any]] = []
        page_token = ""
        use_search = bool(field_names or product_filter)
        while True:
            if use_search:
                body: dict[str, Any] = {"automatic_fields": False}
                if view_id:
                    body["view_id"] = view_id
                if field_names:
                    body["field_names"] = list(dict.fromkeys(field_names))
                if product_filter:
                    body["filter"] = {
                        "conjunction": "and",
                        "conditions": [
                            {"field_name": "产品", "operator": "is", "value": [product_filter]}
                        ],
                    }
                res = self._request_json(
                    "POST",
                    f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records/search",
                    params={"page_size": page_size, "page_token": page_token or None},
                    body=body,
                )
            else:
                res = self._request_json(
                    "GET",
                    f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records",
                    params={"page_size": page_size, "view_id": view_id or None, "page_token": page_token or None},
                )
            data = res.get("data") or {}
            items.extend(data.get("items") or [])
            if not data.get("has_more"):
                break
            page_token = str(data.get("page_token") or "")
        return items

    def create_record(self, table_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        res = self._request_json(
            "POST",
            f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records",
            body={"fields": fields},
        )
        return (res.get("data") or {}).get("record") or {}

    def update_record(self, table_id: str, record_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        res = self._request_json(
            "PUT",
            f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records/{record_id}",
            body={"fields": fields},
        )
        return (res.get("data") or {}).get("record") or {}

    def batch_create_records(
        self,
        table_id: str,
        field_rows: list[dict[str, Any]],
        *,
        chunk_size: int = 150,
    ) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        for i in range(0, len(field_rows), chunk_size):
            chunk = [{"fields": row} for row in field_rows[i : i + chunk_size]]
            if not chunk:
                continue
            res = self._request_json(
                "POST",
                f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records/batch_create",
                body={"records": chunk},
                allow_retry=False,
            )
            created.extend((res.get("data") or {}).get("records") or [])
        return created

    def batch_update_records(
        self,
        table_id: str,
        updates: list[dict[str, Any]],
        *,
        chunk_size: int = 150,
    ) -> list[dict[str, Any]]:
        saved: list[dict[str, Any]] = []
        for i in range(0, len(updates), chunk_size):
            chunk = updates[i : i + chunk_size]
            if not chunk:
                continue
            res = self._request_json(
                "POST",
                f"/open-apis/bitable/v1/apps/{self.app_token}/tables/{table_id}/records/batch_update",
                body={"records": chunk},
            )
            saved.extend((res.get("data") or {}).get("records") or [])
        return saved

    def upload_media(self, file_path: Path, *, parent_type: str = "bitable_image", file_name: str | None = None) -> str:
        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"待上传截图文件不存在：{path}")
        raw = path.read_bytes()
        name = file_name or path.name
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        body, content_type = _encode_multipart(
            {
                "file_name": name,
                "parent_type": parent_type,
                "parent_node": self.app_token,
                "size": str(len(raw)),
            },
            "file",
            name,
            raw,
            mime,
        )
        headers = {
            "Authorization": f"Bearer {self._bearer_token()}",
            "Content-Type": content_type,
        }
        url = f"{self.api_base}/open-apis/drive/v1/medias/upload_all"
        req = Request(url, data=body, headers=headers, method="POST")
        res = self._urlopen_json(req)
        token = str((res.get("data") or {}).get("file_token") or "")
        if not token:
            raise RuntimeError(f"上传附件未返回 file_token：{res}")
        return token


def _parse_round_stage(round_spec: str) -> tuple[str, int]:
    """Parse pre / postN into (测试阶段, 轮次) for longitudinal tables (no 30-round cap)."""
    spec = str(round_spec or "pre").strip().casefold()
    if spec in {"pre", "before", "上线前", "0"}:
        return "上线前", 0
    m = re.fullmatch(r"(?:post|after|上线后|r)?(\d+)", spec)
    if not m:
        raise ValueError(f"不支持的轮次参数：{round_spec}（请使用 pre / post1..postN / auto）")
    idx = int(m.group(1))
    if idx <= 0:
        return "上线前", 0
    return "上线后", idx


def _round_columns(round_spec: str) -> tuple[str, str, str]:
    """Map pre / post1..post30 to legacy wide-table column names."""
    spec = str(round_spec or "pre").strip().casefold()
    if spec in {"pre", "before", "上线前"}:
        return "上线前测试日期", "上线前测试图图片", "上线前备注"
    m = re.fullmatch(r"(?:post|after|上线后)?(\d{1,2})", spec)
    if not m:
        raise ValueError(f"不支持的轮次参数：{round_spec}（宽表请使用 pre / post1..post30 / auto）")
    idx = int(m.group(1))
    if not 1 <= idx <= 30:
        raise ValueError(f"宽表上线后轮次超出范围（1~30）：{round_spec}")
    return f"上线后测试日期{idx}", f"上线后测试图{idx}图片", f"上线后备注{idx}"


def _choose_auto_round(existing_fields: dict[str, Any], table_field_names: set[str]) -> tuple[str, tuple[str, str, str]]:
    candidates: list[str] = ["pre"] + [f"post{i}" for i in range(1, 31)]
    for spec in candidates:
        date_col, img_col, remark_col = _round_columns(spec)
        if date_col not in table_field_names and img_col not in table_field_names:
            continue
        has_date = bool(existing_fields.get(date_col))
        has_img = bool(existing_fields.get(img_col))
        if not has_date and not has_img:
            return spec, (date_col, img_col, remark_col)
    raise ValueError("该记录的所有可用前后测轮次均已填写，请显式指定 --round 并搭配 --overwrite")


def _is_longitudinal_schema(field_names: set[str]) -> bool:
    return {"测试阶段", "轮次", "测试截图"}.issubset(field_names)


def _parse_date_to_ms(date_str: str | None, run_directory: Path) -> int:
    if date_str:
        dt = datetime.strptime(date_str.strip(), "%Y-%m-%d").replace(tzinfo=SHANGHAI_TZ)
        return int(dt.timestamp() * 1000)
    m = _BATCH_DATE_RE.search(str(run_directory))
    if m:
        dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=SHANGHAI_TZ)
        return int(dt.timestamp() * 1000)
    now = datetime.now(SHANGHAI_TZ)
    dt = datetime(now.year, now.month, now.day, tzinfo=SHANGHAI_TZ)
    return int(dt.timestamp() * 1000)


def _cell_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    if isinstance(val, dict) and "text" in val:
        return str(val["text"]).strip()
    return str(val).strip()


def _cell_int(val: Any, default: int = 0) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    txt = _cell_text(val)
    try:
        return int(float(txt))
    except (TypeError, ValueError):
        return default


def _split_keywords(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    items = raw if isinstance(raw, list) else [raw]
    out: list[str] = []
    for item in items:
        for part in _KEYWORD_SPLIT_RE.split(str(item or "")):
            cleaned = normalize_question(part)
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def infer_brand_and_generic(
    product: str,
    *,
    explicit_brand: str | list[str] | None = None,
    explicit_generic: str | list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split a product label like '博叶-口服补液盐散（Ⅲ）' into brand & generic keywords."""
    brands = _split_keywords(explicit_brand)
    generics = _split_keywords(explicit_generic)
    cleaned = normalize_question(product)
    if cleaned and (not brands or not generics):
        parts = [p.strip() for p in re.split(r"[-—_/·・]+", cleaned, maxsplit=1) if p.strip()]
        if len(parts) == 2:
            if not brands and len(parts[0]) >= 2:
                brands.append(parts[0])
            if not generics and len(parts[1]) >= 2:
                generics.append(parts[1])
        elif parts and not brands and len(parts[0]) >= 2:
            brands.append(parts[0])

    # Add dosage-stripped root alias for generic names (e.g. 口服补液盐散（Ⅲ） -> 口服补液盐散 / 口服补液盐).
    expanded_generics: list[str] = []
    for g in generics:
        if g not in expanded_generics:
            expanded_generics.append(g)
        no_paren = _PAREN_TAIL_RE.sub("", g).strip()
        if len(no_paren) >= 3 and no_paren not in expanded_generics:
            expanded_generics.append(no_paren)
        no_dosage = _DOSAGE_SUFFIX_RE.sub("", no_paren).strip()
        if len(no_dosage) >= 3 and no_dosage not in expanded_generics:
            expanded_generics.append(no_dosage)
    return brands, expanded_generics


def _find_snippet(text: str, keywords: list[str], *, radius: int = 45) -> str:
    if not text or not keywords:
        return ""
    lower = text.casefold()
    for kw in keywords:
        idx = lower.find(kw.casefold())
        if idx >= 0:
            start = max(0, idx - radius)
            end = min(len(text), idx + len(kw) + radius)
            snippet = re.sub(r"\s+", " ", text[start:end]).strip()
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(text) else ""
            return f"{prefix}{snippet}{suffix}"
    return ""


def evaluate_exposure(
    rec: dict[str, Any],
    *,
    brand_keywords: list[str],
    generic_keywords: list[str],
) -> dict[str, Any]:
    """Compute structured GEO exposure verdict, hits, evidence snippet, and competitor names."""
    outcome = str(rec.get("outcome") or rec.get("status") or "")
    answer_text = str(rec.get("answer_text") or "")
    cards = rec.get("product_cards") or []
    cites = rec.get("citations") or []

    card_titles = [normalize_question(str(c.get("raw_title") or "")) for c in cards if c.get("raw_title")]
    cite_titles = [normalize_question(str(c.get("title") or "")) for c in cites if c.get("title")]

    corpus = "\n".join([answer_text, *card_titles, *cite_titles]).casefold()
    cards_corpus = "\n".join(card_titles).casefold()
    cites_corpus = "\n".join(cite_titles).casefold()

    brand_hits = [kw for kw in brand_keywords if kw.casefold() in corpus]
    generic_hits = [kw for kw in generic_keywords if kw.casefold() in corpus]
    all_target_kws = brand_keywords + generic_keywords

    drug_card_hit = any(kw.casefold() in cards_corpus for kw in all_target_kws) if all_target_kws else False
    citation_hit = any(kw.casefold() in cites_corpus for kw in all_target_kws) if all_target_kws else False

    competitors = [
        title for title in card_titles
        if not any(kw.casefold() in title.casefold() for kw in all_target_kws)
    ]

    if outcome == "entry_not_found":
        verdict = "入口未出现"
        evidence = "搜索结果未出现目标入口卡片"
    elif outcome != "captured":
        verdict = "未出现"
        evidence = f"采集异常（{outcome or 'unknown'}）"
    else:
        if brand_hits and generic_hits:
            verdict = "品牌+通用名"
        elif brand_hits:
            verdict = "仅品牌名"
        elif generic_hits:
            verdict = "仅通用名"
        else:
            verdict = "未出现"

        ev_parts: list[str] = []
        if brand_hits:
            ev_parts.append(f"品牌命中：{'/'.join(brand_hits)}")
        if generic_hits:
            ev_parts.append(f"通用名命中：{'/'.join(generic_hits[:2])}")
        if drug_card_hit:
            ev_parts.append("药品卡命中")
        if citation_hit:
            ev_parts.append("引用命中")
        snippet = _find_snippet(answer_text, brand_hits or generic_hits)
        if snippet:
            ev_parts.append(f"摘录：「{snippet}」")
        if not ev_parts:
            chars = int(rec.get("answer_char_count") or len(answer_text))
            ev_parts.append(f"正文{chars}字未提及本品")
        evidence = "｜".join(ev_parts)

    return {
        "verdict": verdict,
        "brand_hits": brand_hits,
        "generic_hits": generic_hits,
        "drug_card_hit": drug_card_hit,
        "citation_hit": citation_hit,
        "evidence": evidence[:2000],
        "competitors": "\n".join(competitors)[:10000],
    }


def _resolve_platform_label(
    entry: str,
    platform_options: list[str],
    overrides: dict[str, str] | None = None,
) -> str:
    if overrides and entry in overrides:
        return overrides[entry]
    default_label = DEFAULT_ENTRY_TO_PLATFORM.get(entry, entry)
    if not platform_options:
        return default_label
    if default_label in platform_options:
        return default_label
    norm_default = _norm_key(default_label)
    for opt in platform_options:
        if _norm_key(opt) == norm_default:
            return opt
    for opt in platform_options:
        mapped = PLATFORM_ALIASES.get(opt.strip().casefold())
        if mapped == entry:
            return opt
    return default_label


def _resolve_entry_from_platform(platform_label: str) -> str:
    cleaned = platform_label.strip().casefold()
    if cleaned in PLATFORM_ALIASES:
        return PLATFORM_ALIASES[cleaned]
    norm = _norm_key(platform_label)
    for alias, ent in PLATFORM_ALIASES.items():
        if _norm_key(alias) == norm:
            return ent
    return ""


def _build_remark(
    rec: dict[str, Any],
    *,
    brand_keywords: list[str],
    generic_keywords: list[str] | None = None,
    custom_remark: str = "",
) -> str:
    if custom_remark:
        return custom_remark
    ev = evaluate_exposure(rec, brand_keywords=brand_keywords, generic_keywords=generic_keywords or [])
    outcome = str(rec.get("outcome") or rec.get("status") or "")
    if outcome == "entry_not_found":
        return "未出现（搜索结果未出现目标入口卡片）"
    if outcome != "captured":
        return f"采集异常（{outcome or 'unknown'}）"

    parts: list[str] = []
    if brand_keywords or generic_keywords:
        if ev["brand_hits"]:
            parts.append(f"有出现（命中：{'/'.join(ev['brand_hits'])}）")
        elif ev["generic_hits"]:
            parts.append(f"仅通用名（命中：{'/'.join(ev['generic_hits'][:2])}）")
        else:
            parts.append("未出现")
    else:
        parts.append("已采集")

    meta_bits: list[str] = []
    chars = int(rec.get("answer_char_count") or len(str(rec.get("answer_text") or "")))
    if chars:
        meta_bits.append(f"正文{chars}字")
    cites_count = int(rec.get("citations_count") or 0)
    if cites_count:
        meta_bits.append(f"引用{cites_count}条")
    cards_count = int(rec.get("product_card_count") or 0)
    if cards_count:
        meta_bits.append(f"推荐药品{cards_count}种")
    if meta_bits:
        parts.append("，".join(meta_bits))
    return "｜".join(parts)


def _load_batch_records(run_directory: Path, *, re_extract: bool = False) -> tuple[list[dict[str, Any]], Path]:
    directory = Path(run_directory).resolve()
    jsonl_path = directory / "结构化数据" / "extracted.jsonl"
    if re_extract or not jsonl_path.is_file():
        extract_run(directory)
    if not jsonl_path.is_file():
        raise ValueError(f"未找到结构化数据文件：{jsonl_path}")
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records, directory


def _resolve_task_images(rec: dict[str, Any], run_directory: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in rec.get("image_paths") or []:
        p = Path(raw)
        if not p.is_absolute():
            p = (run_directory / p).resolve()
        if p.is_file() and p not in seen:
            seen.add(p)
            paths.append(p)
    if paths:
        return paths
    entry = str(rec.get("entry") or "")
    idx = rec.get("index")
    if entry and isinstance(idx, int):
        folder = run_directory / "交付图片" / entry / f"{idx:03d}"
        if folder.is_dir():
            for p in sorted(folder.glob("*.png")):
                if p not in seen:
                    seen.add(p)
                    paths.append(p)
    return paths


def inspect_table(client: FeishuBitableClient, *, table_id: str = "") -> dict[str, Any]:
    tables = client.list_tables()
    result: dict[str, Any] = {
        "app_token": client.app_token,
        "tables": [
            {"table_id": t.get("table_id"), "name": t.get("name"), "revision": t.get("revision")}
            for t in tables
        ],
    }
    target_id = table_id or (tables[0].get("table_id") if tables else "")
    if target_id:
        fields = client.list_fields(target_id)
        summary_fields = []
        for f in fields:
            item: dict[str, Any] = {
                "field_id": f.get("field_id"),
                "field_name": f.get("field_name"),
                "type": f.get("type"),
                "ui_type": f.get("ui_type"),
            }
            opts = (f.get("property") or {}).get("options")
            if isinstance(opts, list):
                item["options"] = [o.get("name") for o in opts if o.get("name")]
            summary_fields.append(item)
        names = {f["field_name"] for f in summary_fields}
        result["selected_table_id"] = target_id
        result["schema_mode"] = "longitudinal" if _is_longitudinal_schema(names) else ("question_bank" if "监测状态" in names else "wide")
        result["field_count"] = len(summary_fields)
        result["fields"] = summary_fields
    return result


def seed_question_bank(
    client: FeishuBitableClient,
    *,
    question_table_id: str,
    from_table_id: str = "",
    questions_file: Path | None = None,
    product: str = "",
    brand: str = "",
    generic: str = "",
    status: str = "在测",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Import/migrate deduplicated questions into `GEO问题库` idempotently."""
    if not question_table_id:
        raise ValueError("缺少 question_table_id（GEO问题库 table_id）")
    if not from_table_id and questions_file is None:
        raise ValueError("--from-table 与 --questions-file 至少需要指定一个")

    q_fields = client.list_fields(question_table_id)
    q_field_map = {str(f.get("field_name") or ""): f for f in q_fields}
    q_field_names = set(q_field_map)
    qtype_opts = [
        str(o.get("name") or "")
        for o in ((q_field_map.get("问题类型") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    existing_q_rows = client.list_records(
        question_table_id,
        field_names=[n for n in ("产品", "提问") if n in q_field_names] or None,
        product_filter=product.strip() if (product.strip() and "产品" in q_field_names) else "",
    )
    existing_keys = {
        (_norm_key(_cell_text((r.get("fields") or {}).get("产品"))), _norm_key(_cell_text((r.get("fields") or {}).get("提问"))))
        for r in existing_q_rows
    }

    candidates: list[dict[str, Any]] = []
    seen_cand: set[tuple[str, str]] = set()

    if from_table_id:
        src_fields = {str(f.get("field_name") or "") for f in client.list_fields(from_table_id)}
        pull_cols = [
            n for n in ("产品", "问题类型", "提问")
            if n in src_fields
        ]
        src_rows = client.list_records(
            from_table_id,
            field_names=pull_cols or None,
            product_filter=product.strip() if (product.strip() and "产品" in src_fields) else "",
        )
        want_prod = _norm_key(product) if product else ""
        for row in src_rows:
            f = row.get("fields") or {}
            q_text = normalize_question(_cell_text(f.get("提问")))
            prod = _cell_text(f.get("产品")) or product.strip()
            if not q_text or (want_prod and _norm_key(prod) != want_prod):
                continue
            key = (_norm_key(prod), _norm_key(q_text))
            if key in seen_cand:
                continue
            seen_cand.add(key)
            candidates.append({
                "product": prod,
                "question": q_text,
                "question_type": canonicalize_question_type(_cell_text(f.get("问题类型")), qtype_opts),
            })

    if questions_file is not None:
        from .cli import _parse_question_file
        parsed = _parse_question_file(Path(questions_file), default_category="")
        for item in parsed.values():
            q_text = normalize_question(item.get("text") or "")
            cat = str(item.get("category") or "").strip()
            prod = product.strip() or cat
            if not q_text:
                continue
            key = (_norm_key(prod), _norm_key(q_text))
            if key in seen_cand:
                continue
            seen_cand.add(key)
            qtype = "" if _norm_key(cat) == _norm_key(prod) else canonicalize_question_type(cat, qtype_opts)
            candidates.append({
                "product": prod,
                "question": q_text,
                "question_type": qtype,
            })

    created = 0
    skipped = 0
    items: list[dict[str, Any]] = []
    pending_payloads: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for cand in candidates:
        key = (_norm_key(cand["product"]), _norm_key(cand["question"]))
        if key in existing_keys:
            skipped += 1
            items.append({"product": cand["product"], "question": cand["question"], "action": "skipped_existing"})
            continue

        b_kws, g_kws = infer_brand_and_generic(
            cand["product"],
            explicit_brand=brand or None,
            explicit_generic=generic or None,
        )
        payload: dict[str, Any] = {}
        if "提问" in q_field_names:
            payload["提问"] = cand["question"]
        if cand["product"] and "产品" in q_field_names:
            payload["产品"] = cand["product"]
        if b_kws and "品牌词" in q_field_names:
            payload["品牌词"] = b_kws[0]
        if g_kws and "通用名" in q_field_names:
            payload["通用名"] = g_kws[0]
        if cand["question_type"] and "问题类型" in q_field_names:
            payload["问题类型"] = cand["question_type"]
        if status and "监测状态" in q_field_names:
            payload["监测状态"] = status

        existing_keys.add(key)
        if dry_run:
            items.append({"product": cand["product"], "question": cand["question"], "action": "dry_run_create", "fields": payload})
            continue
        pending_payloads.append((cand, payload))

    if pending_payloads:
        if hasattr(client, "batch_create_records"):
            saved_rows = client.batch_create_records(question_table_id, [p for _, p in pending_payloads])
        else:
            saved_rows = [client.create_record(question_table_id, p) for _, p in pending_payloads]
        for (cand, _), rec in zip(pending_payloads, saved_rows):
            created += 1
            items.append({
                "product": cand["product"],
                "question": cand["question"],
                "record_id": rec.get("record_id", ""),
                "action": "create",
            })

    return {
        "question_table_id": question_table_id,
        "dry_run": dry_run,
        "candidates": len(candidates),
        "created": created,
        "skipped_existing": skipped,
        "items": items[:25],
    }


def pull_questions(
    client: FeishuBitableClient,
    *,
    table_id: str,
    view_id: str = "",
    product: str = "",
    platform: str = "",
    entry: str = "",
    status: str = "",
    only_empty_round: str = "",
    output_csv: Path | None = None,
) -> dict[str, Any]:
    if not table_id:
        raise ValueError("缺少 table_id，请通过 --table-id / --url 或 geo-collect feishu config 指定")
    empty_cols = _round_columns(only_empty_round) if only_empty_round else None
    table_fields = {str(f.get("field_name") or "") for f in client.list_fields(table_id)}
    is_qbank = "监测状态" in table_fields and "平台" not in table_fields
    needed_fields = [name for name in ("产品", "问题类型", "提问", "平台", "监测状态") if name in table_fields]
    if empty_cols is not None:
        for col in empty_cols[:2]:
            if col in table_fields:
                needed_fields.append(col)
    use_server_product_filter = bool(product and "产品" in table_fields)
    records = client.list_records(
        table_id,
        view_id=view_id,
        field_names=needed_fields or None,
        product_filter=product.strip() if use_server_product_filter else "",
    )
    want_prod = _norm_key(product) if product else ""
    want_plat = _norm_key(platform) if platform else ""
    want_entry = entry.strip() if entry else ""
    want_status = status.strip() if status else ("在测" if is_qbank else "")
    if want_status.casefold() == "all":
        want_status = ""

    matched_rows: list[dict[str, str]] = []
    unique_questions: list[dict[str, str]] = []
    seen_q: set[tuple[str, str]] = set()
    entries_seen: list[str] = []

    for rec in records:
        f = rec.get("fields") or {}
        q_text = normalize_question(_cell_text(f.get("提问")))
        if not q_text:
            continue
        prod = _cell_text(f.get("产品"))
        qtype = _cell_text(f.get("问题类型"))
        plat = _cell_text(f.get("平台"))
        row_status = _cell_text(f.get("监测状态"))
        mapped_entry = _resolve_entry_from_platform(plat)

        if want_prod and _norm_key(prod) != want_prod:
            continue
        if want_status and row_status and row_status != want_status:
            continue
        if want_plat and _norm_key(plat) != want_plat:
            continue
        if want_entry and mapped_entry != want_entry:
            continue
        if empty_cols is not None:
            date_col, img_col, _ = empty_cols
            if f.get(date_col) or f.get(img_col):
                continue

        matched_rows.append({
            "record_id": str(rec.get("record_id") or ""),
            "product": prod,
            "question_type": qtype,
            "question": q_text,
            "platform": plat,
            "entry": mapped_entry,
        })
        if mapped_entry and mapped_entry not in entries_seen:
            entries_seen.append(mapped_entry)
        q_key = (_norm_key(qtype or prod), _norm_key(q_text))
        if q_key not in seen_q:
            seen_q.add(q_key)
            unique_questions.append({"category": qtype or prod, "question": q_text})

    written_path = ""
    if output_csv is not None:
        out = Path(output_csv).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["类别", "问题"])
            for row in unique_questions:
                writer.writerow([row["category"], row["question"]])
        written_path = str(out)

    return {
        "table_id": table_id,
        "view_id": view_id,
        "schema_mode": "question_bank" if is_qbank else "records",
        "total_table_records": len(records),
        "matched_records": len(matched_rows),
        "unique_questions": len(unique_questions),
        "entries_detected": entries_seen,
        "output_csv": written_path,
        "sample_questions": [row["question"] for row in unique_questions[:10]],
    }


def _load_question_bank_index(
    client: FeishuBitableClient,
    question_table_id: str,
    *,
    product_filter: str = "",
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    if not question_table_id:
        return {}, {}, set()
    q_fields = {str(f.get("field_name") or "") for f in client.list_fields(question_table_id)}
    needed = [n for n in ("产品", "提问", "品牌词", "通用名", "问题类型", "监测状态") if n in q_fields]
    rows = client.list_records(
        question_table_id,
        field_names=needed or None,
        product_filter=product_filter if (product_filter and "产品" in q_fields) else "",
    )
    exact: dict[tuple[str, str], dict[str, Any]] = {}
    by_q: dict[str, dict[str, Any]] = {}
    for row in rows:
        f = row.get("fields") or {}
        q_norm = _norm_key(_cell_text(f.get("提问")))
        prod_norm = _norm_key(_cell_text(f.get("产品")))
        if not q_norm:
            continue
        exact[(prod_norm, q_norm)] = row
        by_q.setdefault(q_norm, row)
    return exact, by_q, q_fields


def _format_citations_text(rec: dict[str, Any]) -> str:
    """Format raw captured citations + opened literature upload attributions (pure objective facts)."""
    cites = rec.get("citations") or []
    cdetails = rec.get("citation_details") or []
    lines: list[str] = []
    if cites:
        for i, c in enumerate(cites, 1):
            if isinstance(c, dict):
                idx = c.get("index", i)
                title = str(c.get("title") or "").strip()
                tag = f" [{c['tag']}]" if c.get("tag") else ""
                comp = f"（上传：{c['company']}）" if c.get("company") else ""
                lines.append(f"{idx}. {title}{tag}{comp}")
            elif str(c).strip():
                lines.append(f"{i}. {str(c).strip()}")
    elif cdetails:
        for i, cd in enumerate(cdetails, 1):
            if isinstance(cd, dict):
                idx = cd.get("index", i)
                title = str(cd.get("title") or "").strip()
                comp = f"（上传：{cd['company']}）" if cd.get("company") else ""
                lines.append(f"{idx}. {title}{comp}")
    return "\n".join(lines)[:20000]


def _sync_longitudinal(
    client: FeishuBitableClient,
    batch_records: list[dict[str, Any]],
    resolved_dir: Path,
    *,
    table_id: str,
    view_id: str,
    question_table_id: str,
    field_map: dict[str, dict[str, Any]],
    product: str,
    question_type: str,
    round_spec: str,
    test_date: str | None,
    brand_keywords: list[str] | None,
    generic_keywords: list[str] | None,
    custom_remark: str,
    platform_overrides: dict[str, str] | None,
    include_images: bool,
    match_only: bool,
    overwrite: bool,
    dry_run: bool,
    evaluation: Outbox | None = None,
) -> dict[str, Any]:
    field_names = set(field_map)
    platform_opts = [
        str(o.get("name") or "")
        for o in ((field_map.get("平台") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    product_opts = [
        str(o.get("name") or "")
        for o in ((field_map.get("产品") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    qtype_opts = [
        str(o.get("name") or "")
        for o in ((field_map.get("问题类型") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    product_opt_by_norm = {_norm_key(opt): opt for opt in product_opts}

    # Resolve linked question-bank table automatically from 关联问题 field if not passed explicitly.
    if not question_table_id and "关联问题" in field_map:
        link_prop = (field_map["关联问题"].get("property") or {})
        question_table_id = str(link_prop.get("table_id") or "")

    qbank_exact, qbank_by_q, qbank_fields = _load_question_bank_index(
        client,
        question_table_id,
        product_filter=product.strip(),
    )

    history_fields = ("唯一键", "产品", "提问", "平台", "测试阶段", "轮次")
    history_fields += ("批次ID", "评测状态") if evaluation else ("测试日期", "测试截图")
    needed_log_fields = [n for n in history_fields if n in field_names]
    existing_logs = client.list_records(
        table_id,
        # A filtered operations view can hide completed rounds and lead to duplicate keys.
        view_id="" if evaluation else view_id,
        field_names=needed_log_fields or None,
        product_filter=product.strip() if (product.strip() and "产品" in field_names) else "",
    )

    by_unique_key: dict[str, dict[str, Any]] = {}
    by_slot: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    rounds_by_qp: dict[tuple[str, str, str], list[tuple[str, int, str]]] = {}
    synced_batch: dict[tuple[str, str, str], tuple[str, int]] = {}
    for row in existing_logs:
        f = row.get("fields") or {}
        uk = _cell_text(f.get("唯一键"))
        if uk:
            by_unique_key[uk] = row
        p_norm = _norm_key(_cell_text(f.get("产品")))
        q_norm = _norm_key(_cell_text(f.get("提问")))
        plat_norm = _norm_key(_cell_text(f.get("平台")))
        stage = _cell_text(f.get("测试阶段"))
        rnum = _cell_int(f.get("轮次"), 0)
        rid = str(row.get("record_id") or "")
        if q_norm:
            by_slot[(p_norm, q_norm, plat_norm, stage, rnum)] = row
            rounds_by_qp.setdefault((p_norm, q_norm, plat_norm), []).append((stage, rnum, rid))
            if evaluation and _cell_text(f.get("批次ID")) == resolved_dir.name:
                synced_batch[(p_norm, q_norm, plat_norm)] = (stage, rnum)

    def _pick_baseline_record_id(qp_key: tuple[str, str, str], curr_rnum: int) -> str:
        if curr_rnum <= 0:
            return ""
        history = [item for item in rounds_by_qp.get(qp_key, []) if item[2] and item[1] < curr_rnum]
        if not history:
            return ""
        pre_rows = [item for item in history if item[0] == "上线前" or item[1] == 0]
        if pre_rows:
            return pre_rows[0][2]
        return min(history, key=lambda x: x[1])[2]

    date_ms = _parse_date_to_ms(test_date, resolved_dir)
    batch_name = resolved_dir.name
    counts = {
        "created": 0,
        "updated": 0,
        "skipped_existing": 0,
        "skipped_unmatched": 0,
        "images_uploaded": 0,
        "questions_linked": 0,
        "baselines_linked": 0,
    }
    results: list[dict[str, Any]] = []

    for rec in batch_records:
        entry = str(rec.get("entry") or "")
        question = normalize_question(rec.get("question") or "")
        if not question:
            continue
        platform_label = _resolve_platform_label(entry, platform_opts, platform_overrides)
        rec_cat = str(rec.get("category") or "").strip()

        row_product = product.strip()
        if not row_product and rec_cat and _norm_key(rec_cat) in product_opt_by_norm:
            row_product = product_opt_by_norm[_norm_key(rec_cat)]
        elif row_product and _norm_key(row_product) in product_opt_by_norm:
            row_product = product_opt_by_norm[_norm_key(row_product)]

        p_norm = _norm_key(row_product)
        q_norm = _norm_key(question)
        plat_norm = _norm_key(platform_label)

        qbank_row = qbank_exact.get((p_norm, q_norm)) if p_norm else None
        if qbank_row is None and not p_norm:
            qbank_row = qbank_by_q.get(q_norm)
        qbank_f = (qbank_row.get("fields") or {}) if qbank_row else {}
        if not row_product and qbank_f:
            row_product = _cell_text(qbank_f.get("产品"))
            p_norm = _norm_key(row_product)

        row_qtype = canonicalize_question_type(question_type, qtype_opts)
        if not row_qtype and qbank_f:
            row_qtype = canonicalize_question_type(_cell_text(qbank_f.get("问题类型")), qtype_opts)
        if not row_qtype and rec_cat and _norm_key(rec_cat) != p_norm and _norm_key(rec_cat) not in product_opt_by_norm:
            row_qtype = canonicalize_question_type(rec_cat, qtype_opts)

        # Auto-create question bank entry if missing (unless --match-only or --dry-run).
        q_record_id = str((qbank_row or {}).get("record_id") or "")
        if not q_record_id and question_table_id and not match_only and not dry_run and qbank_fields:
            b_tmp, g_tmp = infer_brand_and_generic(
                row_product,
                explicit_brand=brand_keywords,
                explicit_generic=generic_keywords,
            )
            q_payload: dict[str, Any] = {}
            if "提问" in qbank_fields:
                q_payload["提问"] = question
            if row_product and "产品" in qbank_fields:
                q_payload["产品"] = row_product
            if b_tmp and "品牌词" in qbank_fields:
                q_payload["品牌词"] = b_tmp[0]
            if g_tmp and "通用名" in qbank_fields:
                q_payload["通用名"] = g_tmp[0]
            if row_qtype and "问题类型" in qbank_fields:
                q_payload["问题类型"] = row_qtype
            if "监测状态" in qbank_fields:
                q_payload["监测状态"] = "在测"
            created_q = client.create_record(question_table_id, q_payload)
            q_record_id = str(created_q.get("record_id") or "")
            qbank_row = {"record_id": q_record_id, "fields": q_payload}
            qbank_f = q_payload
            qbank_exact[(p_norm, q_norm)] = qbank_row
            qbank_by_q[q_norm] = qbank_row

        slot = (p_norm, q_norm, plat_norm)
        if round_spec.strip().casefold() == "auto" and slot in synced_batch:
            # A retry of this exact capture batch must not advance the round.
            stage, rnum = synced_batch[slot]
        elif round_spec.strip().casefold() == "auto":
            prior = rounds_by_qp.get((p_norm, q_norm, plat_norm), [])
            if not prior:
                stage, rnum = "上线前", 0
            else:
                max_r = max(r for _, r, _ in prior)
                stage, rnum = "上线后", max(1, max_r + 1)
        else:
            stage, rnum = _parse_round_stage(round_spec)

        unique_key = make_log_unique_key(row_product, question, platform_label, stage, rnum)
        existing = by_unique_key.get(unique_key) or by_slot.get((p_norm, q_norm, plat_norm, stage, rnum))
        baseline_rid = _pick_baseline_record_id((p_norm, q_norm, plat_norm), rnum)

        if existing is None and match_only:
            counts["skipped_unmatched"] += 1
            results.append({
                "entry": entry,
                "index": rec.get("index"),
                "question": question,
                "platform": platform_label,
                "unique_key": unique_key,
                "action": "skipped_unmatched",
            })
            continue

        if existing is not None and not overwrite:
            counts["skipped_existing"] += 1
            results.append({
                "entry": entry,
                "index": rec.get("index"),
                "question": question,
                "platform": platform_label,
                "record_id": existing.get("record_id"),
                "unique_key": unique_key,
                "stage": stage,
                "round": rnum,
                "action": "skipped_existing",
            })
            continue

        outcome = str(rec.get("outcome") or rec.get("status") or "captured")
        image_paths = _resolve_task_images(rec, resolved_dir) if include_images else []

        # Pure factual collector: ONLY write objective collection metadata, raw text/citations/cards,
        # screenshots, and 评测状态=待评测. NEVER write business/v2.6 verdicts (本品露出结果/药品卡命中/
        # 引用命中/露出证据/竞品/变化结论/变化标签/评测备注/v2.6标准落表备注) or overwrite 人工备注.
        payload: dict[str, Any] = {}
        if "测试问题" in field_names:
            payload["测试问题"] = make_log_title(row_product, question, platform_label, rnum)
        if "唯一键" in field_names:
            payload["唯一键"] = unique_key
        if q_record_id and "关联问题" in field_names:
            payload["关联问题"] = [q_record_id]
        if baseline_rid and "对比基线行" in field_names:
            payload["对比基线行"] = [baseline_rid]
        if row_product and "产品" in field_names:
            payload["产品"] = row_product
        if row_qtype and "问题类型" in field_names:
            payload["问题类型"] = row_qtype
        if "提问" in field_names:
            payload["提问"] = question
        if "平台" in field_names:
            payload["平台"] = platform_label
        if "测试阶段" in field_names:
            payload["测试阶段"] = stage
        if "轮次" in field_names:
            payload["轮次"] = rnum
        if "测试日期" in field_names:
            payload["测试日期"] = date_ms
        if "采集状态" in field_names:
            payload["采集状态"] = outcome
        previous = (existing or {}).get("fields") or {}
        preserve_status = evaluation and (
            _cell_text(previous.get("评测状态")) == "已评测"
            or _cell_text(previous.get("批次ID")).startswith("legacy_")
        )
        if "评测状态" in field_names and not preserve_status:
            payload["评测状态"] = "待评测"
        if "回答正文" in field_names and rec.get("answer_text"):
            payload["回答正文"] = str(rec["answer_text"])[:50000]
        if "引用来源" in field_names:
            cites_text = _format_citations_text(rec)
            if cites_text:
                payload["引用来源"] = cites_text
        if "推荐药品" in field_names:
            cards = rec.get("product_cards") or []
            if cards:
                payload["推荐药品"] = "\n".join(
                    f"{c.get('rank', i)}. {c.get('raw_title', '')}" for i, c in enumerate(cards, 1)
                )[:20000]
        if "批次ID" in field_names:
            payload["批次ID"] = batch_name

        answer_chars = int(rec.get("answer_char_count") or len(str(rec.get("answer_text") or "")))
        cites_count = int(rec.get("citations_count") or len(rec.get("citations") or []))
        cdetails_count = len(rec.get("citation_details") or [])
        cards_count = int(rec.get("product_card_count") or len(rec.get("product_cards") or []))

        action = "update" if existing is not None else "create"
        if dry_run:
            results.append({
                "entry": entry,
                "index": rec.get("index"),
                "question": question,
                "platform": platform_label,
                "unique_key": unique_key,
                "stage": stage,
                "round": rnum,
                "outcome": outcome,
                "linked_question_id": q_record_id,
                "baseline_record_id": baseline_rid,
                "action": f"dry_run_{action}",
                "fields_planned": sorted(payload.keys()) + (["测试截图"] if image_paths and "测试截图" in field_names else []),
                "images_planned": [p.name for p in image_paths],
                "answer_char_count": answer_chars,
                "citations_count": cites_count,
                "citation_details_count": cdetails_count,
                "product_card_count": cards_count,
            })
            continue

        if image_paths and "测试截图" in field_names:
            attachments: list[dict[str, str]] = []
            for img in image_paths:
                # The service recognizes a single 回答_001.png for OCR, never a citation sheet.
                upload_name = img.name if evaluation else f"{entry}_{int(rec.get('index') or 0):03d}_{img.name}"
                ftok = client.upload_media(img, parent_type="bitable_image", file_name=upload_name)
                attachments.append({"file_token": ftok})
                counts["images_uploaded"] += 1
            payload["测试截图"] = attachments

        if existing is not None:
            saved = client.update_record(table_id, str(existing["record_id"]), payload)
            counts["updated"] += 1
            record_id = str(saved.get("record_id") or existing["record_id"])
            existing["fields"] = {**(existing.get("fields") or {}), **payload}
        else:
            saved = client.create_record(table_id, payload)
            counts["created"] += 1
            record_id = str(saved.get("record_id") or "")
            new_row = {"record_id": record_id, "fields": dict(payload)}
            by_unique_key[unique_key] = new_row
            by_slot[(p_norm, q_norm, plat_norm, stage, rnum)] = new_row
            rounds_by_qp.setdefault((p_norm, q_norm, plat_norm), []).append((stage, rnum, record_id))

        if q_record_id:
            counts["questions_linked"] += 1
        if baseline_rid:
            counts["baselines_linked"] += 1

        notification = {}
        if evaluation:
            synced_batch[slot] = (stage, rnum)
            expected_id = str(existing["record_id"]) if existing is not None else record_id
            returned = saved.get("fields") or {}
            if any(k in returned and _cell_text(returned[k]) != payload[k]
                   for k in ("唯一键", "评测状态", "采集状态", "批次ID") if k in payload):
                notification["evaluation"] = {"state": "skipped", "reason": "unconfirmed_fields"}
            else:
                notification["evaluation"] = evaluation.confirmed(expected_id, saved, payload)
        results.append({
            **notification,
            "entry": entry,
            "index": rec.get("index"),
            "question": question,
            "platform": platform_label,
            "record_id": record_id,
            "linked_question_id": q_record_id,
            "baseline_record_id": baseline_rid,
            "unique_key": unique_key,
            "stage": stage,
            "round": rnum,
            "outcome": outcome,
            "action": action,
            "images_uploaded": len(image_paths) if (image_paths and "测试截图" in field_names) else 0,
            "answer_char_count": answer_chars,
            "citations_count": cites_count,
            "citation_details_count": cdetails_count,
            "product_card_count": cards_count,
        })

    sync_info = {}
    if evaluation:
        if dry_run:
            sync_info["evaluation_plan"] = evaluation.plan(results)
        else:
            sync_info["evaluation"] = evaluation.summary(results)
    return {
        **sync_info,
        "app_token": client.app_token,
        "table_id": table_id,
        "question_table_id": question_table_id,
        "schema_mode": "longitudinal",
        "run_directory": str(resolved_dir),
        "dry_run": dry_run,
        "round": round_spec,
        "total_tasks": len(batch_records),
        **counts,
        "items": results,
    }


def sync_run_to_feishu(
    client: FeishuBitableClient,
    run_directory: Path,
    *,
    table_id: str,
    view_id: str = "",
    question_table_id: str = "",
    product: str = "",
    question_type: str = "",
    round_spec: str = "pre",
    test_date: str | None = None,
    brand_keywords: list[str] | None = None,
    generic_keywords: list[str] | None = None,
    custom_remark: str = "",
    entries: list[str] | None = None,
    platform_overrides: dict[str, str] | None = None,
    include_images: bool = True,
    match_only: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    re_extract: bool = False,
    evaluation: Outbox | None = None,
) -> dict[str, Any]:
    if not table_id:
        raise ValueError("缺少 table_id，请通过 --table-id / --url 或 geo-collect feishu config 指定")

    batch_records, resolved_dir = _load_batch_records(run_directory, re_extract=re_extract)
    if entries:
        allow_entries = set(entries)
        batch_records = [r for r in batch_records if r.get("entry") in allow_entries]
    if limit is not None and limit > 0:
        batch_records = batch_records[:limit]

    field_metas = client.list_fields(table_id)
    field_map = {str(f.get("field_name") or ""): f for f in field_metas}
    field_names = set(field_map)

    if _is_longitudinal_schema(field_names):
        return _sync_longitudinal(
            client,
            batch_records,
            resolved_dir,
            table_id=table_id,
            view_id=view_id,
            question_table_id=question_table_id,
            field_map=field_map,
            product=product,
            question_type=question_type,
            round_spec=round_spec,
            test_date=test_date,
            brand_keywords=brand_keywords,
            generic_keywords=generic_keywords,
            custom_remark=custom_remark,
            platform_overrides=platform_overrides,
            include_images=include_images,
            match_only=match_only,
            overwrite=overwrite,
            dry_run=dry_run,
            evaluation=evaluation,
        )

    # Legacy wide-table sync mode (e.g. `小荷AI效果测试` with 上线前 / 上线后1..30 columns).
    platform_opts = [
        str(o.get("name") or "")
        for o in ((field_map.get("平台") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    product_opts = [
        str(o.get("name") or "")
        for o in ((field_map.get("产品") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    product_opt_by_norm = {_norm_key(opt): opt for opt in product_opts}
    needed_fields = [name for name in ("产品", "问题类型", "提问", "平台") if name in field_names]
    if round_spec.strip().casefold() == "auto":
        for spec in ["pre"] + [f"post{i}" for i in range(1, 31)]:
            d_col, i_col, _ = _round_columns(spec)
            for col in (d_col, i_col):
                if col in field_names:
                    needed_fields.append(col)
    else:
        d_col, i_col, _ = _round_columns(round_spec)
        for col in (d_col, i_col):
            if col in field_names:
                needed_fields.append(col)
    existing_records = client.list_records(
        table_id,
        view_id=view_id,
        field_names=needed_fields or None,
        product_filter=product.strip() if (product.strip() and "产品" in field_names) else "",
    )

    exact_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    loose_index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in existing_records:
        f = row.get("fields") or {}
        q_norm = _norm_key(_cell_text(f.get("提问")))
        p_norm = _norm_key(_cell_text(f.get("平台")))
        prod_norm = _norm_key(_cell_text(f.get("产品")))
        if not q_norm:
            continue
        exact_index.setdefault((prod_norm, q_norm, p_norm), row)
        loose_index.setdefault((q_norm, p_norm), row)

    date_ms = _parse_date_to_ms(test_date, resolved_dir)
    batch_name = resolved_dir.name

    results: list[dict[str, Any]] = []
    counts = {"created": 0, "updated": 0, "skipped_existing": 0, "skipped_unmatched": 0, "images_uploaded": 0}

    for rec in batch_records:
        entry = str(rec.get("entry") or "")
        question = normalize_question(rec.get("question") or "")
        if not question:
            continue
        platform_label = _resolve_platform_label(entry, platform_opts, platform_overrides)
        rec_cat = str(rec.get("category") or "").strip()
        row_product = product.strip()
        if not row_product and rec_cat and _norm_key(rec_cat) in product_opt_by_norm:
            row_product = product_opt_by_norm[_norm_key(rec_cat)]
        elif row_product and _norm_key(row_product) in product_opt_by_norm:
            row_product = product_opt_by_norm[_norm_key(row_product)]
        row_qtype = question_type.strip()
        if not row_qtype and rec_cat and _norm_key(rec_cat) != _norm_key(row_product) and _norm_key(rec_cat) not in product_opt_by_norm:
            row_qtype = rec_cat
        inferred_brands, inferred_generics = infer_brand_and_generic(
            row_product,
            explicit_brand=brand_keywords,
            explicit_generic=generic_keywords,
        )

        q_norm = _norm_key(question)
        p_norm = _norm_key(platform_label)
        prod_norm = _norm_key(row_product)

        existing = exact_index.get((prod_norm, q_norm, p_norm)) if prod_norm else None
        if existing is None and not prod_norm:
            existing = loose_index.get((q_norm, p_norm))

        existing_fields = (existing.get("fields") or {}) if existing else {}
        if round_spec.strip().casefold() == "auto":
            chosen_round, (date_col, img_col, remark_col) = _choose_auto_round(existing_fields, field_names)
        else:
            chosen_round = round_spec.strip().casefold()
            date_col, img_col, remark_col = _round_columns(chosen_round)

        if existing is None and match_only:
            counts["skipped_unmatched"] += 1
            results.append({
                "entry": entry,
                "index": rec.get("index"),
                "question": question,
                "platform": platform_label,
                "action": "skipped_unmatched",
            })
            continue

        if existing is not None and not overwrite:
            if existing_fields.get(img_col) or existing_fields.get(date_col):
                counts["skipped_existing"] += 1
                results.append({
                    "entry": entry,
                    "index": rec.get("index"),
                    "question": question,
                    "platform": platform_label,
                    "record_id": existing.get("record_id"),
                    "round": chosen_round,
                    "action": "skipped_existing",
                })
                continue

        image_paths = _resolve_task_images(rec, resolved_dir) if include_images else []
        remark = _build_remark(
            rec,
            brand_keywords=inferred_brands,
            generic_keywords=inferred_generics,
            custom_remark=custom_remark,
        )

        fields_payload: dict[str, Any] = {}
        if existing is None:
            if "提问" in field_names:
                fields_payload["提问"] = question
            if row_product and "产品" in field_names:
                fields_payload["产品"] = row_product
            if row_qtype and "问题类型" in field_names:
                fields_payload["问题类型"] = row_qtype
            if "平台" in field_names:
                fields_payload["平台"] = platform_label

        if date_col in field_names:
            fields_payload[date_col] = date_ms
        if remark_col in field_names:
            fields_payload[remark_col] = remark

        if "采集状态" in field_names:
            fields_payload["采集状态"] = str(rec.get("outcome") or rec.get("status") or "captured")
        if "回答正文" in field_names and rec.get("answer_text"):
            fields_payload["回答正文"] = str(rec["answer_text"])[:50000]
        if "引用来源" in field_names:
            cites_text = _format_citations_text(rec)
            if cites_text:
                fields_payload["引用来源"] = cites_text
        if "推荐药品" in field_names:
            cards = rec.get("product_cards") or []
            if cards:
                fields_payload["推荐药品"] = "\n".join(
                    f"{c.get('rank', i)}. {c.get('raw_title', '')}" for i, c in enumerate(cards, 1)
                )[:20000]
        if "批次ID" in field_names:
            fields_payload["批次ID"] = batch_name

        action = "update" if existing is not None else "create"
        if dry_run:
            results.append({
                "entry": entry,
                "index": rec.get("index"),
                "question": question,
                "platform": platform_label,
                "record_id": existing.get("record_id") if existing else "",
                "round": chosen_round,
                "action": f"dry_run_{action}",
                "images_planned": [p.name for p in image_paths],
                "fields_planned": sorted(fields_payload.keys()) + ([img_col] if image_paths and img_col in field_names else []),
                "remark": remark,
            })
            continue

        if image_paths and img_col in field_names:
            attachments: list[dict[str, str]] = []
            for img in image_paths:
                upload_name = f"{entry}_{int(rec.get('index') or 0):03d}_{img.name}"
                ftok = client.upload_media(img, parent_type="bitable_image", file_name=upload_name)
                attachments.append({"file_token": ftok})
                counts["images_uploaded"] += 1
            fields_payload[img_col] = attachments

        if existing is not None:
            saved = client.update_record(table_id, str(existing["record_id"]), fields_payload)
            counts["updated"] += 1
            record_id = str(saved.get("record_id") or existing["record_id"])
            existing["fields"] = {**existing_fields, **fields_payload}
        else:
            saved = client.create_record(table_id, fields_payload)
            counts["created"] += 1
            record_id = str(saved.get("record_id") or "")
            new_row = {"record_id": record_id, "fields": dict(fields_payload)}
            exact_index[(prod_norm, q_norm, p_norm)] = new_row
            loose_index[(q_norm, p_norm)] = new_row

        results.append({
            "entry": entry,
            "index": rec.get("index"),
            "question": question,
            "platform": platform_label,
            "record_id": record_id,
            "round": chosen_round,
            "action": action,
            "images_uploaded": len(image_paths) if (image_paths and img_col in field_names) else 0,
            "remark": remark,
        })

    return {
        "app_token": client.app_token,
        "table_id": table_id,
        "schema_mode": "wide",
        "run_directory": str(resolved_dir),
        "dry_run": dry_run,
        "round": round_spec,
        "total_tasks": len(batch_records),
        **counts,
        "items": results,
    }


_TIER1_TAGS = {"药品曝光从无到有", "药品卡新增", "别名识别命中", "引用文献新增"}
_TIER2_TAGS = {"推荐排位上升", "解答详细度提升", "竞品对比突出自身", "适应症拓展"}
_SHORT_KEY_RE = re.compile(r"^R\d+-[0-9a-f]{12}$")


def _parse_legacy_remark(
    remark: str,
    *,
    is_baseline: bool,
    allowed_tags: set[str],
) -> dict[str, Any]:
    """Extract clean verdict/tags/exposure hints from legacy Feishu remark text."""
    text = normalize_question(remark)
    out: dict[str, Any] = {"tags": [], "verdict": "", "exposure": "", "collect_status": "captured"}
    if not text:
        out["verdict"] = "基线" if is_baseline else "无变化"
        return out

    if "无小荷ai医生" in text.casefold() or "ai入口未触发" in text.casefold() or "未见小荷ai医生" in text.casefold():
        out["exposure"] = "入口未出现"
        out["collect_status"] = "entry_not_found"
    elif "verdict': 'yes'" in text.casefold() or text.startswith(("有出现", "已详细", "已介绍")):
        out["exposure"] = "品牌+通用名"
    elif "verdict': 'no'" in text.casefold() or text.startswith("未出现"):
        out["exposure"] = "未出现"

    if is_baseline:
        out["verdict"] = "基线"
        return out

    tags: list[str] = []
    if "⚠" in text or "劣化" in text:
        if "⚠药品信息劣化" in allowed_tags:
            tags.append("⚠药品信息劣化")
        if ("ai入口未触发" in text.casefold() or "无小荷ai医生" in text.casefold()) and "AI入口未触发" in allowed_tags:
            tags.append("AI入口未触发")
        out["verdict"] = "劣化"
        out["tags"] = tags
        return out

    m = re.search(r"标签[:：]\s*([^｜|\n]+)", text)
    if m:
        for raw_tag in re.split(r"[、,，/\s]+", m.group(1)):
            t = raw_tag.strip()
            if t in allowed_tags and t not in tags:
                tags.append(t)
    else:
        for opt in allowed_tags:
            if opt not in {"⚠药品信息劣化", "AI入口未触发"} and opt in text:
                tags.append(opt)

    out["tags"] = tags
    if "药品信息纠错" in tags:
        out["verdict"] = "纠错"
    elif any(t in _TIER1_TAGS for t in tags):
        out["verdict"] = "优化-一档"
    elif any(t in _TIER2_TAGS for t in tags):
        out["verdict"] = "优化-二档"
    elif "信息更完整" in tags:
        out["verdict"] = "优化-三档"
    else:
        out["verdict"] = "无变化"
    return out


def _extract_attachment_tokens(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            tok = str(item.get("file_token") or "").strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append({"file_token": tok})
    return out


def migrate_legacy_to_dual_tables(
    client: FeishuBitableClient,
    *,
    from_table_id: str,
    question_table_id: str,
    log_table_id: str,
    product: str = "",
    include_logs: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Migrate a legacy wide table (`上线前` + `上线后1..30`) into `GEO问题库` + `GEO采集监测流水`.

    - Migrates ALL deduplicated questions into `GEO问题库`.
    - For `GEO采集监测流水`, migrates each row's baseline (`上线前` R0) + latest populated post-test round (`上线后` RN),
      preserving exact round number N, linking `关联问题` & `对比基线行`, using short-hash `唯一键`, and staying well below
      Feishu's single-table row limits. Fully idempotent on re-run.
    """
    if not from_table_id or not question_table_id or not log_table_id:
        raise ValueError("迁移需要 from_table_id、question_table_id 和 log_table_id")

    # 1) Seed all deduplicated questions into GEO问题库 first.
    q_seed = seed_question_bank(
        client,
        question_table_id=question_table_id,
        from_table_id=from_table_id,
        product=product,
        dry_run=dry_run,
    )

    if not include_logs:
        return {
            "from_table_id": from_table_id,
            "question_table_id": question_table_id,
            "log_table_id": log_table_id,
            "dry_run": dry_run,
            "questions": q_seed,
            "logs": {"skipped": True},
        }

    # 2) Inspect destination log table schema and existing records.
    log_fields_meta = client.list_fields(log_table_id)
    log_field_map = {str(f.get("field_name") or ""): f for f in log_fields_meta}
    log_field_names = set(log_field_map)
    bc_is_checkbox = (log_field_map.get("是否上传至品牌中心") or {}).get("type") == 7
    qtype_opts = [
        str(o.get("name") or "")
        for o in ((log_field_map.get("问题类型") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    platform_opts = [
        str(o.get("name") or "")
        for o in ((log_field_map.get("平台") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    ]
    tag_opts = {
        str(o.get("name") or "")
        for o in ((log_field_map.get("变化标签") or {}).get("property") or {}).get("options", [])
        if o.get("name")
    }

    qbank_exact, qbank_by_q, _ = _load_question_bank_index(
        client,
        question_table_id,
        product_filter=product.strip(),
    )

    needed_existing = [
        n for n in ("唯一键", "产品", "提问", "平台", "测试阶段", "轮次", "评测状态", "测试截图")
        if n in log_field_names
    ]
    existing_logs = client.list_records(
        log_table_id,
        field_names=needed_existing or None,
        product_filter=product.strip() if (product.strip() and "产品" in log_field_names) else "",
    )

    existing_slots: dict[tuple[str, str, str, str, int], str] = {}
    existing_by_uk: dict[str, str] = {}
    existing_has_imgs: set[str] = set()
    existing_keys: set[str] = set()
    key_upgrades: list[dict[str, Any]] = []
    for row in existing_logs:
        rid = str(row.get("record_id") or "")
        f = row.get("fields") or {}
        prod_t = _cell_text(f.get("产品"))
        q_t = normalize_question(_cell_text(f.get("提问")))
        plat_t = _cell_text(f.get("平台"))
        stage_t = _cell_text(f.get("测试阶段"))
        rnum_t = _cell_int(f.get("轮次"), 0)
        uk_t = _cell_text(f.get("唯一键"))
        if _extract_attachment_tokens(f.get("测试截图")):
            existing_has_imgs.add(rid)
        if uk_t:
            existing_keys.add(uk_t)
            existing_by_uk[uk_t] = rid
        if q_t:
            slot = (_norm_key(prod_t), _norm_key(q_t), _norm_key(plat_t), stage_t, rnum_t)
            existing_slots[slot] = rid
            new_uk = make_log_unique_key(prod_t, q_t, plat_t, stage_t, rnum_t)
            existing_keys.add(new_uk)
            existing_by_uk.setdefault(new_uk, rid)
            if not _SHORT_KEY_RE.match(uk_t):
                patch: dict[str, Any] = {"唯一键": new_uk}
                if "评测状态" in log_field_names and not _cell_text(f.get("评测状态")):
                    patch["评测状态"] = "待评测"
                key_upgrades.append({"record_id": rid, "fields": patch})

    upgraded_keys = 0
    if key_upgrades and not dry_run:
        if hasattr(client, "batch_update_records"):
            client.batch_update_records(log_table_id, key_upgrades)
        else:
            for item in key_upgrades:
                client.update_record(log_table_id, item["record_id"], item["fields"])
        upgraded_keys = len(key_upgrades)

    # 3) Chunk-read legacy core + 31 rounds (dates & remarks in chunks of 10; image cols in chunks of 3).
    src_field_names = {str(f.get("field_name") or "") for f in client.list_fields(from_table_id)}
    core_cols = [
        n for n in ("产品", "问题类型", "提问", "平台", "是否上传至品牌中心", "此问题是否已经上传月报")
        if n in src_field_names
    ]
    src_core_rows = client.list_records(
        from_table_id,
        field_names=core_cols,
        product_filter=product.strip() if (product.strip() and "产品" in src_field_names) else "",
        page_size=500,
    )
    by_rid: dict[str, dict[str, Any]] = {str(r["record_id"]): dict(r.get("fields") or {}) for r in src_core_rows}

    round_cols: list[str] = []
    if "上线前测试日期" in src_field_names:
        round_cols.append("上线前测试日期")
    if "上线前备注" in src_field_names:
        round_cols.append("上线前备注")
    for idx in range(1, 31):
        for col in (f"上线后测试日期{idx}", f"上线后备注{idx}"):
            if col in src_field_names:
                round_cols.append(col)

    for i in range(0, len(round_cols), 10):
        chunk = round_cols[i : i + 10]
        chunk_rows = client.list_records(
            from_table_id,
            field_names=chunk,
            product_filter=product.strip() if (product.strip() and "产品" in src_field_names) else "",
            page_size=500,
        )
        for row in chunk_rows:
            rid = str(row.get("record_id") or "")
            if rid in by_rid:
                by_rid[rid].update(row.get("fields") or {})

    img_cols: list[str] = []
    if "测试截图" in log_field_names:
        if "上线前测试图图片" in src_field_names:
            img_cols.append("上线前测试图图片")
        for idx in range(1, 31):
            col = f"上线后测试图{idx}图片"
            if col in src_field_names:
                img_cols.append(col)
    for i in range(0, len(img_cols), 3):
        chunk = img_cols[i : i + 3]
        chunk_rows = client.list_records(
            from_table_id,
            field_names=chunk,
            product_filter=product.strip() if (product.strip() and "产品" in src_field_names) else "",
            page_size=250,
        )
        for row in chunk_rows:
            rid = str(row.get("record_id") or "")
            if rid in by_rid:
                by_rid[rid].update(row.get("fields") or {})

    # 4) Build baseline (R0), latest remarked post-test round, and latest populated post-test round payloads.
    want_prod = _norm_key(product) if product else ""
    baseline_specs: list[tuple[tuple[str, str, str], str, dict[str, Any]]] = []
    post_specs: list[tuple[tuple[str, str, str], int, str, dict[str, Any]]] = []
    image_backfills: list[dict[str, Any]] = []
    queued_img_rids: set[str] = set()
    skipped_existing = 0

    for f in by_rid.values():
        prod = _cell_text(f.get("产品"))
        question = normalize_question(_cell_text(f.get("提问")))
        plat_raw = _cell_text(f.get("平台"))
        if not question or not plat_raw:
            continue
        if want_prod and _norm_key(prod) != want_prod:
            continue

        entry = _resolve_entry_from_platform(plat_raw)
        plat = _resolve_platform_label(entry, platform_opts) if entry else plat_raw
        qtype = canonicalize_question_type(_cell_text(f.get("问题类型")), qtype_opts)
        p_norm, q_norm, plat_norm = _norm_key(prod), _norm_key(question), _norm_key(plat)
        qp_key = (p_norm, q_norm, plat_norm)
        q_row = qbank_exact.get((p_norm, q_norm)) or qbank_by_q.get(q_norm)
        q_rid = str((q_row or {}).get("record_id") or "")
        bc_raw = _cell_text(f.get("是否上传至品牌中心"))
        bc_norm = "是" if bc_raw == "是" else ("否" if bc_raw in {"不是", "否"} else "")
        monthly_flag = bool(f.get("此问题是否已经上传月报"))

        # Locate latest populated post-test round AND latest remarked post-test round (so remarks are never dropped).
        latest_n = 0
        last_remark_n = 0
        for idx in range(30, 0, -1):
            d_val = f.get(f"上线后测试日期{idx}")
            r_val = _cell_text(f.get(f"上线后备注{idx}"))
            i_val = _extract_attachment_tokens(f.get(f"上线后测试图{idx}图片"))
            if latest_n == 0 and (d_val or r_val or i_val):
                latest_n = idx
            if last_remark_n == 0 and r_val:
                last_remark_n = idx
            if latest_n and last_remark_n:
                break

        # Baseline (上线前 R0)
        pre_date = f.get("上线前测试日期")
        pre_remark = _cell_text(f.get("上线前备注"))
        pre_imgs = _extract_attachment_tokens(f.get("上线前测试图图片"))
        if pre_date or pre_remark or pre_imgs:
            uk0 = make_log_unique_key(prod, question, plat, "上线前", 0)
            slot0 = (p_norm, q_norm, plat_norm, "上线前", 0)
            if uk0 in existing_keys or slot0 in existing_slots:
                existing_rid = existing_by_uk.get(uk0) or existing_slots.get(slot0) or ""
                if (
                    existing_rid
                    and pre_imgs
                    and "测试截图" in log_field_names
                    and existing_rid not in existing_has_imgs
                    and existing_rid not in queued_img_rids
                ):
                    image_backfills.append({"record_id": existing_rid, "fields": {"测试截图": pre_imgs}})
                    queued_img_rids.add(existing_rid)
                else:
                    skipped_existing += 1
            else:
                parsed0 = _parse_legacy_remark(pre_remark, is_baseline=True, allowed_tags=tag_opts)
                p0: dict[str, Any] = {}
                if "测试问题" in log_field_names:
                    p0["测试问题"] = make_log_title(prod, question, plat, 0)
                if "唯一键" in log_field_names:
                    p0["唯一键"] = uk0
                if q_rid and "关联问题" in log_field_names:
                    p0["关联问题"] = [q_rid]
                if prod and "产品" in log_field_names:
                    p0["产品"] = prod
                if qtype and "问题类型" in log_field_names:
                    p0["问题类型"] = qtype
                if "提问" in log_field_names:
                    p0["提问"] = question
                if "平台" in log_field_names:
                    p0["平台"] = plat
                if "测试阶段" in log_field_names:
                    p0["测试阶段"] = "上线前"
                if "轮次" in log_field_names:
                    p0["轮次"] = 0
                if isinstance(pre_date, (int, float)) and "测试日期" in log_field_names:
                    p0["测试日期"] = int(pre_date)
                if "采集状态" in log_field_names:
                    p0["采集状态"] = parsed0["collect_status"]
                if "评测状态" in log_field_names:
                    p0["评测状态"] = "历史迁移"
                if parsed0["exposure"] and "本品露出结果" in log_field_names:
                    p0["本品露出结果"] = parsed0["exposure"]
                if "变化结论" in log_field_names:
                    p0["变化结论"] = "基线"
                if pre_imgs and "测试截图" in log_field_names:
                    p0["测试截图"] = pre_imgs
                if pre_remark:
                    if "评测备注" in log_field_names:
                        p0["评测备注"] = pre_remark[:5000]
                    elif "露出证据" in log_field_names:
                        p0["露出证据"] = pre_remark[:5000]
                if latest_n == 0:
                    if bc_norm and "是否上传至品牌中心" in log_field_names:
                        if bc_is_checkbox:
                            if bc_norm == "是":
                                p0["是否上传至品牌中心"] = True
                        else:
                            p0["是否上传至品牌中心"] = bc_norm
                    if monthly_flag and "是否已上月报" in log_field_names:
                        p0["是否已上月报"] = True
                if "批次ID" in log_field_names:
                    p0["批次ID"] = f"legacy_{from_table_id}"
                existing_keys.add(uk0)
                baseline_specs.append((qp_key, uk0, p0))

        # Post-test rounds: migrate both latest remarked round (if different) and latest populated round.
        post_rounds = sorted({n for n in (last_remark_n, latest_n) if n > 0})
        for r_idx in post_rounds:
            r_date = f.get(f"上线后测试日期{r_idx}")
            r_remark = _cell_text(f.get(f"上线后备注{r_idx}"))
            r_imgs = _extract_attachment_tokens(f.get(f"上线后测试图{r_idx}图片"))
            ukn = make_log_unique_key(prod, question, plat, "上线后", r_idx)
            slotn = (p_norm, q_norm, plat_norm, "上线后", r_idx)
            if ukn in existing_keys or slotn in existing_slots:
                existing_rid = existing_by_uk.get(ukn) or existing_slots.get(slotn) or ""
                if (
                    existing_rid
                    and r_imgs
                    and "测试截图" in log_field_names
                    and existing_rid not in existing_has_imgs
                    and existing_rid not in queued_img_rids
                ):
                    image_backfills.append({"record_id": existing_rid, "fields": {"测试截图": r_imgs}})
                    queued_img_rids.add(existing_rid)
                else:
                    skipped_existing += 1
                continue

            parsedn = _parse_legacy_remark(r_remark, is_baseline=False, allowed_tags=tag_opts)
            pn: dict[str, Any] = {}
            if "测试问题" in log_field_names:
                pn["测试问题"] = make_log_title(prod, question, plat, r_idx)
            if "唯一键" in log_field_names:
                pn["唯一键"] = ukn
            if q_rid and "关联问题" in log_field_names:
                pn["关联问题"] = [q_rid]
            if prod and "产品" in log_field_names:
                pn["产品"] = prod
            if qtype and "问题类型" in log_field_names:
                pn["问题类型"] = qtype
            if "提问" in log_field_names:
                pn["提问"] = question
            if "平台" in log_field_names:
                pn["平台"] = plat
            if "测试阶段" in log_field_names:
                pn["测试阶段"] = "上线后"
            if "轮次" in log_field_names:
                pn["轮次"] = r_idx
            if isinstance(r_date, (int, float)) and "测试日期" in log_field_names:
                pn["测试日期"] = int(r_date)
            if "采集状态" in log_field_names:
                pn["采集状态"] = parsedn["collect_status"]
            if "评测状态" in log_field_names:
                pn["评测状态"] = "历史迁移"
            if parsedn["exposure"] and "本品露出结果" in log_field_names:
                pn["本品露出结果"] = parsedn["exposure"]
            if parsedn["verdict"] and "变化结论" in log_field_names:
                pn["变化结论"] = parsedn["verdict"]
            if parsedn["tags"] and "变化标签" in log_field_names:
                pn["变化标签"] = parsedn["tags"]
            if r_imgs and "测试截图" in log_field_names:
                pn["测试截图"] = r_imgs
            if r_remark:
                if "评测备注" in log_field_names:
                    pn["评测备注"] = r_remark[:5000]
                elif "v2.6标准落表备注" in log_field_names:
                    pn["v2.6标准落表备注"] = r_remark[:5000]
            if r_idx == latest_n:
                if bc_norm and "是否上传至品牌中心" in log_field_names:
                    if bc_is_checkbox:
                        if bc_norm == "是":
                            pn["是否上传至品牌中心"] = True
                    else:
                        pn["是否上传至品牌中心"] = bc_norm
                if monthly_flag and "是否已上月报" in log_field_names:
                    pn["是否已上月报"] = True
            if "批次ID" in log_field_names:
                pn["批次ID"] = f"legacy_{from_table_id}"
            existing_keys.add(ukn)
            post_specs.append((qp_key, r_idx, ukn, pn))

    baseline_rid_by_qp: dict[tuple[str, str, str], str] = {
        (slot[0], slot[1], slot[2]): rid
        for slot, rid in existing_slots.items()
        if slot[3] == "上线前" or slot[4] == 0
    }

    created_baselines = 0
    created_posts = 0
    linked_baselines = 0
    backfilled_images = 0

    if not dry_run:
        if baseline_specs:
            if hasattr(client, "batch_create_records"):
                saved_b = client.batch_create_records(log_table_id, [p for _, _, p in baseline_specs])
            else:
                saved_b = [client.create_record(log_table_id, p) for _, _, p in baseline_specs]
            for (qp_key, _, _), rec in zip(baseline_specs, saved_b):
                rid = str(rec.get("record_id") or "")
                if rid:
                    baseline_rid_by_qp[qp_key] = rid
                created_baselines += 1

        if post_specs:
            final_post_payloads: list[dict[str, Any]] = []
            for qp_key, _, _, payload in post_specs:
                b_rid = baseline_rid_by_qp.get(qp_key, "")
                if b_rid and "对比基线行" in log_field_names:
                    payload["对比基线行"] = [b_rid]
                    linked_baselines += 1
                final_post_payloads.append(payload)
            if hasattr(client, "batch_create_records"):
                client.batch_create_records(log_table_id, final_post_payloads)
            else:
                for p in final_post_payloads:
                    client.create_record(log_table_id, p)
            created_posts = len(final_post_payloads)

        if image_backfills:
            if hasattr(client, "batch_update_records"):
                client.batch_update_records(log_table_id, image_backfills)
            else:
                for item in image_backfills:
                    client.update_record(log_table_id, item["record_id"], item["fields"])
            backfilled_images = len(image_backfills)

    return {
        "from_table_id": from_table_id,
        "question_table_id": question_table_id,
        "log_table_id": log_table_id,
        "dry_run": dry_run,
        "questions": {
            "candidates": q_seed["candidates"],
            "created": q_seed["created"],
            "skipped_existing": q_seed["skipped_existing"],
        },
        "logs": {
            "source_rows_scanned": len(by_rid),
            "upgraded_short_keys": upgraded_keys if not dry_run else len(key_upgrades),
            "planned_baselines": len(baseline_specs),
            "planned_latest_posts": len(post_specs),
            "planned_image_backfills": len(image_backfills),
            "created_baselines": created_baselines,
            "created_latest_posts": created_posts,
            "backfilled_images": backfilled_images,
            "linked_baselines": linked_baselines,
            "skipped_existing": skipped_existing,
        },
    }
