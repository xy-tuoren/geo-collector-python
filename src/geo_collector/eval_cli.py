"""Local profile and commands for shared evaluation. No dependency on the server package."""
from __future__ import annotations

import argparse
import os
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path

from .evaluation import MODES, EvalClient, EvaluationConfig, Outbox, digest
from .feishu import load_feishu_config, resolve_config_path
from .storage import read_json, write_json


def add_commands(commands):
    command = commands.add_parser("eval", help="配置 geo-eval 联动、检查连接、查看任务或补发通知")
    sub = command.add_subparsers(dest="eval_action", required=True)
    config = sub.add_parser("config", allow_abbrev=False, help="配置共享评测服务；不带参数时查看摘要")
    config.add_argument("--url", help="评测服务根地址，例如 https://192.168.10.20:8765")
    config.add_argument("--token-file", type=Path, help="本机专属 geo-eval 令牌文件，禁止使用飞书凭据")
    config.add_argument("--ca-file", type=Path, help="评测机的 server.crt 或内网 CA 证书")
    config.add_argument("--mode", choices=MODES, help="默认 offline_preview，仅读取飞书并预览")
    config.add_argument("--max-cost-fen", type=int, help="付费模式每条流水的预估费用上限，单位为分")
    switch = config.add_mutually_exclusive_group()
    switch.add_argument("--disable", action="store_true", help="停止自动通知，保留配置和本地记录")
    switch.add_argument("--enable", action="store_true", help="启用同步后自动通知")
    check = sub.add_parser("check", help="检查评测服务就绪状态，不提交任务")
    status = sub.add_parser("status", help="查看本地通知摘要，或按任务号查询进度和结果")
    status.add_argument("job_id", nargs="?")
    status.add_argument("--results", action="store_true", help="返回该任务的对比结果")
    retry = sub.add_parser("retry", allow_abbrev=False, help="仅补发未确认的评测通知，不采集、不写飞书")
    retry.add_argument("--limit", type=int, default=10, help="最多补发条数，默认 10")
    retry.add_argument("--unique-key", help="只补发指定流水的通知")
    for cmd in (config, check, status, retry):
        cmd.add_argument("--config", dest="feishu_config", type=Path, help="对应的飞书配置文件路径")


def _folder(profile: Path | None) -> Path:
    path = resolve_config_path(profile)
    return path.parent / ("eval" if path.name == "feishu.json" else path.name + ".eval")


def _binding(cfg: dict) -> str:
    table = cfg.get("log_table_id") or cfg.get("default_table_id")
    if not cfg.get("app_token") or not table:
        raise ValueError("请先配置 geo-collect feishu config 的监测流水表")
    return digest(cfg["app_token"], table)


def _load(folder: Path) -> EvaluationConfig | None:
    path = folder / "config.json"
    if not path.exists():
        return None
    try:
        return EvaluationConfig(**read_json(path))
    except (ValueError, TypeError, OSError):
        raise ValueError("无法读取评测配置，请检查本机 eval/config.json") from None


def _configured(args, cfg, current: EvaluationConfig | None) -> EvaluationConfig:
    def file(name: str, variable: str) -> str:
        value = getattr(args, name, None) or (getattr(current, name) if current else os.getenv(variable))
        return str(Path(value).expanduser().resolve()) if value else ""

    url = getattr(args, "url", None) or (current.url if current else os.getenv("GEO_EVAL_SERVICE_URL", ""))
    token = file("token_file", "GEO_EVAL_TOKEN_FILE")
    ca = file("ca_file", "GEO_EVAL_CA_FILE")
    binding = _binding(cfg)
    same = current and (url, token, binding) == (current.url, current.token_file, current.table)
    mode = getattr(args, "mode", None) or (current.mode if same else "offline_preview")
    amount = getattr(args, "max_cost_fen", None)
    if same and mode == current.mode and amount is None:
        amount = current.max_cost_fen
    return EvaluationConfig(url.rstrip("/"), token, binding, ca, mode, amount)


def for_sync(args, cfg: dict, table_id: str) -> Outbox | None:
    if args.notify_eval is False:
        return None
    folder = _folder(args.feishu_config)
    config = _load(folder)
    if not config and args.notify_eval:
        # Environment-only setup is opt-in and always previews.
        config = _configured(argparse.Namespace(), cfg, None)
    if not config or (not config.enabled and not args.notify_eval):
        return None
    if config.table != digest(cfg.get("app_token"), table_id):
        if args.notify_eval:
            raise ValueError("本次目标表与评测绑定的监测流水表不同")
        return None
    if args.limit is not None and args.limit < 1:
        raise ValueError("评测联动要求 --limit 为正整数")
    return Outbox(replace(config, enabled=True), folder)


def execute_eval(args) -> dict:
    try:
        return _execute_eval(args)
    except sqlite3.Error:
        raise ValueError("无法读取或保存本地评测通知，请检查通知目录和磁盘空间") from None


def _execute_eval(args) -> dict:
    folder = _folder(args.feishu_config)
    current = _load(folder)
    action = args.eval_action
    if action == "config":
        if args.disable:
            if any((args.url, args.token_file, args.ca_file, args.mode, args.max_cost_fen is not None)):
                raise ValueError("--disable 不能同时修改连接参数")
            if current:
                current = replace(current, enabled=False)
                write_json(folder / "config.json", asdict(current))
        elif any((args.enable, args.url, args.token_file, args.ca_file, args.mode, args.max_cost_fen is not None)):
            current = _configured(args, load_feishu_config(args.feishu_config), current)
            EvalClient(current).credentials()
            if current.ca_file and not Path(current.ca_file).is_file():
                raise ValueError("未找到评测服务的公开证书")
            write_json(folder / "config.json", asdict(current))
        if not current:
            return {"configured": False, "enabled": False}
        return {"configured": True, "enabled": current.enabled, "url": current.url,
                "mode": current.mode, "max_cost_fen": current.max_cost_fen,
                "token_file_configured": bool(current.token_file), "ca_configured": bool(current.ca_file)}
    if not current and os.getenv("GEO_EVAL_SERVICE_URL") and os.getenv("GEO_EVAL_TOKEN_FILE"):
        current = _configured(argparse.Namespace(), load_feishu_config(args.feishu_config), None)
    if not current:
        raise ValueError("请先运行 geo-collect eval config --url ... --token-file ...")
    client = EvalClient(current)
    if action == "check":
        data = client.request("/readyz")
        health = {k: data.get(k) is True for k in
                  ("ready", "worker", "queue", "kb", "feishu", "model_enabled", "write_enabled")}
        health["local_table_matches"] = current.table == _binding(load_feishu_config(args.feishu_config))
        health["complete"] = (health["ready"] and health["local_table_matches"]
                              and (current.mode == "offline_preview" or health["model_enabled"])
                              and (current.mode != "apply" or health["write_enabled"]))
        return health
    if action == "status":
        if args.job_id:
            return client.job(args.job_id, results=args.results)
        if args.results:
            raise ValueError("--results 需要指定任务号")
        return Outbox(current, folder).status()
    if action == "retry":
        if current.table != _binding(load_feishu_config(args.feishu_config)):
            raise ValueError("当前飞书表与本机评测配置不一致，不补发")
        return Outbox(current, folder).retry(args.limit, args.unique_key)
    raise ValueError("未知评测操作")
