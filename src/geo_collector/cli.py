from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import re
import sys
import statistics
import time
from pathlib import Path

from .recovery import NeedsRepair, save_observation, submit_repair
from .platforms import PLATFORMS
from .rules import RuleStore
from .storage import DeviceLease, event_output, read_json, write_json


def parser():
    from .setup import MIRRORS, SUPPORTED_AGENTS, package_version

    root = argparse.ArgumentParser(description="Python 手机采集：规则自动运行，当前 Agent 按需修复，无额外模型配置。")
    root.add_argument("--version", action="version", version=f"geo-collect {package_version()}")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("doctor", "inspect", "run", "resume", "recover", "retry-failed"):
        command = commands.add_parser(name)
        command.add_argument("--serial")
        command.add_argument("--adb")
        command.add_argument("--rule-dir", type=Path)
        if name in {"doctor", "inspect"}:
            command.add_argument("--output", type=Path, default=Path("captures/inspect"))
        else:
            command.add_argument("--events", action="store_true", help="将逐步事件输出到stderr；默认仅保存本地日志")
            command.add_argument("--repair", choices=["pause", "wait"], default="pause", help="未知页面默认退出并保存断点；wait供正在运行的Agent接管")
            command.add_argument("--wait-timeout", type=int, default=180)
            command.add_argument("--teach", action="append", default=[], help="强制由Agent示教指定步骤，如citation.expand")
            command.add_argument("--screen", action="store_true", help="采集期间打开只读实时投屏弹窗（可选，默认关闭；可用 --no-screen 或 geo-collect screen --disable 禁用）")
            command.add_argument("--screen-control", action="store_true", help="采集期间打开实时投屏弹窗并允许电脑键鼠操控手机（可选，默认关闭）")
            command.add_argument("--no-screen", action="store_true", help="明确关闭采集期投屏弹窗（即使同时传入 --screen 也不弹窗）")
            command.add_argument("--scrcpy", help="配合 --screen 使用，指定自定义 scrcpy 路径")
            command.add_argument("--screen-window", type=int, nargs=3, metavar=("X", "Y", "WIDTH"),
                                 help="指定 --screen 窗口左上角坐标与宽度（多机平铺自动传入）")
            if name in {"run", "resume", "retry-failed"}:
                command.add_argument("--continue-on-error", action="store_true",
                                     help="大批量防单题卡死：单题非发送不确定/非人工阻塞异常时保存现场并标记 failed 后继续跑后续题，连续失败 3 题自动停机；跑完后用 retry-failed 补跑")
                command.add_argument("--max-repairs-per-task", type=int, default=None,
                                     help="单题最大自愈暂停熔断次数（如 3）：同一题修复暂停达到上限且非发送不确定/人工阻塞时自动隔离跳过本题继续跑批")
            if name == "run":
                command.add_argument("--serials", help="多机并行采集：逗号分隔手机序列号，自动分摊题目")
                command.add_argument("--all-devices", action="store_true", help="多机并行采集：自动使用所有已授权手机分摊题目")
                command.add_argument("--window-width", type=int, default=360, help="多机 --screen 平铺单窗宽度（默认 360）")
                command.add_argument("--columns", type=int, help="多机 --screen 平铺每行窗口数（默认最多 4 列）")
                command.add_argument("--questions-file", type=Path)
                command.add_argument("--question", help="单题，与questions-file二选一")
                command.add_argument("--category", help="可选：题目类别（用于按 类别+端口+问题 生成唯一键；CSV/TSV 也可直接带「类别」列）")
                command.add_argument("--question-index", default="", help="从1开始，逗号分隔，如1,5,12")
                command.add_argument("--entry", nargs="+", choices=list(PLATFORMS), default=["xiaohe", "douyin"])
                command.add_argument("--qianwen-mode", default="fast",
                                     help="千问模式：fast（快速，默认）/ deep（思考研究）/ go（千问Go!），也支持直接传中文名")
                command.add_argument("--capture-current-answer", action="store_true", help="只采当前回答，不输入/发送/新会话；需指定一题和一个入口")
                command.add_argument("--learn", action="store_true", help="仅用于强制跳过内置定位、从零示教全新界面；日常及新机首次采集切勿添加")
                command.add_argument("--output", type=Path, default=Path("captures"))
            else:
                command.add_argument("run_directory", type=Path)
                if name in {"resume", "retry-failed"}:
                    command.add_argument("--window-width", type=int, default=360, help="多机 --screen 平铺单窗宽度（默认 360）")
                    command.add_argument("--columns", type=int, help="多机 --screen 平铺每行窗口数（默认最多 4 列）")
                if name == "recover":
                    command.add_argument("--action", choices=["retry-current", "reenter-answer", "restart-app", "recapture-body", "skip-current"], required=True)
                    command.add_argument("--reason", required=True)
    repair = commands.add_parser("repair", help="当前Agent查看request截图后提交定位；验证成功后保存为规则")
    repair.add_argument("request", type=Path)
    repair.add_argument("--sha256", required=True)
    repair.add_argument("--preview", action="store_true", help="离线复验原始现场，可反复试选，不写入响应或操作手机")
    repair.add_argument("--role", help="将候选绑定为页面角色，省略则预备一次探索点击")
    target = repair.add_mutually_exclusive_group()
    target.add_argument("--candidate", help="handoff 中与原始截图绑定的候选 ID")
    target.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"), help="原始PNG物理坐标，自动提取锚点或模板")
    target.add_argument("--plan", help="tap/back/swipe 动作或 layout 修复方案（支持 JSON 文件路径或直接传 '{...}' 内联 JSON）")
    target.add_argument("--plan-json", dest="plan_json", help="直接传入内联修复方案 JSON 字符串（与 --plan '{...}' 等价）")
    rules = commands.add_parser("rules", help="列出、导出或导入本地规则库（离线，不连接手机）")
    rules.add_argument("--rule-dir", type=Path, default=None)
    rule_actions = rules.add_subparsers(dest="rule_action")
    rule_list = rule_actions.add_parser("list", help="列出规则及健康度：成功/失败次数、已验证版本、失活原因")
    rule_list.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    rule_export = rule_actions.add_parser("export", help="将已验证的活跃规则、模板与经验导出为可跨机共享的 ZIP 规则包")
    rule_export.add_argument("bundle", type=Path, help="输出 ZIP 路径")
    rule_export.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    rule_export.add_argument("--package", action="append", default=[], help="仅导出指定应用包名（可重复传参）")
    rule_export.add_argument("--no-lessons", action="store_true", help="不包含 lessons.json 排障经验")
    rule_import = rule_actions.add_parser("import", help="校验并导入跨机共享的 ZIP 规则包（默认无损合并，不覆盖本地主规则）")
    rule_import.add_argument("bundle", type=Path, help="输入 ZIP 路径")
    rule_import.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    rule_import.add_argument("--replace", action="store_true", help="同键不同方案时将导入规则设为主规则（原本地规则保留至 variants/history）")
    rule_import.add_argument("--no-lessons", action="store_true", help="不导入 lessons.json 排障经验")
    rule_prof_show = rule_actions.add_parser("profile-show", help="查看平台声明式热更新画像覆盖参数")
    rule_prof_show.add_argument("--entry", choices=list(PLATFORMS), help="指定单个平台入口；省略则列出全部入口")
    rule_prof_show.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    rule_prof_set = rule_actions.add_parser("profile-set", help="写入或热更新平台声明式画像参数（气泡色、加载/完成词、引用正则、视口裁剪等，支持 rules export/import 跨机同步）")
    rule_prof_set.add_argument("--entry", choices=list(PLATFORMS), required=True)
    rule_prof_set.add_argument("--json", dest="profile_json", required=True, help="JSON 字符串或文件路径")
    rule_prof_set.add_argument("--app-version", default="profile-override")
    rule_prof_set.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    lessons = commands.add_parser("lessons", help="管理本地排障经验库 lessons.json（离线，不连接手机）")
    lessons.add_argument("--rule-dir", type=Path, default=None)
    lessons.add_argument("--all", dest="include_inactive", action="store_true", help="包含已停用的历史经验")
    lesson_actions = lessons.add_subparsers(dest="lesson_action")
    lesson_list = lesson_actions.add_parser("list", help="列出经验库条目")
    lesson_list.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    lesson_list.add_argument("--all", dest="sub_include_inactive", action="store_true")
    lesson_add = lesson_actions.add_parser("add", help="新增或更新一条排障经验")
    lesson_add.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    lesson_add.add_argument("--note", required=True, help="简短排障经验说明（2～240字）")
    lesson_add.add_argument("--strategy", default="note",
                            choices=["transient_retry", "bind_role", "register_interrupt", "explore_nav", "icon_template", "ask_user", "note"])
    lesson_add.add_argument("--entry", choices=list(PLATFORMS))
    lesson_add.add_argument("--package")
    lesson_add.add_argument("--step")
    lesson_add.add_argument("--activity")
    lesson_add.add_argument("--role")
    lesson_add.add_argument("--match", action="append", default=[], help="触发召回的页面关键字，可重复传参")
    lesson_add.add_argument("--source", choices=["user", "agent", "auto"], default="user")
    lesson_disable = lesson_actions.add_parser("disable", help="停用一条经验")
    lesson_disable.add_argument("lesson_id")
    lesson_disable.add_argument("--reason", default="手动停用")
    lesson_disable.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    lesson_enable = lesson_actions.add_parser("enable", help="重新启用一条经验")
    lesson_enable.add_argument("lesson_id")
    lesson_enable.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    lesson_fb = lesson_actions.add_parser("feedback", help="记录经验有效或失效反馈（连续3次失效自动停用）")
    lesson_fb.add_argument("lesson_id")
    lesson_fb.add_argument("--outcome", choices=["success", "failure"], required=True)
    lesson_fb.add_argument("--reason")
    lesson_fb.add_argument("--rule-dir", dest="sub_rule_dir", type=Path, default=None)
    cases = commands.add_parser("cases", help="汇总一个批次的待修复请求、失败现场和探索进度")
    cases.add_argument("run_directory", type=Path)
    teach = commands.add_parser("teach", help="当前Agent逐步驱动手机完成未知目标；每次一个已观察动作，CLI记录页面证据，resume 验收后保存路径")
    teach.add_argument("run_directory", type=Path)
    teach.add_argument("--serial")
    teach.add_argument("--adb")
    actions = teach.add_subparsers(dest="teach_action", required=True)
    for name in ("status", "observe", "launch"):
        actions.add_parser(name)
    tap = actions.add_parser("tap", help="点击一个节点、文字锚点或物理坐标（自动提取语义/模板）")
    tap.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"), help="原始PNG物理坐标，自动提取语义锚点或局部模板")
    swipe = actions.add_parser("swipe", help="滑动；可选锚点作为起点")
    swipe.add_argument("--direction", choices=["up", "down"], required=True)
    swipe.add_argument("--distance", type=float, help="屏幕高度比例 0.05～0.8")
    back = actions.add_parser("back", help="系统返回（当前回答模式和药品阶段禁用）")
    for nav in (tap, swipe, back):
        nav.add_argument("--transient", action="store_true", help="一次性排障动作（如网络重试），仅推进当前现场，不写入可复用路径")
    perception = actions.add_parser("perception", help="绑定页面角色，如 --role question --node resource_id=app:id/q")
    perception.add_argument("--role", required=True)
    interrupt = actions.add_parser("interrupt", help="教一个可复用的弹层/对话框关闭规则并立即保存")
    interrupt.add_argument("--name", required=True, help="如 update_dialog")
    interrupt.add_argument("--detect-node", help="检测目标 attr=value")
    interrupt.add_argument("--detect-ocr", help="检测目标 OCR 正则")
    interrupt.add_argument("--back", action="store_true", help="用系统返回关闭，而不是点击")
    interrupt.add_argument("--entry", choices=list(PLATFORMS), help="没有当前题目时指定应用")
    teach_lesson = actions.add_parser("lesson", help="离线记录当前异常场景的一句话排障经验（默认整题验收后晋升）")
    teach_lesson.add_argument("--note", required=True, help="简短排障经验说明（2～240字）")
    teach_lesson.add_argument("--strategy", default="note",
                              choices=["transient_retry", "bind_role", "register_interrupt", "explore_nav", "icon_template", "ask_user", "note"])
    teach_lesson.add_argument("--match", action="append", default=[], help="触发召回的页面关键字，可重复传参")
    teach_lesson.add_argument("--role")
    teach_lesson.add_argument("--immediate", action="store_true", help="立即写入经验库（如登录/验证码等人工阻塞经验）")
    for command in (tap, swipe, perception, interrupt):
        command.add_argument("--node", help="attr=value，attr 取 text/description/resource_id/class_name")
        command.add_argument("--ocr", help="OCR 文字正则")
        command.add_argument("--region", type=float, nargs=4, metavar=("L", "T", "R", "B"), help="归一化区域 0～1")
        if command is not perception:
            command.add_argument("--offset", type=float, nargs=2, metavar=("X", "Y"))
    verify = commands.add_parser("verify")
    verify.add_argument("run_directory", type=Path)
    status_cmd = commands.add_parser("status", help="离线输出精简批次或多机进度摘要（~300字节，供 Agent 省 token 同步进度）；不连接手机")
    status_cmd.add_argument("run_directory", type=Path)
    log_cmd = commands.add_parser("log", aliases=["logs"], help="离线生成浓缩执行日志或一键导出轻量排障包（省略目录时自动取最新批次）；不连接手机")
    log_cmd.add_argument("run_directory", type=Path, nargs="?", default=None, help="批次或 fleet 目录；省略时自动查找 captures/ 下最新批次")
    log_cmd.add_argument("--entry", choices=list(PLATFORMS), help="仅查看指定入口")
    log_cmd.add_argument("--index", type=int, help="仅查看指定题号（配合 --entry 输出单题逐步里程碑时间线）")
    log_cmd.add_argument("--issues", action="store_true", help="仅输出异常、自愈请求与规则晋升摘要")
    log_cmd.add_argument("--tail", type=int, help="附带最近 N 条关键事件里程碑")
    log_cmd.add_argument("--verbose", action="store_true", help="包含逐帧稳定等高频底层事件")
    log_cmd.add_argument("--export", action="store_true", help="一键打包轻量排障 ZIP（仅含日志、规则与异常/接管关键帧，剔除大体积正常中间截图与交付图）")
    log_cmd.add_argument("-o", "--output", dest="export_output", type=Path, help="配合 --export 指定排障 ZIP 保存路径（默认保存到 captures/debug-<批次名>.zip）")
    log_cmd.add_argument("--no-images", action="store_true", help="配合 --export 仅导出纯文本日志与 XML/JSON（不含 PNG 截图，体积更小）")
    stats = commands.add_parser("stats", help="按阶段统计实际耗时，区分稳定检测、整屏采集和恢复")
    stats.add_argument("run_directory", type=Path)
    extract_cmd = commands.add_parser(
        "extract",
        help="离线从批次（或多机 fleet）已有 XML 与采集期 OCR 直出结构化正文、引用与药品卡（JSONL + CSV，零 API 成本）",
    )
    extract_cmd.add_argument("run_directory", type=Path, nargs="?", default=None, help="批次或 fleet 目录；省略时自动查找 captures/ 下最新批次")
    extract_cmd.add_argument("-o", "--output", dest="extract_output", type=Path, help="结构化文件输出目录（默认写入 <批次目录>/结构化数据）")
    extract_cmd.add_argument("--ocr-fallback", action="store_true", help="对历史缺少保存 OCR 的自绘帧启用本地 CPU RapidOCR 补扫（仍不调用外部 API）")
    commands.add_parser("goals", help="输出内置采集目标、不可降低的验收条件和Agent接管协议")
    commands.add_parser("entries", help="列出采集入口及实际进入方式；不连接手机")
    commands.add_parser("agent-guide", help="读取随包分发的 Agent 采集和异常接管说明；不连接手机")
    setup = commands.add_parser("setup", help="安装或刷新随包分发的采集 Skill（支持任意 --dir 目录或常用 --agent 快捷方式）；不连接手机")
    setup_target = setup.add_mutually_exclusive_group(required=True)
    setup_target.add_argument("--dir", dest="target_dir", type=Path, help="安装到任意 Agent 的 skills 目录（自动创建 geo-collector 子目录，不限特定 Agent）")
    setup_target.add_argument("--agent", choices=list(SUPPORTED_AGENTS), help="常用 Agent 目录快捷方式")
    setup_target.add_argument("--installed", action="store_true", help="刷新常用目录中所有由 geo-collector 托管的已安装 Skill")
    setup.add_argument("--scope", choices=["user", "project"], default="user", help="仅配合 --agent/--installed 使用：默认当前用户；project 仅安装到当前工作目录")
    setup.add_argument("--dry-run", action="store_true", help="只检查目标并返回安装位置，不写文件")
    upgrade = commands.add_parser("upgrade", help="一键通过 uv 更新 CLI 并同步刷新已安装的 Agent Skill；不连接手机")
    upgrade.add_argument("--version", dest="target_version", help="升级到指定版本，如 0.1.3（默认最新）")
    upgrade.add_argument("--mirror", choices=sorted(MIRRORS), help="使用预设 PyPI 镜像（国内推荐 tuna 或 aliyun）")
    upgrade.add_argument("--index-url", help="自定义 PyPI Simple Index 地址")
    upgrade.add_argument("--no-refresh-skills", action="store_true", help="仅升级 CLI，不自动刷新已安装的 Skill")
    upgrade.add_argument("--dry-run", action="store_true", help="只输出将执行的更新命令，不实际修改环境")
    handoff = commands.add_parser("handoff", help="离线读取当前断点的精简现场，不连接手机")
    handoff.add_argument("run_directory", type=Path)
    handoff.add_argument("--limit", type=int, default=24, help="最多返回的节点候选数")
    handoff.add_argument("--query", "-q", help="按关键字或正则检索当前现场节点与OCR行（替代直接读 observation.json）")
    devices = commands.add_parser("devices", help="列出当前连接的所有 ADB 手机及授权状态；不占用设备锁")
    devices.add_argument("--adb", help="指定 adb 路径")
    screen = commands.add_parser("screen", help="打开当前已连接手机的实时同步屏幕（支持多机自动平铺；缺少 scrcpy 时自动下载官方预编译包）")
    screen.add_argument("--serial", help="指定单台手机序列号；默认自动选择唯一已授权设备")
    screen.add_argument("--serials", help="同时打开多台手机并自动平铺：逗号分隔序列号")
    screen.add_argument("--all", dest="all_devices", action="store_true", help="一键打开所有已授权手机的实时同步屏幕并自动平铺")
    screen.add_argument("--adb", help="指定 adb 路径")
    screen.add_argument("--scrcpy", help="指定本地 scrcpy 路径")
    screen.add_argument("--control", action="store_true", help="允许电脑键鼠操控手机（默认只读，避免采集时误触）")
    screen.add_argument("--audio", action="store_true", help="开启手机音频同步（默认关闭）")
    screen.add_argument("--max-size", type=int, default=1080, help="画面长边最大像素，0 表示原始分辨率（默认 1080）")
    screen.add_argument("--max-fps", type=int, default=30, help="最大帧率，0 表示不限（默认 30）")
    screen.add_argument("--window-width", type=int, default=360, help="多机平铺时单个窗口宽度（默认 360）")
    screen.add_argument("--columns", type=int, help="多机平铺时每行最多窗口数（默认最多 4 列）")
    screen.add_argument("--always-on-top", action="store_true", help="投屏窗口置顶")
    screen.add_argument("--title", help="自定义窗口标题")
    screen.add_argument("--background", action="store_true", help="后台拉起投屏窗口后立即返回 JSON")
    screen.add_argument("--no-auto-install", action="store_true", help="未找到 scrcpy 时不自动下载安装")
    screen.add_argument("--install-only", action="store_true", help="仅检查或自动安装 scrcpy，不连接手机或打开窗口")
    screen.add_argument("--force-install", action="store_true", help="强制重新下载官方 scrcpy 到托管缓存目录")
    screen.add_argument("--download-url", help="自定义 scrcpy 压缩包下载地址（仍校验官方 SHA256）")
    screen.add_argument("--mirror-prefix", help="GitHub 下载加速前缀，如 https://ghfast.top/")
    screen.add_argument("--dry-run", action="store_true", help="只检查设备与 scrcpy 命令，不下载也不启动窗口")
    screen_pref = screen.add_mutually_exclusive_group()
    screen_pref.add_argument("--disable", dest="screen_disable", action="store_true", help="永久禁止采集期间（run/resume/retry-failed）自动弹出投屏窗口（离线设置，不干扰正在运行的批次）")
    screen_pref.add_argument("--enable", dest="screen_enable", action="store_true", help="恢复允许采集期间通过 --screen 打开投屏窗口（离线设置）")
    screen_pref.add_argument("--status", dest="screen_status", action="store_true", help="查看当前采集期投屏弹窗的全局开关状态（离线）")
    return root


_QUESTION_HEADERS = {"question", "query", "text", "问题", "题目", "原题", "提问"}
_CATEGORY_HEADERS = {"category", "type", "class", "类别", "分类", "品类", "科室", "场景"}


def _parse_question_file(path: Path, default_category: str = "") -> dict[int, dict[str, str]]:
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8-sig")
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        rows = [row for row in csv.reader(raw.splitlines(), delimiter=delimiter) if any(cell.strip() for cell in row)]
        if not rows:
            return {}
        first = [cell.strip().casefold() for cell in rows[0]]
        q_col = next((i for i, h in enumerate(first) if h in _QUESTION_HEADERS), None)
        c_col = next((i for i, h in enumerate(first) if h in _CATEGORY_HEADERS), None)
        has_header = q_col is not None or c_col is not None
        data_rows = rows[1:] if has_header else rows
        available: dict[int, dict[str, str]] = {}
        for idx, row in enumerate(data_rows, 1):
            if has_header:
                if q_col is None:
                    q_candidates = [i for i in range(len(row)) if i != c_col]
                    q_text = row[q_candidates[0]].strip() if q_candidates else ""
                else:
                    q_text = row[q_col].strip() if q_col < len(row) else ""
                cat = row[c_col].strip() if (c_col is not None and c_col < len(row)) else default_category
            elif len(row) >= 2 and row[1].strip():
                cat, q_text = row[0].strip(), row[1].strip()
            else:
                cat, q_text = default_category, row[0].strip()
            if q_text:
                item = {"text": q_text}
                if cat:
                    item["category"] = cat
                available[idx] = item
        return available
    available = {}
    for i, text in enumerate(raw.splitlines(), 1):
        stripped = text.strip()
        if stripped:
            item = {"text": stripped}
            if default_category:
                item["category"] = default_category
            available[i] = item
    return available


def questions(args):
    if bool(args.questions_file) == bool(args.question):
        raise ValueError("--questions-file 与 --question 必须二选一")
    default_category = (getattr(args, "category", None) or "").strip()
    if args.questions_file:
        available = _parse_question_file(args.questions_file, default_category=default_category)
    else:
        text = args.question.strip()
        item = {"text": text}
        if default_category:
            item["category"] = default_category
        available = {1: item} if text else {}
    selected = list(available) if not args.question_index else list(dict.fromkeys(int(i) for i in args.question_index.split(",")))
    if not selected or any(i not in available for i in selected):
        raise ValueError("题号不存在或题目文件为空")
    return [{"index": i, **available[i]} for i in selected]


def new_run(args):
    from .goals import CONTRACT
    items = questions(args)
    if args.capture_current_answer and (len(items) != 1 or len(args.entry) != 1):
        raise ValueError("当前回答模式必须明确指定一个入口和一道已有问题")
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("batch_%Y%m%d-%H%M%S")
    serial_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.serial).strip("_")[:24] if args.serial else ""
    candidates = [stamp]
    if serial_slug:
        candidates.append(f"{stamp}_{serial_slug}")
    candidates.extend(f"{stamp}_{idx}" for idx in range(2, 100))
    directory = None
    for name in candidates:
        candidate = output_root / name
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            directory = candidate
            break
        except FileExistsError:
            continue
    if directory is None:
        raise RuntimeError(f"无法在 {output_root} 创建唯一批次目录")
    rule_root = (args.rule_dir or Path(".geo-collector")).resolve()
    teach = list(args.teach)
    if args.learn:
        teach.extend("page.perception." + entry for entry in args.entry)
        if not args.capture_current_answer:
            from .platforms import PLATFORMS
            teach.extend(
                f"{entry}.{getattr(PLATFORMS[entry], 'SESSION_STEP_KIND', 'open_search')}"
                for entry in args.entry
            )
    from .platforms import qianwen as _qianwen
    qianwen_mode = _qianwen.normalize_mode(getattr(args, "qianwen_mode", "fast"))
    max_repairs = getattr(args, "max_repairs_per_task", None)
    if max_repairs is not None and max_repairs < 1:
        raise ValueError("max-repairs-per-task 必须大于等于 1")
    state = {"artifact_layout_version": 1, "goal_contract_version": CONTRACT["version"], "business_flow_version": 4,
             "status": "running", "created_at": time.time(),
             "mode": "current" if args.capture_current_answer else "batch", "serial": args.serial,
             "continue_on_error": bool(getattr(args, "continue_on_error", False)),
             **({"max_repairs_per_task": int(max_repairs)} if max_repairs is not None else {}),
             **({"qianwen_mode": qianwen_mode} if "qianwen" in args.entry else {}),
             "entries": list(dict.fromkeys(args.entry)), "questions": items, "cursor": 0,
             "rule_root": str(rule_root), "agent_requests": 0, "teach": teach,
             "tasks": [{"entry": entry, **item, "status": "pending", "phase": "start"}
                       for entry in dict.fromkeys(args.entry) for item in items]}
    write_json(directory / "调试产物" / "run.json", state)
    return directory, state


def _parse_plan_arg(raw: str) -> dict:
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"内联修复方案 JSON 格式无效：{exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("内联修复方案 JSON 必须是对象")
        return parsed
    return read_json(Path(raw))


def _recent_task_medians(directory: Path, completed_keys: list[tuple[str, int]]) -> tuple[float | None, dict[str, float]]:
    events_file = directory / "调试产物" / "events.jsonl"
    if not completed_keys or not events_file.is_file():
        return None, {}
    task_active: dict[tuple[str, int], float] = {}
    prev_ts: float | None = None
    prev_key: tuple[str, int] | None = None
    try:
        with events_file.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                ts = row.get("time")
                if not isinstance(ts, (int, float)):
                    continue
                key = (str(row.get("entry") or ""), int(row.get("question_index") or 0))
                if prev_ts is not None and ts >= prev_ts:
                    dt = ts - prev_ts
                    if dt <= 60.0:
                        target = key if (key[0] and key[1] > 0) else prev_key
                        if target and target[0] and target[1] > 0:
                            task_active[target] = task_active.get(target, 0.0) + dt
                prev_ts = ts
                if key[0] and key[1] > 0:
                    prev_key = key
    except OSError:
        return None, {}
    samples: list[float] = []
    entry_samples: dict[str, list[float]] = {}
    for key in completed_keys:
        val = task_active.get(key, 0.0)
        if val > 0.0:
            samples.append(val)
            entry_samples.setdefault(key[0], []).append(val)
    if not samples:
        return None, {}
    overall = round(statistics.median(samples[-20:]), 1)
    per_entry = {entry: round(statistics.median(vals[-20:]), 1) for entry, vals in entry_samples.items() if vals}
    return overall, per_entry


def status_run(directory):
    from .setup import package_version

    directory = Path(directory).resolve()
    state = read_json(directory / "调试产物" / "run.json")
    tasks = state.get("tasks", [])
    by_entry = {}
    current = None
    completed_keys: list[tuple[str, int]] = []
    seen_completed: set[tuple[str, int]] = set()
    captured = entry_not_found = pending = failed = needs_repair = 0
    for task in tasks:
        entry = task.get("entry", "unknown")
        bucket = by_entry.setdefault(entry, {"total": 0, "captured": 0, "entry_not_found": 0, "pending": 0, "failed": 0, "needs_repair": 0})
        bucket["total"] += 1
        st = task.get("status")
        outcome = task.get("outcome")
        if st == "complete":
            if isinstance(task.get("index"), int):
                k = (entry, task["index"])
                if k not in seen_completed:
                    seen_completed.add(k)
                    completed_keys.append(k)
            if outcome == "entry_not_found":
                entry_not_found += 1
                bucket["entry_not_found"] += 1
            else:
                captured += 1
                bucket["captured"] += 1
        elif st == "failed":
            failed += 1
            bucket["failed"] += 1
        elif st == "needs_repair":
            needs_repair += 1
            bucket["needs_repair"] += 1
            if current is None:
                current = {"entry": entry, "index": task.get("index"), "text": task.get("text"), "phase": task.get("phase"), "status": st}
        else:
            pending += 1
            bucket["pending"] += 1
            if st == "running" and current is None:
                current = {"entry": entry, "index": task.get("index"), "text": task.get("text"), "phase": task.get("phase"), "status": st}
    now = state.get("finished_at") or time.time()
    created = state.get("created_at")
    elapsed = round(max(0.0, now - created), 1) if isinstance(created, (int, float)) else None
    median_sec, entry_medians = _recent_task_medians(directory, completed_keys)
    remaining = pending + needs_repair
    if remaining == 0:
        eta_minutes = 0.0
    elif median_sec is not None:
        eta_seconds = 0.0
        for entry, bucket in by_entry.items():
            entry_rem = bucket["pending"] + bucket["needs_repair"]
            entry_med = entry_medians.get(entry)
            if entry_med is not None:
                bucket["median_task_seconds"] = entry_med
                bucket["eta_minutes"] = round(entry_rem * entry_med / 60.0, 1)
            if entry_rem > 0:
                eta_seconds += entry_rem * (entry_med if entry_med is not None else median_sec)
        eta_minutes = round(eta_seconds / 60.0, 1)
    else:
        eta_minutes = None
    if remaining == 0:
        for entry, bucket in by_entry.items():
            entry_med = entry_medians.get(entry)
            if entry_med is not None:
                bucket["median_task_seconds"] = entry_med
                bucket["eta_minutes"] = 0.0
    return {
        "mode": "batch",
        "version": package_version(),
        "run_directory": str(directory),
        "status": state.get("status"),
        "serial": state.get("serial"),
        "continue_on_error": bool(state.get("continue_on_error", False)),
        "elapsed_seconds": elapsed,
        "median_task_seconds": median_sec,
        "eta_minutes": eta_minutes,
        "total": len(tasks),
        "done": captured + entry_not_found,
        "captured": captured,
        "entry_not_found": entry_not_found,
        "pending": pending,
        "failed": failed,
        "needs_repair": needs_repair,
        "agent_requests": state.get("agent_requests", 0),
        "pending_request": state.get("pending_request"),
        "current": current,
        "by_entry": by_entry,
    }


def verify_run(directory):
    from PIL import Image
    from .capture import verify_capture_images
    directory = Path(directory).resolve()
    state = read_json(directory / "调试产物" / "run.json")
    problems = []
    if state.get("status") != "complete":
        problems.append(f"批次状态为 {state.get('status')}")
    tasks = state.get("tasks", [])
    expected = {(entry, item["index"], item["text"]) for entry in state.get("entries", []) for item in state.get("questions", [])}
    actual = [(task["entry"], task["index"], task["text"]) for task in tasks]
    if not expected or set(actual) != expected or len(actual) != len(expected):
        problems.append("任务列表为空、重复或缺少所选题目")
    delivery = directory / "交付图片"
    for file in delivery.rglob("*") if delivery.exists() else []:
        if file.is_file() and file.name != ".DS_Store" and file.suffix.lower() != ".png":
            problems.append(f"交付目录出现非PNG：{file.name}")
    captured = entry_not_found = 0
    for task in state.get("tasks", []):
        prefix = f"{task['entry']}/{task['index']:03d}"
        if task.get("status") != "complete":
            problems.append(f"{prefix} 未完成")
            continue
        outcome = task.get("outcome", "captured")
        if outcome == "entry_not_found":
            from .device import parse_nodes
            from .recovery import load_observation

            entry_not_found += 1
            platform = PLATFORMS.get(task.get("entry"))
            if platform is None or not platform.REENTER_SUPPORTED:
                problems.append(f"{prefix} 当前平台不支持无入口终态")
                continue
            result_file = directory / "调试产物" / prefix / "entry-not-found.json"
            if not result_file.exists():
                problems.append(f"{prefix} 缺少entry-not-found.json")
                continue
            result = read_json(result_file)
            recorded_result = task.get("result")
            if not isinstance(recorded_result, str) or Path(recorded_result).resolve() != result_file.resolve():
                problems.append(f"{prefix} 无入口结果路径不匹配")
            if (result.get("entry"), result.get("index"), result.get("question")) != (task["entry"], task["index"], task["text"]):
                problems.append(f"{prefix} 无入口元数据题目身份不匹配")
            if (result.get("status"), result.get("outcome")) != ("complete", "entry_not_found"):
                problems.append(f"{prefix} 无入口结果不是正常终态")
            for key in ("search_query_confirmed", "search_results_confirmed", "scan_complete"):
                if result.get(key) is not True:
                    problems.append(f"{prefix} {key} 未验证")
            if result.get("platform_entry_found") is not False:
                problems.append(f"{prefix} 无入口结果与入口证据冲突")
            scope = result.get("scan_scope", {})
            if not isinstance(scope, dict):
                problems.append(f"{prefix} 入口扫描范围格式错误")
                scope = {}
            maximum, checked = scope.get("max_viewports"), scope.get("viewports_checked")
            first_screen = scope.get("type") == "first_screen"
            if not first_screen and task["entry"] != "douyin":
                problems.append(f"{prefix} 当前平台仅接受首屏入口检查")
                continue
            expected_maximum = 1 if first_screen else 5
            paths = result.get("observation_paths", [])
            if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
                problems.append(f"{prefix} 入口扫描观察路径格式错误")
                paths = []
            if (type(maximum) is not int or maximum != expected_maximum or type(checked) is not int
                    or not 1 <= checked <= expected_maximum
                    or not 1 <= len(paths) <= expected_maximum * 2 - 1):
                problems.append(f"{prefix} 入口扫描范围证据不完整")
            scan_root = result_file.parent / "entry-scan"
            loaded = []
            for ordinal, path in enumerate(paths, 1):
                observation = Path(path).resolve()
                if (observation != (scan_root / f"{ordinal:03d}").resolve()
                        or not all((observation / name).is_file() for name in ("screen.png", "screen.xml", "observation.json"))):
                    problems.append(f"{prefix} 入口扫描观察文件缺失或路径非法")
                    continue
                try:
                    item = load_observation(observation)
                    if (observation / "screen.xml").read_bytes().decode("utf-8") != item.xml:
                        raise ValueError("层级文件与观察记录不一致")
                    recorded_nodes = item.nodes
                    item.nodes = parse_nodes(item.xml)
                    for recorded in recorded_nodes:
                        role = recorded.get("collector_role")
                        matches = [node for node in item.nodes if role
                                   and tuple(node.get("bounds", ())) == tuple(recorded.get("bounds", ()))
                                   and all(node.get(key) == recorded.get(key)
                                           for key in ("text", "description", "resource_id", "class_name", "package"))]
                        if len(matches) == 1:
                            matches[0]["collector_role"] = role
                    with Image.open(observation / "screen.png") as picture:
                        if picture.format != "PNG":
                            raise ValueError("现场截图并非PNG")
                        picture.verify()
                    if not platform.search_results_ready(item, task["text"]):
                        raise ValueError("现场不是当前完整原题的搜索结果")
                    if first_screen and not platform.results_loaded(item, task["text"]):
                        raise ValueError("首屏结果尚未加载完成，不能确认无入口")
                    if platform.brand_entry_defaults(item) or platform.platform_entry_visible(item):
                        raise ValueError("现场仍包含小荷入口证据")
                    loaded.append(item)
                except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
                    problems.append(f"{prefix} 入口扫描观察无效：{error}")
            if len(loaded) == len(paths) and loaded:
                try:
                    progress = platform.scan_progress(loaded, maximum=expected_maximum)
                    if (checked != progress["viewports_checked"]
                            or scope.get("limit_reached") is not progress["limit_reached"]
                            or scope.get("end_confirmed") is not progress["end_confirmed"]
                            or not (progress["limit_reached"] or progress["end_confirmed"])):
                        problems.append(f"{prefix} 入口扫描范围与原始画面不一致")
                except ValueError as error:
                    problems.append(f"{prefix} 入口扫描顺序无效：{error}")
            task_delivery = delivery / prefix
            if task.get("answer") or (task_delivery.exists() and any(
                    file.is_file() and file.name != ".DS_Store" for file in task_delivery.rglob("*"))):
                problems.append(f"{prefix} 无入口任务不应包含正式回答图片")
            continue
        if outcome != "captured":
            problems.append(f"{prefix} 未知业务结果 {outcome}")
            continue
        captured += 1
        result_file = directory / "调试产物" / prefix / "answer.json"
        if not result_file.exists():
            problems.append(f"{prefix} 缺少answer.json")
            continue
        result = read_json(result_file)
        if (result.get("entry"), result.get("index"), result.get("question")) != (task["entry"], task["index"], task["text"]):
            problems.append(f"{prefix} 回答元数据题目身份不匹配")
        if task["entry"] == "douyin-direct":
            from .platforms import douyin_direct
            proof = douyin_direct.submission_evidence(task, directory)
            if proof is None or result.get("direct_submission") != proof:
                problems.append(f"{prefix} 缺少与本题一致的原始发送身份证据")
        for key in ("question_confirmed", "citations_checked", "completion_confirmed", "end_confirmed", "occlusion_checked"):
            if result.get(key) is not True:
                problems.append(f"{prefix} {key} 未验证")
        for seam in result.get("seams", []):
            if seam.get("verified") is not True:
                problems.append(f"{prefix} 有未验证接缝")
        frame_count = result.get("frame_count", 0)
        if type(frame_count) is not int or frame_count < 1 or len(result.get("seams", [])) != frame_count - 1:
            problems.append(f"{prefix} 原始帧或接缝记录不完整")
        if not isinstance(result.get("citations_found"), bool) or (result.get("citations_found") and result.get("citations_expanded") is not True):
            problems.append(f"{prefix} 引用资料未证明展开")
        citation_details = result.get("citation_details")
        if task["entry"] == "douyin-direct" and result.get("citations_found"):
            if not isinstance(citation_details, dict) or citation_details.get("complete") is not True:
                problems.append(f"{prefix} 抖音小程序参考文献详情未完整采集")
        if isinstance(citation_details, dict) and citation_details.get("present"):
            cd_paths = citation_details.get("image_paths", [])
            if not cd_paths or not set(cd_paths).issubset(result.get("image_paths", [])):
                problems.append(f"{prefix} 参考文献详情交付图片缺失")
        citation_sheet = result.get("citation_sheet")
        if citation_sheet is not None:
            if not isinstance(citation_sheet, dict) or citation_sheet.get("complete") is not True or citation_sheet.get("end_confirmed") is not True:
                problems.append(f"{prefix} 参考资料底栏采集不完整")
            else:
                cs_count = citation_sheet.get("frame_count", 0)
                cs_seams = citation_sheet.get("seams", [])
                if type(cs_count) is not int or cs_count < 1 or len(cs_seams) != cs_count - 1 or any(s.get("verified") is not True for s in cs_seams):
                    problems.append(f"{prefix} 参考资料底栏原始帧或接缝记录不完整")
                if not citation_sheet.get("image_paths") or not set(citation_sheet["image_paths"]).issubset(result.get("image_paths", [])):
                    problems.append(f"{prefix} 参考资料底栏交付图片缺失")
        products = result.get("products", {})
        if not isinstance(products.get("present"), bool) or products.get("complete") is not True:
            problems.append(f"{prefix} 参考药品检查不完整")
        if products.get("present"):
            for key in ("first_item_confirmed", "end_confirmed", "images_ready", "seams_verified"):
                if products.get(key) is not True:
                    problems.append(f"{prefix} 参考药品 {key} 未验证")
        paths = result.get("image_paths", [])
        if products.get("present") and products.get("mode") == "drawer":
            count = products.get("frame_count", 0)
            product_seams = products.get("seams", [])
            if type(count) is not int or count < 1 or len(product_seams) != count - 1 or any(item.get("verified") is not True for item in product_seams):
                problems.append(f"{prefix} 药品原始帧或接缝记录不完整")
            if not products.get("image_paths") or not set(products["image_paths"]).issubset(paths):
                problems.append(f"{prefix} 药品交付图片缺失")
        if not paths:
            problems.append(f"{prefix} 没有交付图片")
        for path in paths:
            image_path = Path(path).resolve()
            if not image_path.is_relative_to(delivery / prefix) or image_path.suffix != ".png":
                problems.append(f"{prefix} 正式图片路径不合法")
                continue
            try:
                with Image.open(image_path) as picture:
                    if picture.format != "PNG":
                        raise ValueError("文件并非PNG")
                    picture.verify()
            except (OSError, ValueError):
                problems.append(f"{prefix} PNG不可读")
        try:
            verify_capture_images(result, result_file.parent, delivery / prefix)
        except (OSError, TypeError, ValueError) as error:
            problems.append(f"{prefix} 原始帧与交付图片验收失败：{error}")
    return {"complete": not problems, "tasks": len(state.get("tasks", [])),
            "captured": captured, "entry_not_found": entry_not_found,
            "agent_requests": state.get("agent_requests", 0), "recovery_actions": len(state.get("recovery_actions", [])),
            "goal_exploration_steps": state.get("goal_exploration_steps", 0), "goal_route_replay_steps": state.get("goal_route_replay_steps", 0),
            "problems": problems, "run_directory": str(directory)}


def execute(args):
    if args.command == "agent-guide":
        from .setup import agent_guide
        return {"format": "markdown", "guide": agent_guide()}
    if args.command == "setup":
        from .setup import install_skill, refresh_installed_skills
        if args.installed:
            return refresh_installed_skills(scope=args.scope, dry_run=args.dry_run)
        return install_skill(args.agent, target_dir=args.target_dir, scope=args.scope, dry_run=args.dry_run)
    if args.command == "upgrade":
        from .setup import upgrade_cli
        return upgrade_cli(target_version=args.target_version, index_url=args.index_url, mirror=args.mirror,
                           dry_run=args.dry_run, refresh_skills=not args.no_refresh_skills)
    if args.command == "entries":
        from .platforms import ENTRY_LABELS
        from .setup import package_version
        return {"version": package_version(),
                "entries": [{"id": key, "name": ENTRY_LABELS[key], "package": platform.PACKAGE,
                             "default_selected": key in {"xiaohe", "douyin"}}
                            for key, platform in PLATFORMS.items()]}
    if args.command == "handoff":
        from .handoff import handoff_summary
        return handoff_summary(args.run_directory, limit=args.limit, query=args.query)
    if args.command == "goals":
        from .goals import CONTRACT, ROLES
        return {**CONTRACT, "roles": sorted(ROLES),
                "layout_roles": ["answer_container", "product_list", "product_images", "exclude_band"],
                "explore_example": {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "description", "value": "更多"}}], "explore": True},
                "perception_example": {"perception": {"question": {"kind": "node", "attr": "resource_id", "value": "example:id/question"}}},
                "exclude_band_example": {"layout": {"role": "exclude_band", "edge": "top", "margin_fraction": 0.04,
                                                    "target": {"kind": "ocr", "pattern": "^AI生成非医疗诊断"}}}}
    if args.command == "stats":
        directory = args.run_directory.resolve()
        state = read_json(directory / "调试产物" / "run.json")
        values = {}
        with (directory / "调试产物" / "events.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if isinstance(row.get("seconds"), (int, float)):
                    values.setdefault(row["event"], []).append(row["seconds"])
        result = {"timings": {key: {"samples": len(items), "median_seconds": round(statistics.median(items), 3)} for key, items in values.items()},
                  "agent_requests": state.get("agent_requests", 0), "recovery_actions": len(state.get("recovery_actions", []))}
        return result
    if args.command == "repair":
        raw_plan = getattr(args, "plan_json", None) if getattr(args, "plan_json", None) is not None else args.plan
        return submit_repair(args.request, point=args.point, plan=_parse_plan_arg(raw_plan) if raw_plan is not None else None,
                             sha256=args.sha256, candidate=args.candidate, role=args.role, preview=args.preview)
    if args.command == "rules":
        root = getattr(args, "sub_rule_dir", None) or args.rule_dir or Path(".geo-collector")
        store = RuleStore(root)
        sub = getattr(args, "rule_action", None) or "list"
        if sub == "list":
            return {"rules": store.health()}
        if sub == "export":
            pkgs = set(args.package) if args.package else None
            return store.export_bundle(args.bundle, include_lessons=not args.no_lessons, packages=pkgs)
        if sub == "import":
            return store.import_bundle(args.bundle, include_lessons=not args.no_lessons, replace=args.replace)
        if sub == "profile-show":
            entries = [args.entry] if args.entry else list(PLATFORMS)
            return {"profiles": {ent: store.get_profile(ent) for ent in entries}}
        if sub == "profile-set":
            parsed = _parse_plan_arg(args.profile_json)
            payload = parsed.get("profile") if set(parsed) == {"profile"} and isinstance(parsed.get("profile"), dict) else parsed
            return store.set_profile(args.entry, payload, app_version=args.app_version)
        raise ValueError(f"未知规则操作 {sub}")
    if args.command == "lessons":
        from .lessons import LessonStore
        root = getattr(args, "sub_rule_dir", None) or args.rule_dir or Path(".geo-collector")
        store = LessonStore(root)
        sub = args.lesson_action or "list"
        if sub == "list":
            include_all = bool(args.include_inactive or getattr(args, "sub_include_inactive", False))
            return {"lessons": store.list(include_inactive=include_all), "file": str(store.file)}
        if sub == "add":
            saved = store.add({
                "entry": args.entry or "",
                "package": args.package or "",
                "step": args.step or "",
                "activity": args.activity or "",
                "match_texts": args.match,
                "strategy": args.strategy,
                "role": args.role,
                "note": args.note,
                "source": args.source,
            })
            return {"lesson": saved, "file": str(store.file)}
        if sub == "disable":
            return {"lesson": store.disable(args.lesson_id, reason=args.reason)}
        if sub == "enable":
            return {"lesson": store.enable(args.lesson_id)}
        if sub == "feedback":
            updated = store.record_outcome(args.lesson_id, success=args.outcome == "success", reason=args.reason)
            if updated is None:
                raise ValueError(f"未找到经验记录：{args.lesson_id}")
            return {"lesson": updated}
        raise ValueError(f"未知经验操作 {sub}")
    if args.command == "teach" and args.teach_action == "lesson":
        from .teach import record_run_lesson
        return record_run_lesson(args.run_directory, note=args.note, strategy=args.strategy,
                                 match_texts=args.match, role=args.role, immediate=args.immediate)
    if args.command == "cases":
        from .teach import list_cases
        return list_cases(args.run_directory)
    if args.command == "devices":
        from .screen import list_adb_devices
        adb_path, entries = list_adb_devices(adb=args.adb)
        return {"adb": adb_path, "devices": entries, "ready_count": sum(1 for item in entries if item["ready"])}
    if args.command == "status":
        from .fleet import is_fleet_directory, status_fleet
        if is_fleet_directory(args.run_directory):
            return status_fleet(args.run_directory)
        return status_run(args.run_directory)
    if args.command in {"log", "logs"}:
        from .log_summary import export_log_bundle, resolve_log_target, summarize_run_log
        target = resolve_log_target(args.run_directory)
        if args.export or args.export_output is not None:
            return export_log_bundle(target, output=args.export_output, include_images=not args.no_images)
        return summarize_run_log(
            target,
            entry=args.entry,
            index=args.index,
            issues_only=args.issues,
            tail=args.tail,
            verbose=args.verbose,
        )
    if args.command == "verify":
        from .fleet import is_fleet_directory, verify_fleet
        if is_fleet_directory(args.run_directory):
            return verify_fleet(args.run_directory)
        return verify_run(args.run_directory)
    if args.command == "extract":
        from .extract import extract_run
        from .log_summary import resolve_log_target
        target = resolve_log_target(args.run_directory)
        return extract_run(target, output_dir=args.extract_output, ocr_fallback=bool(args.ocr_fallback))
    if args.command == "screen":
        from .screen import get_capture_screen_preference, run_screen_command, set_capture_screen_preference
        if getattr(args, "screen_disable", False):
            return set_capture_screen_preference(False)
        if getattr(args, "screen_enable", False):
            return set_capture_screen_preference(True)
        if getattr(args, "screen_status", False):
            return get_capture_screen_preference()
        return run_screen_command(
            serial=args.serial,
            serials=args.serials,
            all_devices=args.all_devices,
            adb=args.adb,
            scrcpy_path=args.scrcpy,
            control=args.control,
            audio=args.audio,
            max_size=args.max_size,
            max_fps=args.max_fps,
            window_width=args.window_width,
            columns=args.columns,
            always_on_top=args.always_on_top,
            title=args.title,
            background=args.background,
            auto_install=not args.no_auto_install,
            install_only=args.install_only,
            force_install=args.force_install,
            download_url=args.download_url,
            mirror_prefix=args.mirror_prefix,
            dry_run=args.dry_run,
        )
    if args.command == "run" and (getattr(args, "all_devices", False) or getattr(args, "serials", None)):
        from .fleet import run_fleet
        return run_fleet(args)
    if args.command == "resume":
        from .fleet import is_fleet_directory, resume_fleet
        if is_fleet_directory(args.run_directory):
            return resume_fleet(args, args.run_directory)
    if args.command == "retry-failed":
        from .fleet import is_fleet_directory, retry_failed_fleet
        if is_fleet_directory(args.run_directory):
            return retry_failed_fleet(args, args.run_directory)
    from .device import Device
    directory, state, retried_tasks = None, None, None
    if args.command == "run":
        directory, state = new_run(args)
    elif args.command in {"resume", "recover", "teach", "retry-failed"}:
        directory = args.run_directory.resolve()
        state = read_json(directory / "调试产物" / "run.json")
        if args.serial and state.get("serial") and args.serial != state["serial"]:
            raise ValueError("不能在另一台手机恢复未完成的会话，请新建批次")
        if getattr(args, "rule_dir", None) and args.rule_dir.resolve() != Path(state["rule_root"]):
            raise ValueError("恢复必须使用原规则库")
        if args.command == "retry-failed":
            from .workflow import prepare_retry_failed
            retried_tasks = prepare_retry_failed(directory, state)
            if not retried_tasks:
                return {**verify_run(directory), "retried": []}
    rule_root = Path(state["rule_root"]) if state else (args.rule_dir or Path(".geo-collector")).resolve()
    lease_key = args.serial or (state or {}).get("serial") or "phone-control"
    with DeviceLease(Path.home() / ".cache" / "geo-collector", lease_key):
        device = Device(serial=args.serial or (state or {}).get("serial"), adb=args.adb)
        try:
            if args.command in {"doctor", "inspect"}:
                observation = device.observe(ocr=True)
                save_observation(args.output.resolve(), observation)
                return {"serial": device.serial, "package": observation.package, "activity": observation.activity,
                        "logical_size": observation.logical_size, "physical_size": observation.physical_size,
                        "nodes": len(observation.nodes), "ocr_lines": len(observation.texts),
                        "sha256": hashlib.sha256(observation.png).hexdigest(), "observation": str(args.output.resolve())}
            if args.command == "teach":
                from .teach import teach
                if state.get("serial") and state["serial"] != device.serial:
                    raise ValueError("不能在另一台手机上教学当前批次")
                return teach(device, RuleStore(rule_root), directory, args)
            if args.wait_timeout < 0:
                raise ValueError("wait-timeout不能小于0")
            from .workflow import run_questions
            state["serial"] = device.serial
            write_json(directory / "调试产物" / "run.json", state)
            print(json.dumps({"event": "run_opened", "run_directory": str(directory)}, ensure_ascii=False), file=sys.stderr, flush=True)
            from .screen import resolve_capture_screen_mode
            screen_mode, screen_suppressed = resolve_capture_screen_mode(args)
            if screen_suppressed:
                print(
                    json.dumps({"event": "screen_mirror_skipped", "reason": screen_suppressed}, ensure_ascii=False),
                    file=sys.stderr,
                    flush=True,
                )
            if screen_mode != "off":
                from .screen import screen_mirror
                win = getattr(args, "screen_window", None)
                mirror_ctx = screen_mirror(
                    serial=device.serial,
                    adb_path=device.adb,
                    scrcpy_path=getattr(args, "scrcpy", None),
                    control=(screen_mode == "control"),
                    window_x=win[0] if win else None,
                    window_y=win[1] if win else None,
                    window_width=win[2] if win else None,
                    log_file=directory / "调试产物" / "screen.log",
                )
            else:
                mirror_ctx = nullcontext()
            with mirror_ctx:
                if args.command == "recover":
                    from .workflow import recover_current
                    recover_current(device, RuleStore(rule_root), directory, state, args.action, args.reason)
                store = RuleStore(rule_root)

                run_questions(device, store, directory, state,
                              wait=args.wait_timeout if args.repair == "wait" else 0,
                              teach=sorted(set(args.teach) | set(state.get("teach", []))),
                              continue_on_error=(True if getattr(args, "continue_on_error", False)
                                                 else (False if args.command == "retry-failed" else None)),
                              max_repairs_per_task=getattr(args, "max_repairs_per_task", None))
                verified = verify_run(directory)
                return {**verified, "retried": retried_tasks} if retried_tasks is not None else verified
        finally:
            device.close()


def main(argv=None):
    if sys.platform == "win32":
        # Redirected streams otherwise use the system code page on Windows.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    try:
        args = parser().parse_args(argv)
        with event_output(getattr(args, "events", False)):
            result = execute(args)
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)
        if result.get("status") == "needs_repair":
            return 20
        return 1 if result.get("complete") is False else 0
    except NeedsRepair as error:
        file = Path(error.request)
        handoff = {"status": "needs_repair", "request": error.request, "exit_code": 20}
        if file.is_file():
            request = read_json(file)
            if request.get("run_directory") and request.get("sha256"):
                try:
                    from .handoff import handoff_summary
                    summary = handoff_summary(request["run_directory"], limit=16)
                    if summary.get("pending"):
                        handoff.update(summary)
                except Exception:
                    pass
                handoff.update(status="needs_repair", request=str(file), exit_code=20,
                               next=["handoff", request["run_directory"]],
                               preview=["repair", str(file), "--sha256", request["sha256"], "--preview"],
                               finish=["verify", request["run_directory"]])
        print(json.dumps(handoff, ensure_ascii=False, separators=(",", ":")), flush=True)
        return 20
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
