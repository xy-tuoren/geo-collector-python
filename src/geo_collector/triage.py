"""Deterministic pre-AI failure triage for paused handoff scenes.

Separates scenes that require human intervention (login, captcha, risk control,
lockscreen) or simple transient retries from true UI drift so the host Agent
does not waste turns guessing.
"""
from __future__ import annotations

import re


# Android profile screens often contain "author". Only authorization uses that prefix.
_AUTH_ACTIVITY = re.compile(
    r"(?:^|[.$_])(?:login|signin|auth(?!or)|authori[sz]|captcha|secverify|riskcontrol|accountlogin|passport)",
    re.IGNORECASE,
)
_AUTH_UI = re.compile(
    r"^(?:请先?|立即|一键|手机号|短信|密码|本机号码一键)?登录(?:注册)?$"
    r"|^获取验证码$"
    r"|^请输入(?:手机号|验证码)$"
    r"|^(?:安全|人机|滑动|拖动滑块|拼图)验证$"
    r"|^向右滑动(?:完成)?拼图$"
    r"|^请完成安全验证$"
    r"|^账号(?:异常|受限|已退出登录)$"
    r"|^滑动验证$"
)
_LOCK_UI = re.compile(r"keyguard|lockscreen|bouncer|输入锁屏密码|滑动解锁|绘制解锁图案", re.I)
_TRANSIENT_ENV = re.compile(
    r"-10009|网络(?:错误|异常|不给力|连接失败|不可用)|加载失败|请稍后重试|暂无网络|服务器开小差|请求超时|连接超时"
    r"|和\s*Kimi\s*聊天的人太多了|订阅会员可进入优先队列|当前(?:排队|访问|使用)人数过多"
)
_RETRY_BUTTON = re.compile(r"^(?:点击|请|重新|刷新)?重试$|^重新加载$|^点击刷新$")
_DETECTOR_HINT = re.compile(r"接缝|原图像素|药图|药品图片|初始首项|视口|布局容器|缺页|未通过完整性")


def account_control(label):
    return bool(_AUTH_UI.fullmatch(label))


def _personal_signals(observation):
    """Require a challenge, not an optional sign-in link or a word in a question."""
    package, activity = observation.get("package"), observation.get("activity") or ""
    if _AUTH_ACTIVITY.search(activity):
        return [f"auth_activity:{activity.rsplit('.', 1)[-1]}"]
    if package == "com.android.systemui" and _LOCK_UI.search(activity):
        return ["system_lock"]
    nodes = [n for n in observation.get("nodes", ()) if n.get("package") in (None, "", package)]
    labels = {str(n.get(key) or "").strip() for n in nodes if not n.get("class_name", "").endswith("EditText")
              for key in ("text", "description")}
    # Never wake lazy OCR on normal runs. A saved OCR-only challenge is still useful.
    if not nodes:
        labels.update(line["text"].strip() for line in observation.get("texts", ()) if line.get("confidence", 0) >= .90)
    challenge = sorted(label for label in labels if account_control(label)
                       and (label == "请先登录" or "登录" not in label and label != "获取验证码"))
    if not challenge and "获取验证码" in labels and any(account_control(s) and "登录" in s for s in labels):
        challenge = ["获取验证码"]
    return [f"auth_ui:{label}" for label in challenge[:4]]


def personal_screen(scene):
    """An active login/verification window can still expose the old chat tree."""
    return bool(_personal_signals(scene if isinstance(scene, dict) else vars(scene)))


def navigation_loading(scene, *, before=None):
    if any(n.get("package") in ("", None, scene.package) and (
        n.get("class_name", "").endswith("ProgressBar")
        or re.fullmatch(r"(?:正在)?加载中[.。…]*", n.get("text") or n.get("description") or ""))
        for n in scene.nodes):
        return True
    if before is None:
        return False

    def has_controls(frame):
        return any(n.get("package") in ("", None, frame.package) and n.get("enabled", True)
                   and (n.get("clickable") or n.get("class_name", "").endswith("EditText")) for n in frame.nodes)

    # Some Android transitions keep the Activity and IDs but withdraw all controls.
    return not has_controls(scene) and has_controls(before)


def _short_labels(observation: dict, *, limit_len: int = 32) -> list[str]:
    package = observation.get("package", "")
    labels: list[str] = []
    seen: set[str] = set()
    for node in observation.get("nodes", []):
        if node.get("package", "") not in ("", None, package):
            continue
        for attr in ("text", "description"):
            raw = str(node.get(attr) or "").strip()
            if raw and len(raw) <= limit_len and raw not in seen:
                seen.add(raw)
                labels.append(raw)
    for line in observation.get("texts", []):
        if line.get("confidence", 0) < .78:
            continue
        raw = str(line.get("text") or "").strip()
        if raw and len(raw) <= limit_len and raw not in seen:
            seen.add(raw)
            labels.append(raw)
    return labels


def classify_failure(request: dict, observation: dict, candidates: list[dict] | None = None, *, uncertain: bool = False) -> dict:
    """Recommend diagnosis only. A diagnosis must never grant action permission."""
    step = str(request.get("step") or "")
    activity = str(observation.get("activity") or "")
    package = str(observation.get("package") or "")
    expected_package = str(request.get("package") or "")
    reason = str(request.get("reason") or "")
    missing = [str(item) for item in (request.get("missing_evidence") or []) if item]
    short_labels = _short_labels(observation, limit_len=32)

    # 1. User-action-required blockers (login / captcha / risk-control / system lockscreen).
    auth_signals: list[str] = []
    if package == "com.android.systemui" and any(_LOCK_UI.search(s) for s in [activity, *short_labels]):
        auth_signals.append("system_lock")
    elif expected_package and package and package != expected_package:
        # A launcher or a different app's login page says nothing about the
        # target account. Never recommend acting on the unrelated window.
        pending = uncertain or request.get("uncertain_send") or request.get("uncertain_action")
        return {"failure_class": "foreground_changed", "signals": ["foreground_mismatch"],
                "reason": "前台应用与任务不符。先核对设备和原任务，禁止操作无关页面或重放动作",
                "recommended_action": "resume_only" if pending else "verify_foreground", "skip_ai": True}
    else:
        auth_signals = _personal_signals(observation)
    if auth_signals:
        return {
            "failure_class": "user_action_required",
            "reason": "检测到登录、验证码、风控或锁屏。确认需要本人操作时只说明一次，等待回复后复核原任务",
            "recommended_action": "ask_user",
            "signals": auth_signals[:4],
            "skip_ai": True,
        }

    if uncertain or request.get("uncertain_send") or request.get("uncertain_action"):
        return {"failure_class": "uncertain_action", "recommended_action": "resume_only",
                "reason": "操作结果未知，只读确认原目标，不能重放", "signals": [f"step:{step}"], "skip_ai": True}

    # 2. Transient environment / network errors / pending page loads.
    transient_signals: list[str] = []
    if step.endswith(".results_ready"):
        transient_signals.append("step:results_ready")
    if step == "capture.review" and package == "com.moonshot.kimichat":
        from .platforms.kimi import quota_exhausted
        if quota_exhausted(observation.get("nodes") or []):
            return {"failure_class": "quota_exhausted", "recommended_action": "preserve_failure",
                    "reason": "Kimi 明确提示额度已用尽，保留失败记录，不重新发送或升级账号",
                    "signals": ["quota_exhausted"], "skip_ai": True}
    if _TRANSIENT_ENV.search(reason):
        transient_signals.append(f"reason:{reason[:24]}")
    for label in short_labels:
        if _TRANSIENT_ENV.search(label):
            transient_signals.append(f"env:{label[:24]}")
        elif len(label) <= 12 and _RETRY_BUTTON.fullmatch(label):
            transient_signals.append(f"retry:{label}")
    if transient_signals:
        retry_candidate = None
        can_retry = (not request.get("readonly") and not step.endswith(".results_ready")
                     and "teach.explore" in request.get("allowed_resolutions", ["teach.explore"]))
        if can_retry and candidates:
            for item in candidates:
                label = str(item.get("label") or "").strip()
                if label and len(label) <= 12 and _RETRY_BUTTON.fullmatch(label):
                    retry_candidate = item["id"]
                    break
        result = {
            "failure_class": "transient_env",
            "reason": ("检测到临时异常，可等待后 resume 或按授权临时重试" if can_retry
                       else "检测到加载未就绪或网络异常，等待后只读 resume"),
            "recommended_action": "transient_retry_or_wait" if can_retry else "resume_only",
            "signals": transient_signals[:4],
            "skip_ai": False,
        }
        if retry_candidate:
            result["auto_retry_candidate"] = retry_candidate
        return result

    from .images import seam_code
    if code := seam_code(request):
        details = (request.get("seam") or {}).get("details") or {}
        if details.get("suspected_dynamic_media") and details.get("diff_bbox"):
            return {
                "failure_class": "seam_review",
                "code": code,
                "suspected_dynamic_media": True,
                "diff_bbox": details["diff_bbox"],
                "band_errors": details.get("band_errors"),
                "outside_diff_mean": details.get("outside_diff_mean"),
                "recommended_action": "mask_dynamic_media",
                "reason": "检测到局部动态媒体区（如内嵌自动播放视频/动图）污染了部分条带，其余静态区域像素高度一致；可通过 agent capture-scroll --media-box 或静态列 3-band 复验",
                "signals": [f"seam:{code}", "dynamic_media_bbox"],
                "skip_ai": False,
            }
        result = {"failure_class": "seam_review", "code": code, "recommended_action": "review_pair",
                  "reason": "先对照同一次采集的两帧、视口和位移提示。不能直接滑动、遮去缺页或放宽像素验收",
                  "signals": [f"seam:{code}"], "skip_ai": False}
        if details.get("band_errors"):
            result["band_errors"] = details["band_errors"]
        if details.get("diff_bbox"):
            result["diff_bbox"] = details["diff_bbox"]
        return result

    # 3. Capture / product image / layout detector boundaries.
    diagnostic_text = " ".join([reason, *missing])
    if step in {"capture.review", "products.images_wait"} or step.startswith("layout."):
        if _DETECTOR_HINT.search(diagnostic_text) or step.startswith("layout."):
            return {
                "failure_class": "detector_gap",
                "reason": "当前为采集完整性、药图就绪或布局容器复查；按 allowed_resolutions 绑定页面角色、执行有日志恢复，或检查检测器覆盖范围",
                "recommended_action": "inspect_or_code_fix",
                "signals": [f"step:{step}"],
                "skip_ai": False,
            }

    # 4. Default: actionable UI / navigation / role drift.
    return {
        "failure_class": "ui_drift",
        "reason": "页面控件或导航结构与现有规则不匹配，适合通过自愈探索、视觉模板、中断规则或角色绑定适配",
        "recommended_action": "self_heal",
        "signals": [f"step:{step}"] if step else [],
        "skip_ai": False,
    }
