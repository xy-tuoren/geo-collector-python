"""Explicit platform flows; shared capture starts after ``answer_ready``."""

from . import doubao, douyin, douyin_direct, qianwen, toutiao, xiaohe


PLATFORMS = {
    xiaohe.ID: xiaohe,
    doubao.ID: doubao,
    qianwen.ID: qianwen,
    douyin.ID: douyin,
    toutiao.ID: toutiao,
    douyin_direct.ID: douyin_direct,
}
PACKAGES = {name: platform.PACKAGE for name, platform in PLATFORMS.items()}

ENTRY_LABELS = {
    "xiaohe": "小荷AI医生APP",
    "doubao": "豆包APP",
    "qianwen": "千问APP",
    "douyin": "抖音搜索框（小荷AI小程序）",
    "toutiao": "头条搜索框（小荷AI小程序）",
    "douyin-direct": "抖音小荷小程序",
}


_CAPTURE_MODULES = frozenset({
    "geo_collector.capture",
    "geo_collector.capture_state",
    "geo_collector.capture_verify",
})


def platform_for_package(package: str):
    """Return the primary platform module owning ``package`` (or None for unknown packages)."""
    if not package:
        return None
    for platform in PLATFORMS.values():
        if getattr(platform, "PACKAGE", None) == package:
            return platform
    return None


def platform_hook(platform, name: str):
    """Return a platform-defined callable hook, ignoring imported capture helpers."""
    if platform is None:
        return None
    fn = getattr(platform, name, None)
    if not callable(fn):
        return None
    if getattr(fn, "__module__", None) in _CAPTURE_MODULES:
        return None
    return fn
