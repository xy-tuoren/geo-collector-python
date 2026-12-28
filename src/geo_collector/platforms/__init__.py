"""Explicit platform flows; shared capture starts after ``answer_ready``."""

from . import baidu_common, baidu_health, baidu_wenxin, doubao, douyin, douyin_direct, kimi, qianwen, toutiao, wenxin, xiaohe, yuanbao


PLATFORMS = {
    xiaohe.ID: xiaohe,
    doubao.ID: doubao,
    qianwen.ID: qianwen,
    kimi.ID: kimi,
    yuanbao.ID: yuanbao,
    wenxin.ID: wenxin,
    douyin.ID: douyin,
    toutiao.ID: toutiao,
    douyin_direct.ID: douyin_direct,
    baidu_wenxin.ID: baidu_wenxin,
    baidu_health.ID: baidu_health,
}
PACKAGES = {name: platform.PACKAGE for name, platform in PLATFORMS.items()}

ENTRY_LABELS = {
    "xiaohe": "小荷AI医生APP",
    "doubao": "豆包APP",
    "qianwen": "千问APP",
    "kimi": "Kimi APP",
    "yuanbao": "腾讯元宝APP",
    "wenxin": "文心APP",
    "douyin": "抖音搜索框（小荷AI小程序）",
    "toutiao": "头条搜索框（小荷AI小程序）",
    "douyin-direct": "抖音小荷小程序",
    "baidu-wenxin": "百度文心助手（文心一言）",
    "baidu-health": "百度健康（文心健康管家）",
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


def platform_for_observation(observation, entry: str | None = None):
    """Resolve the active platform module, disambiguating shared-package entries like Baidu."""
    if entry and entry in PLATFORMS:
        return PLATFORMS[entry]
    if observation is None:
        return None
    package = getattr(observation, "package", None) or ""
    if package == baidu_common.PACKAGE:
        sub = baidu_common.detect_subentry(observation)
        if sub in PLATFORMS:
            return PLATFORMS[sub]
    return platform_for_package(package)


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
