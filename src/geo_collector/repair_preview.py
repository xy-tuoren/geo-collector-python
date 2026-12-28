"""Read-only Agent feedback from the request's frozen scene. Never calls a device or store."""
from __future__ import annotations

from pathlib import Path
import re

from .goals import BEFORE_SEND, RESTORE_ANSWER, ROLES, bind_roles, role_matches, validate_perception
from .evidence import Conflict, Proven, assess, check_session_roles
from .handoff import scene_candidates
from .recovery_policy import restrict_request
from .rules import LocateError, apply_layout, infer_target, locate, validate_recipe


class OfflineRejection(ValueError):
    """Candidate failed on recorded evidence before any dispatch or checkpoint write."""


def candidate_plan(request, observation, candidate, role, *, save_assets=False):
    request = restrict_request(request, package=observation.package)
    inventory = {key: getattr(observation, key) for key in ('package', 'logical_size', 'physical_size', 'nodes', 'texts')}
    targets, candidates, _ = scene_candidates(request, inventory, limit=48, png_bytes=getattr(observation, 'png', None))
    allowed = set(request.get('allowed_resolutions') or [])
    if request.get('uncertain_send') or (request.get('uncertain_action') and not role):
        raise ValueError('未确认动作只允许只读恢复')
    if role:
        if 'repair.perception' not in allowed:
            raise ValueError('当前目标不允许页面识别')
        if not isinstance(candidate, str) or candidate not in targets:
            raise ValueError('只能选择当前现场中已观察的候选')
        if role not in ROLES:
            raise ValueError('页面角色不受支持')
        target = targets[candidate]
        if target.get('kind') == 'icon_point':
            raise ValueError('纯画布无节点图标仅支持点击探索（去掉 --role），页面角色需绑定节点或文字候选')
        if role == 'session_welcome':
            # Older compact inventories identify the adapter by its qualified step.
            entry = request.get("entry", request["step"].partition(".")[0])
            check_session_roles(entry, request["step"], (role,))
            # The keyboard moves this heading vertically between boundary and send.
            # Uniqueness plus the independent whole-card verifier disambiguates it.
            target = {k: v for k, v in target.items() if k != 'region'}
        elif role == 'session_divider':
            if request.get('step') != BEFORE_SEND:
                raise ValueError('分隔对照只用于直接提问发送前的只读核验')
            target = {k: v for k, v in target.items() if k != 'region'}
        elif role == 'products_entry':
            from .capture import PRODUCT_ENTRY
            row = next((item for item in candidates if item['id'] == candidate), {})
            label = re.sub(r'\s+', '', str(row.get('label', ''))).rstrip('>›〉》»→')
            if not re.fullmatch(PRODUCT_ENTRY, label):
                raise ValueError('products_entry 只能绑定可见的全部或更多药品列表入口，不能以药品名、购买或指南替代')
        plan = {'perception': {role: target}}
    else:
        from .actions import controlled
        selector = controlled(request['step']) and 'repair.selector' in allowed
        if request.get('readonly') or not selector and not allowed & {'teach.explore', 'repair.explore'}:
            raise ValueError('当前目标不允许导航动作')
        if not isinstance(candidate, str) or candidate not in targets:
            raise ValueError('只能选择当前现场中已观察的候选')
        row = next((item for item in candidates if item['id'] == candidate), {})
        if row.get('input'):
            raise ValueError('接管不能聚焦输入框或自行发送')
        raw_target = targets[candidate]
        if raw_target.get('kind') == 'icon_point':
            try:
                resolved = infer_target(
                    observation,
                    raw_target['point'],
                    Path(request['rule_assets']) if request.get('rule_assets') else None,
                    request.get('hints', ()),
                    save_assets=save_assets,
                )
            except LocateError as error:
                raise ValueError(f'纯图标视觉模板定位失败：{error}') from error
            raw_target = resolved
        plan = {'actions': [{'type': 'tap', 'target': raw_target}]}
        if not selector:
            plan['transient' if request['step'] == RESTORE_ANSWER else 'explore'] = True
    validate_recipe(plan)
    return plan


def _screen_check(request, scene):
    from . import capture
    step = request['step']
    task = {'entry': request.get('entry'), 'text': request.get('question') or '', 'index': request.get('question_index')}
    if scene.package != request.get('package', scene.package):
        return False, ['前台应用与原请求不一致'], {}
    verdict = assess(step, scene, task, run_directory=request.get("run_directory"))
    if isinstance(verdict, Proven):
        return True, [], {"evidence": verdict.evidence, "used_roles": list(verdict.used_roles)}
    if isinstance(verdict, Conflict):
        return False, [verdict.reason], {"conflict": True}
    if verdict is not None:
        return False, [verdict.required], {"supported_roles": list(verdict.roles)}
    if step in {'products.images_wait', 'layout.product_images'}:
        drawer = capture.drawer_state(scene)
        if not drawer or not drawer['expanded']:
            return False, ['缺少展开的药品列表及可复验视口'], {}
        evidence = capture.product_image_evidence(scene, drawer['viewport'])
        missing = []
        if evidence['loading_indicator']:
            missing.append('列表中仍有加载或重试提示')
        if not evidence['regions']:
            missing.append('没有识别出完整药图区域')
        if evidence['unready_regions']:
            missing.append('列出的药图区域未通过原图像素就绪检查')
        return evidence['ready'], missing, {'image_evidence': evidence}
    # Report only checks which the collector can actually make from ONE frame.
    # A valid role is often useful for capture.review, but seams/end require resume.
    if step == 'layout.answer_container':
        try:
            ok = bool(capture.answer_viewport(scene))
        except capture.CaptureError:
            ok = False
    elif step == 'layout.product_list':
        ok = bool(capture.drawer_state(scene))
    elif step == 'capture.answer_page':
        ok = capture.answer_page_ready(scene)
    elif step == 'citation.expand':
        try:
            ok = bool(capture.citation_state(scene, capture.answer_viewport(scene))['expanded'])
        except capture.CaptureError:
            ok = False
    else:
        return None, request.get('missing_evidence', []), {}
    return ok, [] if ok else request.get('objective', {}).get('required_evidence') or [request.get('goal') or step], {}


def preview_plan(request, observation, plan=None, *, point_override=None):
    from .actions import controlled, guard_dispatch, guard_navigation
    from .recovery import validate_repair_plan
    request = restrict_request(request, package=observation.package)
    allowed = request['allowed_resolutions']
    result = {'status': 'preview', 'request_id': request.get('request_id'), 'sha256': request.get('sha256'),
              'step': request['step'], 'scope': 'saved_frame', 'allowed_resolutions': allowed,
              'roles': {}, 'scene_check': 'requires_resume', 'missing_evidence': []}
    scene = observation
    try:
        if request["step"] == "capture.review":
            from .seams import review_pair
            if diagnostic := review_pair(request):
                result["seam"] = diagnostic
                if diagnostic["pair_check"] == "invalid":
                    raise ValueError(diagnostic["reason"])
        if plan is not None:
            if isinstance(plan, dict) and 'perception' in plan:
                for role, target in validate_perception(plan)['perception'].items():
                    boxes = {tuple(n['bounds']) for n in role_matches(target, observation, observation.nodes)}
                    result['roles'][role] = {'matches': len(boxes), 'unique': len(boxes) == 1}
            validate_repair_plan(request, observation, plan, skip_locate=point_override is not None)
            if 'perception' in plan:
                scene = bind_roles(plan, observation, require=True)
            elif 'profile' in plan:
                from .profiles import attach_profile, get_profile, merge_profiles, validate_profile
                cleaned_prof = validate_profile(plan['profile'])
                scene = attach_profile(observation, merge_profiles(get_profile(observation), cleaned_prof))
                result['profile'] = cleaned_prof
            elif 'layout' in plan:
                role_name = plan['layout']['role']
                if role_name == 'exclude_band' and request['step'] == 'capture.review':
                    scene = apply_layout(plan, observation)
                    marker = 'exclude_top' if plan['layout']['edge'] == 'top' else 'exclude_bottom'
                    band_node = next((n for n in scene.nodes if n.get('collector_role') == marker), None)
                    if band_node is not None:
                        result['exclude_band'] = {'edge': plan['layout']['edge'], 'bounds': list(band_node['bounds'])}
                else:
                    if request['step'] != 'layout.' + role_name:
                        raise ValueError('布局角色与当前请求不符')
                    scene = apply_layout(plan, observation)
            else:
                action = plan['actions'][0]
                point = (point_override if point_override is not None
                         else locate(action['target'], scene, Path(request['rule_assets'])) if 'target' in action else None)
                state = {**request, 'products_resume': request.get('checkpoint', {}).get('products_phase')}
                if controlled(request['step']):
                    guard_dispatch(request['step'], point, scene, state, Path(request['rule_assets']))
                else:
                    guard_navigation(action, point, scene, state)
                if point_override is not None:
                    result['inferred_target'] = action.get('target')
                result.update(next='submit_then_resume', missing_evidence=['首步定位通过。动作效果需要恢复后核验'])
                return result
        ok, missing, details = _screen_check(request, scene)
        result.update(scene_check={True: 'passed', False: 'failed', None: 'requires_resume'}[ok],
                      missing_evidence=missing, **details)
        if ok is False and plan:
            result['next'] = 'revise_or_inspect'
        elif plan:
            result['next'] = 'submit_then_resume'
        elif ok is False and set(allowed) != {'resume'}:
            result['next'] = 'inspect_or_preview_candidate'
        else:
            result['next'] = 'resume'
    except (ValueError, RuntimeError) as error:
        result.update(scene_check='rejected', missing_evidence=[str(error)],
                      next='resume' if allowed == ['resume'] else 'revise_or_inspect')
    return result
