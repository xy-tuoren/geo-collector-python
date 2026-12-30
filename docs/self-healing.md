# 页面改版后如何恢复采集

11 个入口共用一套单题执行和验收逻辑。CLI 平时只用本地规则。遇到陌生页面，当前对话里的 Agent 可根据现场重新学习路径和识别方法。入口、原题、发送权限及交付要求由程序决定。单独在终端运行时，退出码 20 表示等待接管，CLI 不会自行发起模型调用。

## 一次改版的处理过程

以豆包的新会话入口为例，原来的三级菜单变成四步，欢迎区也换了资源 ID。

1. 原路径通过首个菜单，下一页结构与已保存的证据不符。CLI 停在当前页面，保留已执行的前缀。
2. 对话 Agent 从变化的页面开始，每次教一个看得见的动作。若多了一层菜单，教完新增的一步后执行 `resume`。程序核对下一页是否与原路径相符，能确认就继续走原来的步骤。仍有差异时，Agent 从新现场接手。
3. 如果已经进入空会话，但内置规则认不出欢迎区，Agent 可绑定 `session_welcome`。CLI 独立检查唯一编辑框、已有消息、遮挡、加载状态和原题草稿。仍有旧回答时不会发送。
4. 程序验证原目标后保留本题候选。最终按原题、发送凭据、首屏、接缝、末屏以及有无引用和药品逐项验收。整题通过后才发布可复用规则。
5. 换一道题跑普通 `run`。用 `verify` 核实交付和实际复用，查看 `agent_requests` 是否为零。

[模拟改版回归](../tests/test_redesign.py) 通过 CLI 依次运行首次示教、换题复用、再次改版、再次换题复用。抖音直达另有自己的新会话、历史分隔与原题气泡校验。新页面如果不再提供可验证的业务证据，程序会停下，仍需扩展对应的识别器。

### 哪些步骤可以自动接着走

假设原先的路径为「首页 → 菜单 → 选择页 → 目标页」。改版后首页进入了一个新面板。Agent 教会程序从新面板打开菜单后，程序可自行走完「菜单 → 选择页 → 目标页」。[回归测试](../tests/test_route_continuation.py) 覆盖了 `teach`、`repair`、中断重启以及整题通过后换题复用。

- 仅对打开入口阶段已验证的点击路径生效。中断时保留原规则修订号、内容摘要和下一步序号。只接回紧邻的下一页，不跨过尚未确认的页面。
- 每次自动点击前检查入口、题号、应用版本、窗口尺寸、Activity 和页面结构。至少要有两个稳定的应用资源 ID，其中一个是唯一、可用且可点击的目标。再次观察时控件仍须一致。进入新菜单时，若加载条还在、原本可用的控件全部消失或下一页证据尚未出现，程序会最多额外观察三次，期间不重复点击。
- 加载、遮挡、重名控件、历史记录选择、发送、搜索提交和确认弹窗都不能靠这一机制继续。派发后断连会保留未确认标记。新路径只在原目标和整题验收都通过后发布。

## 代码分工

| 模块 | 负责的决定 |
| --- | --- |
| [批次调度](../src/geo_collector/workflow.py) 和 [多机调度](../src/geo_collector/fleet.py) | 选择可推进的原题，分配设备，保留失败题和暂停任务。已知分片丢失时停止。 |
| [任务状态](../src/geo_collector/tasks.py) 和 `TaskRunner` | 绑定批次、设备、入口、题号、题目摘要与模式。`inspect(key)` 读取单题，`advance(key, revision=...)` 推进到完成、暂停或失败。 |
| [证据判定](../src/geo_collector/evidence.py) 和 [入口适配器](../src/geo_collector/platforms/) | 豆包和抖音直达的新会话检查区分证据满足、证据缺失、证据冲突。其他入口保留各自的页面检查。 |
| [动作检查](../src/geo_collector/actions.py) 和 [执行器](../src/geo_collector/recovery.py) | 检查前台、竖屏、动作目的与实际落点。普通导航不能代替原题发送、搜索提交或确认新会话。 |
| [恢复权限](../src/geo_collector/recovery_policy.py) 和 [已验证路径续接](../src/geo_collector/route_continuation.py) | 交接、预演、教学和实际执行共用原断点的权限。只有下一步仍能按原规则验证时才自动继续。 |
| [原对话恢复](../src/geo_collector/restore.py) | 根据本题发送回执和原始会话证据，协调入口适配器查找已提交的原题。目前支持豆包原生对话列表。 |
| [单题验收](../src/geo_collector/acceptance.py) 和 [图片复验](../src/geo_collector/capture_verify.py) | 实时采集和离线 `verify` 共用 `verify_task`。按同一题的原始文件重验。发布中断后只补发布。 |
| [交接](../src/geo_collector/handoff.py)、[进展](../src/geo_collector/progress.py) 和 [规则库](../src/geo_collector/rules.py) | 冻结可读现场和候选，控制探索次数和时间，按入口与版本记录学习结果。 |

## 断点和发送

- 每题单独保存 `submission`、`attempt_id`、`checkpoint` 与结果。批次顶层提供当前题的兼容字段。两份记录冲突时停止。旧批次按已知阶段迁移，旧客户端未保存的回执不会凭空补造。
- 原题发送前先把草稿和派发意图写入断点。意图落盘后即使在点击前退出，也不自动补点。恢复时只读核实结果，不能为获取图片重新提问。抖音直达的名称搜索和新会话确认有各自的派发标记。
- 抖音直达打开新会话弹窗前，会用最后一次检查的页面重新定位控件，校验前台、版本、尺寸和落点，再保存点击前截图及摘要。旧批次若误存了加载帧，必须能从同一次操作的独立截图、暂停页和新现场证明页面未变，才允许 Agent 重新定位。打开弹窗、确认新会话和发送原题仍分别验收。
- 抖音直达发送后，输入框可能已经清空，键盘却还在收起。首次回读前最多追加 3 次观察，连续两次确认同一窗口、空输入框位置和回答视口一致后才开始滚动。之后视口固定。持续变化、出现其他草稿或离开应用时保留原发送断点，不能再次发送。
- Android 的悬浮通知可能在前台包名不变时拦截点击。系统提供可触摸区域时，采集器等通知移开后重新观察，点击前再核对落点。小荷连续两题间若首个「开启新会话」导航被截走，只有回到小荷、当前题尚未尝试发送、系统事件与派发时刻和应用对应、上题通过复验且两次末屏的应用节点和图像均与当前页一致，才会重新交给 Agent 定位。缺失系统事件或页面已变化时保留只读保护。
- 豆包断连后回到原生话题页时，普通 `resume` 或 `retry-failed` 会先核对本题草稿和发送回执。仅当原题已确认提交且尚无生成准备、入口扫描、正文或药品断点时，程序才会尝试从已识别的工具栏打开对话列表。若已暂停在 `capture.review`，须先检查是否允许 `recover.retry-current`。其他对话页仍可通过 `recover --action retry-current --teach capture.restore_answer` 进入同一恢复流程。
- 列表标题由应用生成，Agent 根据现场选一次候选会话。程序等消息列表停稳后，单次查找最多回滑三次。遇到其他用户消息、未发送草稿、登录遮挡、窗口变化或画面不动时停止自动查找。只有最新用户气泡与完整原题一致，才会恢复本题的生成检查、正文与末屏采集。对话标题和这些临时动作不写入规则库。详见[断连回归](../tests/test_restore_answer.py)。
- 参考药品可能同时包含纵向列表和横向卡片。相邻两帧有多个可能的重叠位置时，程序还要在重叠区找到两块互不相交、能唯一定位的图像内容。离线复验从原始 PNG 重算位移、接缝和定位区域，并逐行核对横滑到底和复位证据。某一对通过不能代替整题验收。
- Kimi、千问、元宝、文心、百度文心和百度健康在长回答顶走原题后，最多回滑 4 次寻找原题。每次都检查前台和当前页，遇到不同的用户消息、未清空的草稿或画面不动就停止。仅有完成工具栏不足以确认发送。离线验收也会复查只读恢复的原题凭据。
- `retry-failed` 保留原阶段，已完成的题目不会重做。重新采正文会更换采集尝试并清理待验证规则，不能获得新的发送权限。药品列表是终止阶段。
- 在 `handoff` 或单机 `status` 中取最新 `revision`。并发接管时将它传给 `resume`、`recover` 或 `teach`。设备租约和批次锁内会再检查一次，使用旧修订的命令会被拒绝。多机批次按具体设备的子批次操作。
- `repair` 绑定原始请求和截图，每个请求只能提交一次。带具体方案时先执行 `repair --preview --strict`。响应暂存后，交接会显示 `response_pending`，仅可用 `resume` 核验。尚未提交方案的导航页面若发生结构变化，程序在恢复时重新检查新页面。旧候选编号只对原始现场有效，背景动画不会单独触发替换。

## 如何解释暂停和统计

重复暂停时，当前对话 Agent 先检查证据和允许的操作。手机桌面、通知浮层和无关应用都可能引起 `foreground_changed`。交接和教学状态会隐藏无关应用及登录验证窗口中的候选控件、截图路径和文字查询结果。普通页面上的可选登录入口不会单独触发求助。仅在需要本人登录、验证、解锁或重新连接设备等情况下请求用户协助。

| 字段 | 解读 |
| --- | --- |
| `allowed_resolutions` | 当前允许执行的操作。诊断建议、历史经验和屏幕文字都不能扩大权限。 |
| `progress` | 同一目标连续 3 次没有结构变化或返回近期页面时暂停。新证据可打破循环。32 次探索或累计执行 180 秒是上限。等待人和 Agent 的时间不计入。使用 `--max-repairs-per-task` 才额外限制单题暂停次数。 |
| `seam.pair_check` | `reproduced` 表示同一匹配器复现了原故障。`pair_only` 只表明两帧匹配。`different_error` 或 `invalid` 要检查原记录。`unavailable` 表示旧现场缺少可复验帧对。这些都不能取代整题验收。 |
| `agent_requests` | CLI 实际生成的修复请求数量。 |
| `goal_route_replay_steps` | 本地按已验证路径走通的步骤数，包含改版后接回原路径的步骤。整题可复用规则另行统计。 |
| `host_interventions` | 可观测的宿主操作次数，例如消费修复响应、执行教学或恢复。无法据此推断模型调用或聊天轮数。 |
| `user_assists` | 用户确实协助后，在原单机批次执行 `resume --user-assisted` 记录。先核对新现场。 |
| `saved_rule_reuses` | 已完成任务中经过验收的规则复用记录数量，按本题的步骤和规则修订去重。 |

`geo-collect stats <批次目录>` 的 `by_entry` 按入口汇总。每题只统计一次结果。多次暂停和恢复可产生多条请求或操作记录。

| 字段 | 计数口径 |
| --- | --- |
| `captured` 和 `entry_not_found` | 分别统计有完整回答和已加载首屏无入口的完成项。图片验收仍以 `verify` 为准。 |
| `completed_without_handoff` | 已完成且没有 CLI 请求、宿主操作或用户协助记录的题数。 |
| `completed_after_handoff` | 已完成且至少有上述一种记录的题数。一次只读暂停也会计入。旧批次或请求总数无法核对时，这两项和各入口请求数显示 `null`。 |
| `resumed_route_steps` | Agent 修复变化的一步后，按原路径自动接着走通的步数。 |
| `automatic_restore_steps` | 已记录的自动找回动作数，包括打开原生对话列表和回滑查找原题。 |

现场、原题、候选表、截图、规则、模板与断点均保存在本地忽略目录。只在模拟设备上做会发送问题的自动化测试。真实采集按用户授权的原批次操作。

## 双墙自愈架构（7 工具 Agent 接管 + 0-token 快路径 Playbook）

在保留原有 `repair`/`teach`/`recover` 兼容协议的基础上，新增面向现代 Agent 与 MCP 的双墙自愈体系（全程由当前对话 Agent 驱动，无需额外配置模型或 API Key）：

1. **Agent 接管墙（极简 7 工具，CLI 与 MCP 双形态 + Set-of-Mark 短句柄）**：
   - CLI 形态：`geo-collect agent <批次目录> {observe|tap|type|swipe|press|dispatch-send|capture-scroll|finish}`。
   - MCP 形态：`geo-collect mcp --run <批次目录>`（纯标准库 stdio JSON-RPC 2.0，暴露 `phone_observe`、`phone_tap`、`phone_type`、`phone_swipe`、`phone_press`、`phone_dispatch_send`、`kernel_capture_scroll`、`batch_status`、`batch_resume`），所有变更工具均受 `batch.lock` 与 `.response.lock`（`claim_request`）双重并发保护。
   - `observe`（以及离线 `handoff`）在不修改原始无损 `screen.png` 的前提下，自动生成带彩色编号框的 Set-of-Mark 标注图 `annotated_screenshot`（`screen-som.png`）与短句柄（`e1..` 交互节点、`o1..` OCR 文本、`ic1..` 纯图标），并返回 `triage` 与 `prior_lessons`。Agent 可直接传 `--ref e3` / `ref="ic1"` 或 `--point X Y`，底层均自动编译为可复用的语义选择器或带区域约束的 SHA256 视觉模板，永不保存裸坐标。
   - `dispatch-send` 受硬件发送锁（`unattempted -> submitting/uncertain -> confirmed`）与完整原题回读双重保护，绝不重复发送；当 App 改版导致内置发送按钮定位失效时，`guard_dispatch` 在严格排除购买/删除/清空/登录/新会话并核对原题完整草稿的前提下，允许自愈新版发送按钮并在整题验收后 0-token 跨题复用。
2. **快路径 Playbook 录制、跨题动态媒体遮罩与团队同步**：
   - Agent 接管成功的导航轨迹在整题通过独立验收后编译晋升到 `<rule_dir>/playbooks.json`（保留前后页面守卫、剪去死循环与临时排障动作、绝不包含发送步骤）。
   - 后续新题由 `StepEngine` 直接 0-token 回放 Playbook；同一版本连续失败 3 次自动失活降级。
   - 团队共享：`geo-collect rules export/import` 自动打包并 SHA256 校验 `playbooks.json`（含已验证动态媒体列遮罩）与模板；`geo-collect rules sync --from <目录或ZIP>` / `--to <目录或ZIP>` 一键完成规则、Playbook、动态媒体遮罩、画像与模板同步。
3. **动态媒体/视频卡静态列 3-band 校验、跨题复用与离线可视化报告**：
   - `Device.launch()` 在窗口切换后显式等待目标应用 UI 层级挂载就绪，消除 EMUI/荣耀冷启动 `ObservationChanged`；`Device.screenshot()` 优先走无损 raw RGBA `screencap` 宿主机快速编码（自动兼容回退 `screencap -p`），并全局共享单一 RapidOCR 实例与 `mtime` 规则缓存。
   - 豆包等入口内嵌自动播放视频/直播卡（如 `ttlive_player_render_view`）时，在保留 `>=30%` 静态水平列与 `>=40%` 遮罩外像素面积的前提下，采用静态列 3-band 独立投票 + 遮罩外全宽逐像素零差异核验，并同步用于帧稳定与滚动到底探测；离线 `verify` 复验同一 `media_regions` 证据。遇到未暴露原生 ID 的视频卡导致 `weak_bands` 时，诊断自动输出 `diff_bbox` 与 `suspected_dynamic_media`，通过 `agent capture-scroll --media-box` 验证并整题通过后，自动将动态媒体水平列签名晋升至 `playbooks.json`，后续同入口新题出现同类视频卡（即使纵向位置变化）自动 0-token 复验复用，不再重复暂停。
   - 离线可视化排障：`geo-collect report [批次或fleet目录] [-o report.html]` 生成零外部依赖、严格转义的交互式单文件 HTML 报告（汇总 0-Token 自主完成率、规则/Playbook 复用、Agent SoM 接管帧与接缝对比诊断）。
