---
name: geo-collector
description: 安装、升级并使用 geo-collect CLI 从安卓手机采集小荷、豆包、千问、Kimi 与百度回答、引用和参考药品，支持小荷 App、豆包 App、千问 App、Kimi App、百度文心助手、百度健康（文心健康管家）、抖音搜索、头条搜索及抖音小荷小程序。用于环境配置、手机连接检查、批量采集、页面改版自愈、用户协助和断点恢复，由当前对话 Agent 执行。
---

## 极速启动（默认 1 轮直发车）

源码仓库内命令前缀用 `uv run geo-collect`，独立安装环境直接用 `geo-collect`。**不要预先串行跑 `--help`、`--version`、`doctor` 或翻阅源码**，`run` 内部自带设备连接、锁屏与分辨率校验：

九个入口 ID：`xiaohe`（小荷 App 直接提问）、`doubao`（豆包 App 新对话直接提问并采集参考资料）、`qianwen`（千问 App 新对话直接提问并采集参考来源底栏；默认 `快速` 模式，用户要求切换时传 `--qianwen-mode fast|deep|go`，支持中文 `快速`/`思考研究`/`千问Go!`）、`kimi`（Kimi App 新会话直接提问并采集底部引用来源底栏）、`baidu-wenxin`（百度 App 底部中间文心助手新对话直接提问）、`baidu-health`（百度 App 底部健康→文心健康管家新对话直接提问并采集参考资料底栏）、`douyin`（抖音搜索原题）、`toutiao`（头条搜索原题）、`douyin-direct`（抖音搜索“小荷ai医生 小程序”进入新会话提问并采集非说明书文献详情）。两抖音入口与两百度入口各自独立，不可互相替代。

1. **启动前范围确认**：若用户未明确指定入口、题目/题库路径或（多机连接时）目标设备，先在当前对话向用户确认（不要默认只跑 `xiaohe douyin`），也可顺带确认是否需要实时投屏弹窗（默认静默不弹窗）；用户已明确时**第 1 轮直接启动 `run`**，不重复追问、不分多轮自检。
2. **一步启动整批（默认静默不弹窗，严禁加 `--learn`）**：
   ```bash
   # 单题直接传 --question（无需先写题库文件）；多题传 UTF-8 每行一题的 --questions-file（也支持带「类别,问题」表头的 CSV/TSV）
   geo-collect run --entry xiaohe doubao qianwen douyin toutiao douyin-direct \
     --questions-file captures/questions.txt --serial <设备序列号>

   # 仅当用户明确要求实时查看手机画面时，再追加 --screen（可选，默认关闭）
   # 千问切换模式（默认 fast=快速；用户要求思考研究/千问Go! 时加 --qianwen-mode）：
   geo-collect run --entry qianwen --qianwen-mode deep --questions-file captures/questions.txt

   # 大批量（如 >50 题或通宵跑批）推荐加 --continue-on-error --max-repairs-per-task 3 防单题偶发异常或顽固改版卡死整批，跑完后用 retry-failed 补跑失败题；
   # 多台空闲手机并行平铺直接用 --all-devices（N 台手机 ≈ N 倍提速）：
   geo-collect run --all-devices --continue-on-error --max-repairs-per-task 3 \
     --entry xiaohe doubao qianwen --questions-file captures/questions.txt
   ```
   - **严禁在日常或新设备首次采集时加 `--learn`**：九个入口均内置自动规则，普通 `run` 即可全自动跑通；`--learn` 会强制跳过内置规则故意触发退出码 `20`，仅在用户明确要求强制示教时使用。
   - **严禁手写外部土法监控/滑动脚本绕过 CLI**：不要自己写 `adb swipe`、正则解析 `screen.xml` 或无限循环 `resume` 的外挂监控脚本；长批防卡死请直接使用 CLI 内置的 `--continue-on-error` 与 `geo-collect retry-failed <批次目录>`。
   - **投屏弹窗按需开启（严禁强制弹窗）**：采集完全走 ADB，无需投屏窗口也能正常跑；**默认不要加 `--screen`**，仅在用户要求实时观看手机画面时追加 `--screen`。若用户明确说不要弹窗，执行 `geo-collect screen --disable`（永久关闭采集期弹窗，且不影响正在运行的批次）。若在 Git 仓库内，确保 `captures/` 与 `.geo-collector/` 已在 `.gitignore` 中。
3. **仅在命令报错或缺少入口时按需补查**：
   - 未找到命令或老版本缺少入口（例如 `geo-collect entries` 不含 `doubao`）：唯一官方 PyPI 包名 `xiaohe-geo-collector`，优先升级 `geo-collect upgrade`（或国内源 `geo-collect upgrade --mirror tuna`），切勿切回废弃的旧版外部插件；首次安装执行 `uv tool install --force --python 3.11 --default-index https://pypi.tuna.tsinghua.edu.cn/simple xiaohe-geo-collector && geo-collect setup --installed`。
   - 报设备未指定/未授权/环境缺失：跑 `geo-collect devices` 或 `geo-collect doctor`，仅在 `uv`/`adb`/系统依赖报错时读取 [references/install.md](references/install.md)。

## 低延迟运行与上下文瘦身铁律

- **严禁读取巨型调试文件（防止上下文膨胀拖慢每轮推理）**：**绝对不要**用 `read_file`/`cat` 直接读取 `observation.json`（70KB+ 原始 XML）、`screen.xml`、`run.json`（90KB+）或全量 `events.jsonl`。
- **被动等待 + 400B 轻量同步**：启动后台 `run/resume` 后利用进程退出回调或 3～5 分钟超时通知（如 `NotificationTimeoutSeconds`）等待，不要高频轮询。需要汇报进度时仅离线执行 **`geo-collect status <批次或fleet目录>`**（内置版本号、单题中位耗时 `median_task_seconds` 与剩余预估 `eta_minutes`）。
- 已有回答采集用 `--capture-current-answer`（须明确 1 个入口和准确 1 题）。暂停后始终 `resume <原批次目录>`，绝不新开批次绕过发送断点；带 `--continue-on-error` 跑完后若有失败题，用 `geo-collect retry-failed <批次或fleet目录>` 补跑（均默认不弹投屏窗口，仅当用户明确要看画面时再加 `--screen`）。

## 退出码 20 极速接管与短上下文隔离（目标 1～2 轮闭环）

仅当 `run/resume` 返回退出码 `20` 时介入：
1. **直接复用内联 `handoff` 且严禁盲目空转 `resume`**：`run/resume` 退出 `20` 的 stdout JSON **已直接内联完整精简 `handoff`**（含 `step`、`triage`、`prior_lessons`、`candidates`〔含 `nX` 节点、`oX` 文字、`icX` 无文字纯图标〕、`screenshot`、`sha256`、`repeat_count`、`stop_blind_resume`、`circuit_breaker_hint`、`allowed_resolutions`），**禁止再无参数重复跑一遍 `geo-collect handoff`**！一旦 `stop_blind_resume: true`（`repeat_count >= 2`），**严禁再次无修改空跑 `resume`**，必须先读图分析并按 `allowed_resolutions` 修复/恢复或询问用户。仅当 `candidates_truncated: true` 且候选不含目标控件时，才用 `geo-collect handoff <批次> --query <关键词>` 微查询。
2. **大批量跑批采用「短上下文子 Agent 隔离 + 单题 2 轮熔断」**：
   - 若宿主环境支持 subagent（如 Claude Code / Codex / Antigravity），大批量（>10 题）遇到非人工登录类 `exit 20` 时，**优先拉起一个全新的短上下文子 Agent**，只把当前这一条内联 `handoff` JSON 与 [references/repair.md](references/repair.md) 路径交给它执行单次闭环修复（不带主会话历史，修完即销毁子上下文）；
   - **严禁在单道题上死磕超过 2～3 轮**：若同一题修复 2 轮仍未通过（或出现 `circuit_breaker_hint`）且不属于发送不确定/人工登录阻塞，立即执行 `geo-collect recover <批次目录> --action skip-current --reason '<原因>'` 隔离跳过该题继续跑整批，最后统一用 `retry-failed` 复盘。
3. **同一轮并行读图与速查卡**：在同一轮内并行读取 `screenshot` 原图与 [references/repair.md](references/repair.md)（同会话读过一次后无需重读），随后按 `repair.md` 的 **单回合 `&&` 链式模板** 一步完成「预演 + 提交 + `resume`」。日常零异常跑批无需读取 `repair.md`。

## 结束、日志查询与报告

- **整批结束验收**：返回退出码 `0` 后单轮合并执行 `geo-collect verify <批次目录> && geo-collect stats <批次目录>`，汇报各入口 `captured` 与 `entry_not_found` 数量、交付目录（`交付图片/{入口}/{三位题号}/`）、自动导出的结构化表（`结构化数据/extracted.jsonl` 与 `extracted.csv`，按 `类别+入口+问题` 汇总有无药品卡、药品列表、引用与正文）、CLI `agent_requests`、当前对话 Agent 接管轮数、用户协助次数与规则复用情况。本地产物不提交版本库。
- **常用口语指令（用户说大白话时直接单轮执行，不要追问参数或手读原始大文件）**：
  - **“导出排障包 / 打包日志 / 导出日志 / 发给开发排查”** → 直接离线只读执行 `geo-collect log <当前批次目录> --export`（若对话中无指定目录则省略目录自动匹配最新批次），**不暂停、不影响后台正在跑的批次**，完成后直接回报导出的 `.zip` 路径与大小。
  - **“看下进度 / 跑到哪了”** → 直接离线执行 `geo-collect status <当前批次或fleet目录>`，汇报进度、单题中位耗时与剩余 ETA。
  - **“看下报错 / 哪里卡住了 / 看下第 N 题”** → 直接离线执行 `geo-collect log <当前批次目录> --issues`（单题加 `--entry <入口> --index <题号>`），严禁读取原始 `events.jsonl`。
  - **“继续跑 / 接着跑”** → `geo-collect resume <原批次目录>`；**“补跑失败题”** → `geo-collect retry-failed <批次或fleet目录>`（默认不弹窗；用户要求看画面时才加 `--screen`）。
  - **“不要弹窗 / 关掉投屏窗口 / 后台静默跑”** → 立即离线执行 `geo-collect screen --disable`（永久关闭采集期弹窗，不中断正在运行的批次；后续 `run / resume / retry-failed` 不再传 `--screen` 或显式加 `--no-screen`）。
  - **“开启投屏 / 看手机画面”** → 执行 `geo-collect screen --enable`（下次采集可加 `--screen`；若当前正在跑批想临时看一眼，直接跑 `geo-collect screen --background`，不会中断采集）。
  - **“升级 / 更新到最新版”** → `geo-collect upgrade`（国内慢时加 `--mirror tuna`），同步更新 CLI 与本 Skill。
  - **“导出结构化数据 / 提取药品卡 / 导出表格”** → 直接离线执行 `geo-collect extract <当前批次或fleet目录>`（省略目录自动匹配最新批次；零 API 成本直出 `结构化数据/extracted.jsonl` 与 Excel 可直接打开的 UTF-8-SIG `extracted.csv`）。
  - **“千问切思考研究 / 切千问Go / 切回快速”** → 对应 `--qianwen-mode deep|go|fast`；题库若为带表头的 `.csv`/`.tsv`（如 `类别,问题`）或单题加 `--category`，会自动写入唯一键。
- **日志、排障与结构化导出命令速查**（均离线只读，不干扰后台批次）：
  ```bash
  geo-collect log                                    # 省略目录自动读取 captures/ 下最新批次浓缩日志
  geo-collect log <批次或fleet目录> --issues          # 仅看异常、自愈请求与规则晋升时间线
  geo-collect log <批次目录> --entry xiaohe --index 4 # 查看单道题逐步里程碑时间线
  geo-collect log <批次目录> --export                 # 一键打包轻量排障 ZIP（含日志、规则与异常截图，存至同级目录 debug-<批次名>.zip；支持 -o 指定路径或 --no-images）
  geo-collect extract [批次或fleet目录]               # 离线直出结构化正文、引用与药品卡（JSONL + CSV；支持 -o 输出目录或 --ocr-fallback 本地补扫）
  ```
