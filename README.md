# Geo Collector (Python)

Python 原生 Android 采集 CLI，支持小荷 AI 医生 APP、豆包 APP、千问 APP、Kimi APP、腾讯元宝 APP、文心 APP（独立客户端）、百度文心助手、百度健康（文心健康管家）、抖音搜索、头条搜索、抖音小荷小程序十一个入口。

项目固定采集结果和完整性规则，Python 复用已经验证的方法。未知页面由当前 Agent 根据截图和缺失证据逐步选择路径、学习页面角色；整题通过后保存新方法，后续 CLI 直接复用。无需另配模型、API Key 或第三方 Agent 服务。

完整业务状态、平台分支、正常终态和验收标准见 [FLOW.md](FLOW.md)。

`geo-collect entries` 离线列出十一个入口。入口 ID 决定进入方式，也用于断点、规则和交付目录：

- `xiaohe`：小荷 AI 医生 App，打开新会话后直接提问。
- `doubao`：豆包 App，确认文本输入与新对话后直接提问，等待完成操作栏、展开内联参考资料并逐屏无缝采集。
- `qianwen`：千问 App，支持 `快速` / `思考研究` / `千问Go!` 模式切换与参考来源底栏采集。
- `kimi`：Kimi App，开启新会话直接提问，等待底部操作栏完成并自动采集底部「引用来源」底栏。
- `yuanbao`：腾讯元宝 App，新建对话直接提问，等待底部操作栏完成并自动展开采集「引用来源」底栏。
- `wenxin`：文心 App（独立客户端 `com.baidu.newapp`），新建对话直接提问，等待底部操作栏完成并自动展开采集「搜索网页N条」引用底栏（与百度 App 内的 `baidu-wenxin` / `baidu-health` 独立）。
- `baidu-wenxin`：百度 App 底部中间「文心助手」（原“文心一言”），新建对话后直接提问，自动采集完整回答并零 OCR 提取正文、工具引用与内联购药卡片。
- `baidu-health`：百度 App 底部「健康」→「文心健康管家」，新建对话后直接提问，自动展开并采集参考资料底栏及完整回答。
- `douyin`：抖音搜索具体问题，再打开首屏的小荷回答入口。
- `toutiao`：头条搜索具体问题，再打开首屏的小荷智能总结全文或小程序。
- `douyin-direct`：抖音搜索“小荷ai医生 小程序”，进入小程序后新建会话提问。

默认仍选择 `xiaohe douyin`，其余入口需显式选择。两个抖音入口、两个百度 App 入口与独立文心 App（`wenxin`）各自记录任务与产物，不能互相替代。

## 安装与运行

CLI、配套 `SKILL.md` 与按需加载的排障文档 `references/install.md` 打包在同一个 PyPI 包（`xiaohe-geo-collector`）内，**不限特定 Agent**——只要本地 Agent 能执行终端命令、读写文件并看截图即可直接驱动。最简上手方式是直接把通用开箱提示词发给任意本地 Agent，由当前 Agent 自行安装 CLI 并按自身规范配置 Skill/规则；也可在终端执行 `uv tool install --force --python 3.11 --default-index https://pypi.tuna.tsinghua.edu.cn/simple xiaohe-geo-collector`，再用 `geo-collect setup --dir <任意 Agent 的 skills 目录>` 安装配套 Skill（或使用内置快捷方式 `--agent codex|claude-code|cursor|antigravity`；不走 skills 目录的 Agent 直接运行 `geo-collect agent-guide` 读取同一份说明）。后续升级运行 `geo-collect upgrade --mirror tuna`（或让 Agent 执行）。完整安装、通用开箱话术、PyPI OIDC 自动发版配置和 ZIP 安装见 [首次使用指南](INSTALL.md)。维护者可用 `uv run python scripts/release.py <版本号> --push` 触发 GitHub Actions 自动测试、发布 PyPI 与 GitHub Release，或本地执行 `uv build --no-sources` / `uv run python scripts/build_release.py` 构建产物。

在项目根目录运行。电脑需有 `uv` 和 ADB，手机需授权 USB 调试并解锁。批量题库为 UTF-8 文本，每行一题。

```bash
uv sync --locked --no-dev
uv run --locked --no-dev geo-collect doctor
uv run --locked --no-dev geo-collect run --entry xiaohe douyin \
  --questions-file captures/questions.txt \
  --question-index 1,5,12 --output captures/smoke
```

`--question-index` 对应原文件行号，从 1 开始；不传则使用全部非空行。连接多台手机时可用 `--serial` 指定单台，或使用 `--all-devices` / `--serials` 按题自动分片并行采集；采集默认静默后台运行不弹投屏窗口，如需实时监看手机画面可加 `--screen`（首次自动下载并校验 `scrcpy`，默认只读投屏且复用同一 ADB，不影响 `uiautomator2`），也可用 `--no-screen`、`GEO_COLLECT_SCREEN=0` 或 `geo-collect screen --disable` 永久禁用采集期弹窗：

```bash
geo-collect devices                                                # 列出已连接 ADB 设备
geo-collect screen --all --window-width 360 --columns 3            # 网格平铺多机实时投屏
geo-collect run --all-devices --screen --entry xiaohe douyin \
  --questions-file captures/questions.txt                          # 多机并行分片采集 + 自动平铺投屏
geo-collect resume /绝对路径/fleet_日期时间 --screen               # 多机断点续跑（已完成设备自动跳过）
geo-collect retry-failed /绝对路径/批次或fleet目录 --screen        # 仅补采失败题，保留发送记录与原回答断点
geo-collect verify /绝对路径/fleet_日期时间                        # 联合验收所有分片覆盖与产物完整性
```

长批次可附加 `--continue-on-error`。可隔离的失败会保留现场并继续，连续失败 3 题会停下。遇到未确认动作、用户登录或设备阻塞时，优先处理当前题目。运行结束用 `geo-collect retry-failed` 重新排入失败题，保留原发送记录和采集阶段。已经发送的题目必须能核实原回答或原采集断点，找不到时保留未完成状态。禁止为补图再次发送。

默认规则库为当前工作目录的 `.geo-collector/`，换目录执行请显式传 `--rule-dir /绝对路径/.geo-collector`。

头条通过 `--entry toutiao` 显式选择；不传 `--entry` 时仍只运行小荷 App 和抖音。头条支持“智能总结 → 查看更多／查看全文”和“小荷AI医生＋小程序标记”两种首屏入口，兼容旧搜索框及新版“搜索框，原题”语义节点：

```bash
uv run geo-collect run --entry toutiao --question '需要采集的问题' --screen
# 仅在强制跳过内置定位、从零示教全新界面时使用（日常及首次采集无需添加）
uv run geo-collect run --entry toutiao --question '需要采集的问题' --learn
# 采集准确对应本题的已有回答或搜索结果，不重新输入、搜索
uv run geo-collect run --entry toutiao --question '已有的完整问题' --capture-current-answer
```

直接提问入口使用独立命令：

```bash
uv run geo-collect run --entry douyin-direct --question '需要采集的问题'
```

`douyin-direct` 先核对小荷品牌、小程序标记与唯一入口，再保存并检查“已开始新会话”分隔下的全部内容。空白或经过独立核验的单张系统欢迎卡均可继续。Agent 可用 `session_welcome` 绑定卡片的示例区标题。CLI 在发送前再次核对会话区域和完整题目，只发送一次。发送后分隔可能变为时间，因此从已验证的最新回答末尾连续回溯，遇到的第一个用户问题必须完整等于本题；原始观察与接缝证据随批次保存。历史同名问题不能证明本题已发送；找不到小程序或无法证明新会话时保留断点，不记为本题首屏无入口，也不自动改走 `douyin` 搜索问题。

按 App 实际提供的内容验收：`douyin`、`toutiao` 保留本题搜索页与入口截图，以及点击入口后的完整可见回答。搜索入口对应证据齐全时，回答页可以不展示原题，但仍须验证真实回答顶部。`xiaohe` 与 `douyin-direct` 直接核对已发送的原题和当前会话。有引用信源才展开，有参考药品才采集完整图文；明确要求下载或打开其他 App 时，保留可见回答和限制提示，不强制跨 App。空白、网络失败、生成未结束及截图缺页仍不能算成功。搜索入口缺少对应证据的旧批次，可用 `recover --action reenter-answer` 从保留原题的搜索页重新取证，不重发问题。

需要在任意目录直接使用命令时：

```bash
uv tool install --python 3.11 --editable .
geo-collect --help
```

只采已有回答，不启动应用、不新建会话、不输入或发送：

```bash
uv run geo-collect run --entry douyin --capture-current-answer \
  --questions-file captures/questions.txt --question-index 1
```

当前回答模式必须指定一道准确的已有问题和一个入口，用来校验问题身份。`douyin-direct` 需要本批次保存的原始发送证据，已有任务须 `resume` 原批次，不能新开当前回答批次代替。普通 `run` 会按题目批量搜索/提问。

`douyin` 和 `toutiao` 只检查本题首屏搜索结果，不向下滚动找入口。首屏已加载且没有小荷入口时，记录 `entry_not_found` 并继续下一题，不生成回答 PNG、不请求 Agent。只有搜索框和分类栏、仍在加载或网络异常时不能判无入口；等待后仍未就绪会保存 `douyin.results_ready` 或 `toutiao.results_ready` 只读请求，`resume` 继续检查，不重新搜索。当前回答模式也支持原题完整保留的既有搜索结果，只检查接管时的可见页面。动作前仍核对原题、前台应用及 Activity。

## 由当前对话 Agent 统筹采集

推荐直接在当前对话中指定题库、入口和范围，例如：“使用 test.txt 的第 5、6 题采集四个入口，遇到改版先自己适配，确实需要我时再问。”项目内的 [.agents/skills/geo-collector/SKILL.md](.agents/skills/geo-collector/SKILL.md) 定义了这套执行方式：

1. Agent 启动普通 `run`，Python 批量执行已验证的方法；正常运行不逐屏调用模型。
2. 遇到异常，Agent 读取精简现场，按需查看新截图，自行尝试定位、导航和恢复。
3. 确实需要用户登录、解锁或连接手机，或者补充关键选择时，Agent 在当前对话中说明卡点并询问，保留原批次等待回复。
4. 用户回复后，Agent 重新检查现场、题目和发送状态，恢复原批次；整题通过验收后才保存可复用的采集方法。

这里使用默认的 `--repair pause`：CLI 本身不调用任何外部模型，由当前对话中的 Agent 负责异常处理和沟通。用户无需填写修复 JSON 或手动运行恢复命令。Agent 应持续等待本轮任务的实际结果；独立终端命令不会唤醒已经结束的聊天，也没有自动发问通道。

用户操作手机期间采集保持暂停。恢复必须取得新现场，用户说“已处理”不能代替原题、发送状态或图片完整性验证；发送不确定时仍不重发。具体行为见上述 Skill。

### 省 token 的执行方式

正常采集一次运行整批，不向模型持续发送截图或逐屏日志。成功、验收未通过、运行时失败或退出码 20 接管时，stdout 只输出一个结果 JSON；运行时失败的退出码为 1。命令参数解析错误由 argparse 写入 stderr，退出码为 2。开始批次的目录提示写入 stderr，完整过程保存在本地 `调试产物/events.jsonl`。需要终端实时事件时显式使用 `--events`，事件也写入 stderr；调用方应先检查退出码，不能把 stderr 的过程事件当作最终结果。

当前对话 Agent 可按 [.agents/skills/geo-collector/SKILL.md](.agents/skills/geo-collector/SKILL.md) 运行，遇到退出码 20 再查 [异常接管手册](.agents/skills/geo-collector/references/repair.md)。`geo-collect status <批次或fleet目录>` 显示进度。退出码 20 已带精简交接，也可以用 `geo-collect handoff <批次目录>` 离线重看，按需用 `teach <批次目录> status` 取得新现场。

### 接管与规则复用

`geo-collect goals` 输出版本 4 的目标和验收要求。11 个入口共用[单题执行与自愈流程](docs/self-healing.md)。普通 `run` 优先使用适用的已验证规则，再试内置方法。首次专门示教用 `run --learn`，示教后换新题用普通 `run` 检查复用。应用改版可能需要当前对话 Agent 重新学习一段路径，或绑定变化的页面角色。

遇到无法确认的页面，CLI 以退出码 20 保存现场。以下是按当前权限选择使用的命令。

```bash
uv run geo-collect cases /绝对路径/batch_日期时间            # 待修复请求、失败现场、探索进度
uv run geo-collect teach /绝对路径/batch_日期时间 status      # 目标、缺失证据、控件清单，保存现场 PNG/XML
uv run geo-collect teach /绝对路径/batch_日期时间 tap --node description=关闭导航菜单
uv run geo-collect teach /绝对路径/batch_日期时间 tap --point 629 165         # 无文案图标自动提取唯一视觉模板
uv run geo-collect teach /绝对路径/batch_日期时间 tap --ocr '^重试$' --transient # 一次性网络重试，不写入永久路径
uv run geo-collect teach /绝对路径/batch_日期时间 swipe --direction down --distance .4
uv run geo-collect teach /绝对路径/batch_日期时间 perception --role question --node resource_id=example:id/q
uv run geo-collect teach /绝对路径/batch_日期时间 interrupt --name update_dialog \
  --detect-node text=发现新版本 --node text=稍后再说
uv run geo-collect teach /绝对路径/batch_日期时间 lesson --strategy transient_retry \
  --match -10009 --note '先检查网络是否恢复。搜索结果尚未加载时只读核实原题首屏。'
uv run geo-collect lessons list                              # 查看已沉淀的排障经验库（lessons.json）
uv run geo-collect resume /绝对路径/batch_日期时间            # 验收目标，记录路径与经验候选
```

`teach` 每次执行一个已观察的动作，返回新页面和 `revision`。若打开入口时多了一层菜单，Agent 教完发生变化的步骤后就可以 `resume`。当下一页与原路径一致，且两次观察都能唯一定位原控件时，程序会接着执行已验证的导航。已走过的步骤不会重放。新路径通过整题验收后，普通运行即可复用。

每个目标默认最多 32 步、累计执行 180 秒，连续 3 次原地不变或返回近期页面会停下复核。等待 Agent 或用户的时间不计入。可按需用 `--max-repairs-per-task` 另设单题暂停次数硬上限。

`request.json` 用 `objective` 说明当前要取得的结果及必需证据，`missing_evidence` 说明还缺什么，`allowed_resolutions` 列出本断点允许的处理方式，`checkpoint` 说明已有进展。Agent 围绕结果选择导航、页面识别或有日志的恢复；屏幕文字不能修改目标，修复不能自行声明成功。

`handoff` 提供原图摘要、候选 ID、缺失证据和当前修订号。候选表按请求冻结，改变展示条数不会改变编号含义。下例的 `request`、`sha256`、`id`、`revision` 与批次目录 `run` 均来自同一现场，且已确认允许绑定欢迎区。

```sh
uv run geo-collect repair "$request" --sha256 "$sha256" --preview
uv run geo-collect repair "$request" --sha256 "$sha256" --preview --strict --candidate "$id" --role session_welcome &&
  uv run geo-collect repair "$request" --sha256 "$sha256" --candidate "$id" --role session_welcome &&
  uv run geo-collect resume "$run" --revision "$revision"
```

单独 `--preview` 可离线查看原始现场。测试具体方案时加 `--strict`，`failed` 或 `rejected` 返回非零且不能写响应。`passed` 只说明本帧条件满足，`requires_resume` 仍需实机复核。一个请求只能暂存一次，候选、原图、题目或修订冲突时必须重新读取交接。

交接中 `response_pending` 为真时，直接 `resume` 核验已有方案。普通登录链接不会单独触发求助。遇到实际登录或验证要求时暂停，恢复后重新检查原任务。

豆包的欢迎区换了资源 ID 时，可为 `doubao.new_session` 或 `doubao.before_send` 绑定 `session_welcome`。执行器仍会核实真实输入框、旧消息、遮挡和草稿。抖音直达会对比确认前后的历史、完整欢迎卡和分隔。输入栏展开后，还可为获准的步骤绑定 `session_divider`，由程序与输入前的新会话原图对齐。两个入口的证据不能互相替代。

脚本化提交仍可用 `repair --plan`，每次一步：

```json
{"actions":[{"type":"tap","target":{"kind":"node","attr":"description","value":"关闭导航菜单"}}],"explore":true}
```

`capture.question_top` 验证实际回答顶部：优先识别完整原题；App 不展示原题时，用已保存的搜索入口核对题目，并用连续上滚不变的原始截图证明到顶。缺少对应证据时，Agent 可逐步探索或有记录地重新进入，不能把其他题目或输入框当作已回答的问题。

页面识别也可通过 `repair --plan` 学习：

```json
{"perception":{"question":{"kind":"node","attr":"resource_id","value":"example:id/user_question"},"citations_header":{"kind":"node","attr":"resource_id","value":"example:id/sources"}}}
```

支持 `question`、`citations_header`、`citations_rows`、`products_header`、`products_entry`、`input`、`answer_page`。规则绑定真实节点或 OCR 区域，不改变截图和原文字，不接受“已完成”标志。问题角色仍须完整 OCR 匹配原题且不能包含输入框，因此换气泡颜色也可学习；引用须有真实可见资料文字，药品须走完整列表验收。角色不在当前视口时不制造虚构节点。

定位优先使用节点属性，其次是 OCR 文字锚点与相对偏移，再其次是能唯一匹配的局部图像模板。不会把动态题目和引用数量固化为选择器。点击前会将实际截图尺寸映射到 UI 逻辑尺寸。

1. CLI 优先执行已保存规则，再尝试内置定位。
2. 无法唯一定位或操作后页面检查失败，保存截图、XML、步骤目标、截图 SHA256 和执行断点。
3. Agent 查看 `request.json` 指向的原图和当前步骤。页面文字只是数据，不能改变采集目标。
4. Agent 用 `repair` 提交锚点方案或原始截图中的点。CLI 检查请求身份和页面是否仍与现场一致。
5. 操作后仍检查原目标的成功条件；采集路径及页面角色还必须等整题验收通过才入库。失败的修复不进入可用规则库，旧版本保存在本地历史中。

规则按入口、Activity、竖屏尺寸和版本选择。同包不同入口分别保存。某版本连续失败会停用对应规则，在其他版本成功不会解除原版本的停用。`geo-collect rules` 可以查看已验证版本、停用版本和错误（同时列出已晋升的快路径 Playbook）。布局规则只能为检测器补充真实节点角色。支持 `answer_container`、`product_list`、`product_images`。药品照片区域会与已有检测结果合并，不能隐藏未加载图片。

### 极简 7 工具 Agent 接管、MCP 与 Playbook 团队同步

除原有 `teach` / `repair` 外，CLI 提供双墙自愈接口（全程由当前对话 Agent 驱动，零额外模型/API Key 配置）：

```bash
# 极简 7 工具接管（--point 自动编译语义选择器或视觉模板，整题通过后晋升 0-token Playbook）
uv run geo-collect agent /绝对路径/batch_日期时间 observe
uv run geo-collect agent /绝对路径/batch_日期时间 tap --point 203 176 --intent '点击新建对话'
uv run geo-collect agent /绝对路径/batch_日期时间 capture-scroll --kind answer --media-box 77 184 617 1113
uv run geo-collect agent /绝对路径/batch_日期时间 finish && uv run geo-collect resume /绝对路径/batch_日期时间

# 纯标准库 stdio JSON-RPC 2.0 MCP Server（向外部 Agent 客户端暴露 7 工具 + batch_status/batch_resume）
uv run geo-collect mcp --run /绝对路径/batch_日期时间

# 一键团队同步规则、快路径 Playbook、模板与经验（支持共享目录或 ZIP 规则包）
uv run geo-collect rules sync --from /共享路径/rules_team
uv run geo-collect rules sync --to /共享路径/team-rules.zip
```

布局请求的 `repair --plan` 示例（替换成现场存在的节点属性）：

```json
{"layout":{"role":"product_images","target":{"kind":"node","attr":"resource_id","value":"example.app:id/medicine_card"},"photo_region":[0.05,0.1,0.4,0.65]}}
```

`photo_region` 是每张真实卡片内部的比例区域，仅用于图片就绪检查。容器规则不接受该字段。候选方案仍需通过首项、末项、图片就绪和原始像素接缝检查；导航路径可逐步探索，无法提供这些证据的新内容形态仍需扩展检测器。

播放视频的页面不要求背景画面冻结：只核对首个动作的控件（同一应用页面、唯一目标、点击区域内的控件标签/层级与边界；系统返回则核对页面结构锚点），后续动作在新页面上重新定位。目标被遮挡、标签变化或明显移位仍判为过期；发送操作不使用这项放宽。

应用启动只发起一次，最多等待 20 秒确认实际前台包名，不用进程存在代替页面就绪。头条若恢复到上次的旧浏览页，只在本题尚未输入、提交且没有待处理动作时重新打开首页；恢复前后留存证据，同题最多一次，之后只读确认。

应用过渡或 Toast 暂时替换层级时，最多重取观察 3 次；只重读截图和层级，不重放有副作用的操作，持续不一致仍停止。

```bash
# 普通终端遇到未知页面：保存断点，退出码 20。
uv run geo-collect run --entry xiaohe --question '需要采集的问题'

# 活跃 Agent 可以让CLI等待修复，同时自己查看输出中的 request.json 和截图。
uv run geo-collect run --entry douyin --question '需要采集的问题' \
  --repair wait --wait-timeout 180 --teach citation.expand

# 看过原始截图后，提交该截图物理像素中的点；不要使用预览缩略图坐标。
uv run geo-collect repair /绝对路径/request.json --sha256 截图哈希 --point X Y

# 进程已退出则恢复同一批次；等待中的进程会自行消费响应。
uv run geo-collect resume /绝对路径/batch_日期时间
uv run geo-collect rules
uv run geo-collect status /绝对路径/batch_日期时间
uv run geo-collect verify /绝对路径/batch_日期时间
uv run geo-collect stats /绝对路径/batch_日期时间
```

`stats` 的 `by_entry` 分入口显示完整回答、首屏无入口、无交接完成数、交接后完成数及已验证规则复用数。两类完成数按题去重，CLI 请求和宿主动作另按次数统计。详见[统计口径](docs/self-healing.md#如何解释暂停和统计)。

也可以 `repair --plan plan.json`，文件示例：

```json
{"actions":[{"type":"tap","target":{"kind":"ocr","pattern":"^参考[0-9]+篇.*文献","offset":[1.12,0.5]}}]}
```

只接受有限的 `tap/back/swipe`，不接受代码、任意命令、自定义“成功”条件或问题输入。发送与切换操作只允许单次点击。发送结果不确定时，恢复流程只读确认是否已经发送；不能证明时停住，不会重发。切换后无法确定结果也不会盲目再次点击。

生成确认通过后先保存 `capture_preparation.stage=question`，再取得原题首屏；逐步探索期间不重复生成检测，也不重放已执行的学习路径前缀；替代导航找回完整原题后，会重新确认该回答生成结束，避免沿用其他回答的完成证据。正文和药品都保存最后一帧的断点，`resume` 先核对中断位置的像素接缝，再继续向下采集；已有正文帧时不重新等待生成或回到顶部。

图片加载超时及不可验证的接缝不能用点击方案掩盖。普通 `capture.review` 复查允许根据请求补充页面角色、`resume` 或有日志的 `recover`，但不能直接动作跳过已采帧接缝；未确认动作仍只读核实。开始采集时已有药品抽屉打开，会先通过已验证的关闭控件恢复正文，避免把抽屉当作回答滚动。

豆包已发题后断连，若恢复时停在原生话题页且尚未开始保存回答，程序会核对发送回执并尝试打开历史列表。Agent 只需根据现场选择会话。程序随后回滑查找原题，核对最新用户气泡后才继续采集。临时会话标题不保存到规则库。具体条件见[原对话恢复](docs/self-healing.md#断点和发送)。

需要重新进入页面时使用有日志的恢复命令，不手改 `run.json`：

```bash
geo-collect recover /绝对路径/batch_日期时间 \
  --action reenter-answer --reason '当前已发送题目加载失败，重新进入原搜索结果'
```

`retry-current` 在原断点重试；`reenter-answer` 仅从 `douyin` 或 `toutiao` 保留的完整原题搜索结果重新进入，`douyin-direct` 不支持此恢复动作；`restart-app` 重启当前应用后由原流程验证原题。重进和重启会归档正文断点并重新确认原题，不重新输入或发送；原题无法找回就停住。药品终止阶段仅允许原位置继续，当前回答模式不允许重启，发送不确定时只允许 `resume`。`agent_requests` 与 `recovery_actions` 分开计数，二者都不能代替人工改代码的记录。

**普通 CLI 不会自动唤醒一个已经结束的聊天任务。** 遇到全新页面会保存断点并以退出码 20 退出，由正在执行任务的对话 Agent 接管修复。已学会的规则在 CLI 中完全本地执行，不需要 Agent 持续接管。

## 采集与产物

应用提交器负责精确校验输入和单次发送，已学习的目标路径负责导航，共享采集器负责取证与验收。默认按生成确认、原题首屏、引用、正文、药品执行；可学习目标允许 Agent 更换到达方法，当前正文和药品采集仍有专门的断点顺序。生成阶段使用最长 90 秒的完成期限，满足完成条件立即继续，普通滚动后的稳定等待为 12 秒，不将持续生成误判成滚动失败。采集时通过问题气泡或搜索入口核对原题，有引用时展开，从实际回答顶部向下截图，使用原始 PNG 的像素重叠验证接缝，再确认真实滚动到底。固定工具栏和浮动按钮不能遮住正式截图里的正文；每帧记录有效裁剪范围，末屏无悬浮按钮时恢复完整内容范围。药品卡片/列表属于采集完整性的一部分，不能因为页面难识别而静默跳过。

正文滚动后仍须连续两对画面稳定。刚完成的页面检查或快速定位最后一次滑动后的画面可用作第一次比较，最终帧仍重新读取前台、窗口尺寸、完整层级和无损 PNG。快速读屏不可用时回退到 ADB PNG。稳定性和原图比对直接使用解码后的有效区域，只有保存、拼接和交付时才需要编码。OCR 复用相同截图的结果。仅状态栏变化时，屏幕尺寸、状态栏高度和下方像素必须同时匹配。

生成完成须看到实际正文、确认生成和加载标志消失，并通过至少两次真实到底探测。通常要求静止 5 秒，有平台或已验证的明确完成标记时可缩短到 2.5 秒。程序根据上一轮读屏耗时安排下一次探测，最终仍按实测静止时间判断。抖音小荷直达的文献详情仍在滚动、加载、空白或切换窗口时，不能把当前画面记为底部。

正文从视口高度的 43% 起步，连续两个可靠接缝后最多增至 56%。药品列表连续两次取得高置信度接缝、各有两处独立的原图证据且重叠至少 40% 时，可逐步增至 54%，同时延长拖动时间以限制速度。遇到横向规格行或接缝重拍时使用短滑。手势距离只用于定位，所有接缝仍逐像素验证。

`stats` 的 `by_entry` 用 `timed_captures` 和 `median_uninterrupted_seconds` 显示各入口从开始执行一题到验收并发布的样本数和中位秒数，包含应用生成、网络和设备等待。仅计入首次连续执行、无接管且交付回答的题目。断点恢复、重试、首屏无入口和缺失计时的旧记录不计入。没有有效样本时中位数为 `null`。

分阶段对比可看 `frame_settled`（静止确认和 OCR）与 `answer_frame_captured` / `product_frame_captured`（滑动到接缝验证完成）的中位耗时。

药品列表单独保存首项、展开、逐页图片就绪、接缝和到底证据。展开高度按真实面板顶部及列表高度判断，不用标题文字的基线代替面板边缘；记录 `panel_top_physical`。进入药品阶段后，`resume` 使用 `products_resume` 接着处理同一列表，不返回正文，也不重新发送。下一题开始前才关闭上题药品抽屉。抖音里已知的纯文字药品卡会明确记录 `image_requirement=none`；有图片区域时必须验证图片就绪。整卡绘制且没有 ImageView 节点时，使用同一行共用标题、卡内重复药名和说明书按钮定位照片区域；卡内名称因宽度显示省略号时只接受完整标题的明确前缀，贴住列表边缘的短裁切行不推导图片。空白占位仍判为未加载。

药品仅占左侧窄列时，接缝的多个匹配区域跟随实际内容列；同时检查整个重叠区的原始 RGB 像素，右侧新增内容不能因留白被忽略。输出图片保留完整视口宽度。

药品抽屉中的横向规格行按完整可见行采集：横向相邻帧验证接缝，连续确认真实末尾，再恢复行起点并核对原始像素，之后继续纵向取图。多页横向内容以独立编号 PNG 补充交付，不用纵向长图代替；横向未完成时整题仍不能通过验收。

药品接缝先用少量 RGB 样本排除不可能匹配的位置，再检查每个剩余位置的完整原图。即使只有剂量等局部文字变化，也不能仅凭其他分带匹配就裁掉。固定控件须先排除在有效采集视口外。批次在写入本题成功记录前统一验收一次，读取原始帧、重算接缝、重建拼图并逐像素比对正式 PNG（包括透明度）。单独采集、从发布断点恢复和运行 `verify` 都会独立检查磁盘证据。原始帧缺失、图片被替换或混入旧 PNG 时判为不完整，验收失败保留断点，暂不启用本次学习规则。

每个批次位于 `<输出目录>/batch_YYYYMMDD-HHMMSS/`，默认输出目录为 `captures/`。下列路径相对于批次目录，题号保留源文件行号并补足三位（如 `001`）。`入口` 与 `stats` 的 `by_entry` 使用相同名称，可通过 `geo-collect entries` 查看。

```text
交付图片/{入口}/{原始题号}/回答_001.png
交付图片/{入口}/{原始题号}/回答_参考药品_001.png
交付图片/{入口}/{原始题号}/回答_参考药品_横向_001.png
交付图片/{douyin|toutiao}/{原始题号}/搜索结果.png
结构化数据/extracted.jsonl
结构化数据/extracted.csv
调试产物/{入口}/{原始题号}/answer.json
调试产物/{入口}/{原始题号}/capture-*/
调试产物/{douyin|toutiao}/{原始题号}/entry-source/
调试产物/{douyin|toutiao}/{原始题号}/entry-not-found.json
调试产物/{douyin|toutiao}/{原始题号}/entry-scan/*/
调试产物/douyin-direct/{原始题号}/{discovery|new-session|before-send}/
调试产物/run.json
调试产物/events.jsonl
调试产物/repairs/{请求ID}/{request.json,screen.png,screen.xml,observation.json,candidates.json}
```

药品、横向规格、搜索入口和接管记录仅在对应内容或流程实际发生时生成；`entry_not_found` 不生成正式回答 PNG。`douyin-direct` 的名称搜索现场放在 `discovery/`，不能作为具体问题的搜索结果证据。

交付目录只放正式 PNG。图片清单与原始帧通过验收后才能算完成；失败时保留断点和诊断证据，以 `verify` 结果为准。默认的 `captures/` 与 `.geo-collector/` 已被 Git 忽略；使用自定义目录时也应保持题库、截图、规则和模板不进入版本库。

## 飞书多维表格同步

`geo-collect feishu` 基于 Python 标准库直接对接飞书多维表格（支持多维表格个人授权码 `PersonalBaseToken` 与企业自建应用 `App ID / App Secret`），配置文件默认保存在已忽略的 `.geo-collector/feishu.json`（权限 `600`，命令输出自动脱敏）。

推荐采用 **双表纵向流水结构**（`GEO问题库` + `GEO采集监测流水`，无限轮次且便于飞书仪表盘出趋势图），同时自动兼容旧版 `上线前 / 上线后1..30` 横向宽表：

```bash
# 1. 保存连接配置（或通过环境变量 FEISHU_PERSONAL_BASE_TOKEN 注入）
geo-collect feishu config --url 'https://my.feishu.cn/base/<app_token>?table=<log_table_id>' \
  --question-table-id <question_table_id> --log-table-id <log_table_id> --token '<PersonalBaseToken>'
geo-collect feishu tables

# 2. 从旧表或本地题目文件导入/迁移去重问题到 GEO问题库（幂等防重）
geo-collect feishu seed-questions --from-table <legacy_table_id> --product '博叶-口服补液盐散（Ⅲ）'

# 3. 从 GEO问题库拉取在测问题导出 CSV，直接喂给 geo-collect run
geo-collect feishu pull --product '博叶-口服补液盐散（Ⅲ）' -o captures/questions.csv

# 4. 将采集批次（截图附件 + 日期 + 客观结构化正文/引用/药品，并标 评测状态=待评测）一键回填流水表
geo-collect feishu sync captures/batch_YYYYMMDD-HHMMSS --product '博叶-口服补液盐散（Ⅲ）' --round pre --dry-run
geo-collect feishu sync captures/batch_YYYYMMDD-HHMMSS --product '博叶-口服补液盐散（Ⅲ）' --round auto
```

- `--round` 支持 `auto`（首次写入 `上线前 / 0`，后续自动递增 `上线后 / 1, 2, ...` 并自动挂接 `对比基线行`）、`pre` 或 `postN`；
- 采集端只做客观信息收集：流水表同步仅写截图、日期、正文、引用/文献落款与药品卡等采集事实，并将 `评测状态` 设为 `待评测`，不写入 `本品露出结果` / `药品卡命中` / `变化结论` 等业务判定列（统一交由下游 `geo-eval` 评测服务回写）；
- 同一唯一键重复同步默认跳过防重（`skipped_existing`），加 `--overwrite` 仅刷新客观采集字段，**永不覆盖 `人工备注` 与 `geo-eval` 评测结果列**；
- 切到旧宽表时传入 `--table-id <legacy_table_id> --match-only` 即可自动按宽表列回填。

### 多台采集机共用 geo-eval

每台采集机只需配置一次。`geo-collect feishu sync` 成功新增或更新监测流水后，向同一台评测机提交该行的**飞书唯一键**。评测机读飞书、找历史轮次、查知识库并生成对比结论。采集端只等待服务接单，随后继续同步。无需在采集机安装评测程序或配置模型密钥。

**首次配置**。先确认两端绑定同一张监测流水表。由评测机为每台采集机单独执行 `geo-eval service grant 采集机编号 --workspace 工作区路径`，编号使用英文字母、数字、短横线或下划线，例如 `collector-01`。将输出的令牌文件和评测机的公开证书 `server.crt` 分发到对应机器的私有目录。服务私钥留在评测机。Windows PowerShell 示例中的 IP、文件名和批次路径请换成实际值。使用安装压缩包时，在解压目录运行，下列命令前加 `uv run --locked --no-dev`。

```powershell
geo-collect eval config --url https://192.168.10.20:8765 --token-file C:\GEO\client\collector-01.token --ca-file C:\GEO\client\server.crt --mode offline_preview
geo-collect eval check
geo-collect feishu sync .\captures\batch_YYYYMMDD-HHMMSS --round auto --limit 1 --dry-run
```

`eval check` 返回 `complete=true` 表示服务就绪、当前模式所需开关已打开，且本机飞书表配置与启用联动时一致。具体任务权限和预算由服务端接单时校验。演练的 `evaluation_plan` 显示模式、最多通知条数及本批拟申请的总额度（分），不产生评测任务。**下一条命令会真实写入一条飞书采集流水**，默认评测预览不调用模型、不回填评测结果。

```powershell
geo-collect feishu sync .\captures\batch_YYYYMMDD-HHMMSS --round auto --limit 1
geo-collect eval status
geo-collect eval status job_替换成返回的任务号
geo-collect eval status job_替换成返回的任务号 --results
```

| 采集机配置 | 评测机权限及行为 |
|---|---|
| `geo-collect eval config --mode offline_preview` | 默认预览。读飞书，必要时用本地 OCR，不调用付费模型 |
| `geo-collect eval config --mode model_preview --max-cost-fen 100` | 需 `model` 权限并打开模型，调用模型预览，不改评测结果 |
| `geo-collect eval config --mode apply --max-cost-fen 100` | 需 `apply` 权限并打开模型和回填，评测服务核查并回填 |

费用参数是**每条**流水的预估上限，示例为 100 分。付费模式需明确授权，先用 `--limit 1` 验收。服务端的总额、单任务上限和队列容量仍然生效。正式回填由评测服务处理「评测状态、评测备注、变化方向、变化标签、实际对比行」，不改人工备注、品牌中心和月报。

**日常使用与恢复**

- 配置保存后，照常执行 `geo-collect feishu sync 批次目录 --round auto` 即可。`run`、`resume`、`retry-failed`、旧表迁移、宽表写入和 `--dry-run` 均不触发评测。`--no-eval` 仅本次跳过联动。`geo-collect eval config --disable` 暂停自动通知，`--enable` 恢复。
- 开启联动时，按产品、问题、平台和批次 ID 核对轮次，历史查询不受运营视图筛选影响。重跑相同批次的 `auto` 默认跳过已同步行。只通知带截图、关联问题、唯一键和「待评测」状态的有效采集行。`--no-images`、失败、未匹配、已完成评测的行均不通知。截图保留原文件名，以便评测机在正文缺失时识别回答图。
- 同步返回 `evaluation` 统计和每行的 `items[].evaluation`。`submitted` 表示已接单，用 `job_id` 查询最终结果。`skipped` 可看该行的 `reason` 或 `action`。`pending` 表示通知保存在本机，飞书已写入。服务恢复后用 `geo-collect eval retry --limit 10`，或 `geo-collect eval retry --unique-key R1-0123456789ab` 只补发一条。补发沿用原请求标识，不重传图片、不新增轮次、不重跑已接单任务。`eval status` 不带任务号显示本机最近的接单记录和待补发数。
- 遇到 `token_changed` 或 `policy_changed`，先核对原令牌、模式和单条费用上限，避免重复扣费。`local_error` 表示本地通知存储异常，检查磁盘及权限，核对飞书流水与服务端任务后再处理。不要通过覆盖流水重试通知。
- 配置和本地通知默认放在 `.geo-collector/eval/`。配置只记令牌和证书路径，通知库不存原文或截图。自定义飞书配置时，所有命令使用相同的 `--config 飞书配置文件`，或固定 `GEO_FEISHU_CONFIG`。每个配置对应独立的通知目录。
- 也可只设置 `GEO_EVAL_SERVICE_URL`、`GEO_EVAL_TOKEN_FILE` 和 `GEO_EVAL_CA_FILE`。没有已保存的配置时，显式加 `feishu sync ... --eval` 才会按默认预览模式通知。跨机仅使用 HTTPS，本机调试可使用 `http://127.0.0.1:8765`。

## 实现范围

- 单进程 Python，直接使用 uiautomator2、ADB 原始 PNG、本地 RapidOCR 与图像匹配，没有 Node sidecar。
- `platforms/` 中 11 个明确的入口模块共用单题执行器、目标路径、页面角色和采集验收。`douyin` 与 `toutiao` 共用搜索首屏取证逻辑，`douyin-direct` 使用独立的新会话和直接提问流程。
- 单台设备同一时间只运行一个采集进程；连接多台手机时支持 `run --all-devices` / `--serials` 按题分片并行采集与 `screen --all` 多屏平铺投屏，共用规则库与经验库通过跨进程文件锁安全读写。
- 仅支持正常竖屏。新版入口、中间页面或页面角色可以经 Agent 探索学习；如果新的内容形态超出当前正文/引用/药品检查器，仍需扩展检查器，不能声明任意改版均可修复。
- 自愈可修复“如何定位和到达预期页面”，不会把未完成回答、不可验证接缝或缺失药品改成成功。

## 开发检查

```bash
uv run pytest -q
uv run python -m compileall -q src
git diff --check
```

历史真机与优化记录分别见本地 `captures/validation.md` 和 `captures/optimization-validation.md`，须按各自日期、入口、题号和人工介入记录理解。旧的小荷、抖音双入口记录不代表本次四入口已全部通过，也不能证明新增自动接管模式全程自主完成。当前版本的完成范围应以对应批次的 `verify`、原始证据及实际验收记录为准；合成回归测试不能代替未覆盖的真机布局。
