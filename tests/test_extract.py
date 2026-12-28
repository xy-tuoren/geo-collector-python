from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from geo_collector import cli
from geo_collector.extract import extract_run, make_unique_key, normalize_question


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_obs(
    step_dir: Path,
    *,
    package: str,
    activity: str = "MainActivity",
    size: tuple[int, int] = (1272, 2800),
    nodes: list[dict] | None = None,
    texts: list[dict] | None = None,
    screenshot_hash: str = "h1",
) -> None:
    _write_json(
        step_dir / "observation.json",
        {
            "package": package,
            "activity": activity,
            "logical_size": list(size),
            "physical_size": list(size),
            "nodes": nodes or [],
            "texts": texts or [],
            "screenshot_hash": screenshot_hash,
        },
    )


def _node(text: str, bounds: list[int], cls: str = "android.widget.TextView", *, clickable: bool = False) -> dict:
    return {
        "text": text,
        "description": "",
        "resource_id": "",
        "class_name": cls,
        "bounds": bounds,
        "clickable": clickable,
        "scrollable": False,
        "package": "",
    }


def _ocr(text: str, bounds: list[int], confidence: float = 0.98) -> dict:
    return {"text": text, "bounds": bounds, "confidence": confidence}


def test_normalize_and_unique_key():
    assert normalize_question("  发烧\u200b  吃什么   退烧药 ") == "发烧 吃什么 退烧药"
    assert make_unique_key("xiaohe", "发烧吃什么退烧药", "感冒发烧") == "感冒发烧|xiaohe|发烧吃什么退烧药"
    assert make_unique_key("doubao", "发烧吃什么退烧药") == "doubao|发烧吃什么退烧药"


def test_questions_parser_csv_tsv_and_category(tmp_path: Path):
    csv_file = tmp_path / "q.csv"
    csv_file.write_text("类别,问题\n感冒发烧,发烧吃什么退烧药\n消化科,胃痛吃什么药\n", encoding="utf-8-sig")
    args = SimpleNamespace(questions_file=csv_file, question=None, question_index="", category=None)
    items = cli.questions(args)
    assert items == [
        {"index": 1, "text": "发烧吃什么退烧药", "category": "感冒发烧"},
        {"index": 2, "text": "胃痛吃什么药", "category": "消化科"},
    ]

    # Reversed English headers + --question-index
    csv_rev = tmp_path / "rev.csv"
    csv_rev.write_text("question,category\n头痛怎么办,神经科\n咳嗽吃什么药,呼吸科\n", encoding="utf-8")
    items_rev = cli.questions(SimpleNamespace(questions_file=csv_rev, question=None, question_index="2", category=None))
    assert items_rev == [{"index": 2, "text": "咳嗽吃什么药", "category": "呼吸科"}]

    # Headerless TSV
    tsv_file = tmp_path / "q.tsv"
    tsv_file.write_text("儿科\t宝宝发烧怎么办\n", encoding="utf-8")
    items_tsv = cli.questions(SimpleNamespace(questions_file=tsv_file, question=None, question_index="", category=None))
    assert items_tsv == [{"index": 1, "text": "宝宝发烧怎么办", "category": "儿科"}]

    # Plain TXT stays line-by-line (commas preserved) + optional --category
    txt_file = tmp_path / "q.txt"
    txt_file.write_text("发烧,头疼吃什么药\n", encoding="utf-8")
    items_txt = cli.questions(SimpleNamespace(questions_file=txt_file, question=None, question_index="", category="通用"))
    assert items_txt == [{"index": 1, "text": "发烧,头疼吃什么药", "category": "通用"}]

    # Single --question + --category
    single = cli.questions(SimpleNamespace(questions_file=None, question="发烧吃什么退烧药", question_index="", category="发热"))
    assert single == [{"index": 1, "text": "发烧吃什么退烧药", "category": "发热"}]


def test_extract_run_covers_all_port_patterns(tmp_path: Path):
    run_dir = tmp_path / "batch_test"
    tasks = [
        {"entry": "xiaohe", "index": 1, "text": "发烧吃什么退烧药", "category": "发热", "status": "complete", "outcome": "captured"},
        {"entry": "doubao", "index": 1, "text": "发烧吃什么退烧药", "category": "发热", "status": "complete", "outcome": "captured"},
        {"entry": "douyin-direct", "index": 1, "text": "发烧吃什么退烧药", "category": "发热", "status": "complete", "outcome": "captured"},
        {"entry": "toutiao", "index": 1, "text": "发烧吃什么退烧药", "category": "发热", "status": "complete", "outcome": "captured"},
        {"entry": "qianwen", "index": 1, "text": "发烧吃什么退烧药", "category": "发热", "status": "complete", "outcome": "captured"},
        {"entry": "douyin", "index": 2, "text": "冷门问题", "category": "其他", "status": "complete", "outcome": "entry_not_found"},
    ]
    _write_json(run_dir / "调试产物" / "run.json", {"status": "complete", "tasks": tasks})

    # 1. Xiaohe 3.6.0: XML body + OCR citations across 2 frames + XML inline 3-card carousel
    xh_cap = run_dir / "调试产物" / "xiaohe" / "001" / "capture-xh"
    xh_cap.mkdir(parents=True)
    _make_obs(
        xh_cap / "008-first-frame",
        package="com.aurora.xiaohe.aidoctor",
        nodes=[
            _node("发烧吃什么退烧药", [700, 600, 1150, 670]),
            _node("成人发烧常用的退烧药有两种，都是非处方的解热镇痛药：", [65, 1750, 1200, 1900]),
        ],
        texts=[
            _ocr("参考1篇医学文献和2篇药品说明", [80, 760, 760, 820]),
            _ocr("1. 疼痛专业", [80, 860, 420, 910]),
            _ocr("人卫社", [1050, 860, 1200, 910]),
            _ocr("2. 布洛芬_药品说明书", [80, 940, 560, 990]),
            _ocr("药监局", [1050, 940, 1200, 990]),
        ],
        screenshot_hash="xh1",
    )
    _make_obs(
        xh_cap / "009-scroll",
        package="com.aurora.xiaohe.aidoctor",
        nodes=[
            _node("对乙酰氨基酚适合大多数人，注意不要超量服用。", [65, 600, 1200, 720]),
            _node("参考药品", [65, 800, 300, 860]),
            _node("施宁·对乙酰氨基酚干混悬剂", [80, 1200, 520, 1280]),
            _node("6.5g：0.5g（以对乙酰氨基酚计）", [80, 1300, 520, 1350]),
            _node("医保乙类", [80, 1370, 220, 1410]),
            _node("药物指南", [150, 1440, 420, 1500]),
            _node("美林·布洛芬混悬液", [600, 1200, 1020, 1280]),
            _node("2%*100ml", [600, 1300, 850, 1350]),
            _node("原研药", [600, 1370, 740, 1410]),
            _node("药物指南", [660, 1440, 940, 1500]),
        ],
        texts=[
            _ocr("3. 对乙酰氨基酚_药品说明书", [80, 460, 620, 510]),
            _ocr("药监局", [1050, 460, 1200, 510]),
        ],
        screenshot_hash="xh2",
    )
    _write_json(
        run_dir / "调试产物" / "xiaohe" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": True,
            "citations_expanded": True,
            "frame_files": [str(xh_cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 440, 1272, 2200]}] * 2,
            "seams": [{"overlap": 400, "verified": True}],
            "products": {"present": True, "mode": "inline", "complete": True},
            "image_paths": [str(run_dir / "交付图片" / "xiaohe" / "001" / "回答_001.png")],
        },
    )

    # 2. Doubao: single full-answer XML node
    db_cap = run_dir / "调试产物" / "doubao" / "001" / "capture-db"
    db_cap.mkdir(parents=True)
    _make_obs(
        db_cap / "008-first-frame",
        package="com.larus.nova",
        nodes=[
            _node("发烧吃什么退烧药", [700, 400, 1200, 500]),
            _node("常用安全退烧药\n\u200b\n首选对乙酰氨基酚和布洛芬，切勿叠加服用。", [80, 560, 1200, 1800]),
        ],
        screenshot_hash="db1",
    )
    _write_json(
        run_dir / "调试产物" / "doubao" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": False,
            "citations_expanded": False,
            "frame_files": [str(db_cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 340, 1252, 2100]}],
            "seams": [],
            "products": {"present": False, "mode": "none", "complete": True},
            "image_paths": [],
        },
    )

    # 3. Douyin-direct: 0 XML body + capture OCR + citation detail + drawer with clipped sliver + dedupe merge
    dd_cap = run_dir / "调试产物" / "douyin-direct" / "001" / "capture-dd"
    dd_cap.mkdir(parents=True)
    _make_obs(
        dd_cap / "003-citations-expanded",
        package="com.ss.android.ugc.aweme",
        texts=[
            _ocr("参考1篇医学文献和1篇药品说明", [80, 620, 760, 680]),
            _ocr("1. 解热镇痛抗炎品类发展...", [80, 720, 720, 780]),
            _ocr("权威论著", [1020, 720, 1200, 780]),
            _ocr("2. 布洛芬_药品说明书", [80, 810, 600, 870]),
            _ocr("药监局", [1040, 810, 1200, 870]),
        ],
    )
    _make_obs(
        dd_cap / "004-citation-detail-01",
        package="com.ss.android.ugc.aweme",
        texts=[
            _ocr("解热镇痛抗炎品类发展蓝皮书", [80, 420, 900, 490]),
            _ocr("权威论著", [80, 520, 260, 570]),
            _ocr("出版社：中国医药科技出版社", [80, 600, 720, 660]),
        ],
    )
    _make_obs(
        dd_cap / "005-first-frame",
        package="com.ss.android.ugc.aweme",
        nodes=[_node("小荷AI医生", [240, 190, 570, 260])],
        texts=[
            _ocr("参考1篇医学文献和1篇药品说明", [80, 620, 760, 680]),
            _ocr("1. 解热镇痛抗炎品类发展...", [80, 720, 720, 780]),
            _ocr("2. 布洛芬_药品说明书", [80, 810, 600, 870]),
            _ocr("成人发烧常用的退烧药主要有两种。", [80, 1000, 960, 1060]),
        ],
        screenshot_hash="dd1",
    )
    _make_obs(
        dd_cap / "006-scroll",
        package="com.ss.android.ugc.aweme",
        nodes=[_node("小荷AI医生", [240, 190, 570, 260])],
        texts=[
            _ocr("2. 布洛芬_药品说明书", [80, 460, 600, 520]),
            _ocr("成人发烧常用的退烧药主要有两种。", [80, 600, 960, 660]),
            _ocr("布洛芬和对乙酰氨基酚二选一即可。", [80, 1100, 960, 1160]),
            _ocr("参考药品", [90, 1500, 320, 1570]),
            _ocr("上海信谊天平·布洛芬...", [340, 1650, 900, 1710]),
        ],
        screenshot_hash="dd2",
    )
    _make_obs(
        dd_cap / "016-products-fullscreen-first",
        package="com.ss.android.ugc.aweme",
        nodes=[
            _node("", [74, 1439, 1198, 1733], cls="android.widget.FrameLayout"),
            _node("", [74, 1733, 1198, 2027], cls="android.widget.FrameLayout"),
            # Clipped bottom sliver (bh = 125 < 0.72 * 294) must be ignored
            _node("", [74, 2615, 1198, 2740], cls="android.widget.FrameLayout"),
        ],
        texts=[
            _ocr("上海信谊天平·布洛芬...", [327, 1495, 906, 1557]),
            _ocr("0.3g*24粒", [320, 1579, 548, 1638]),
            _ocr("参考价5.8-8.6元", [567, 1584, 884, 1632]),
            _ocr("购买", [990, 1529, 1111, 1598]),
            _ocr("泰宝·布洛芬缓释胶囊", [323, 1789, 862, 1851]),
            _ocr("0.3g", [313, 1868, 433, 1940]),
            _ocr("参考价9元", [445, 1874, 654, 1927]),
            _ocr("医保乙类", [698, 1877, 874, 1927]),
            _ocr("购买", [990, 1823, 1111, 1892]),
            _ocr("ロ", [322, 2660, 370, 2710]),
        ],
    )
    _write_json(
        run_dir / "调试产物" / "douyin-direct" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": True,
            "citations_expanded": True,
            "frame_files": [str(dd_cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 424, 1272, 2238]}] * 2,
            "seams": [{"overlap": 350, "verified": True}],
            "products": {"present": True, "mode": "drawer", "complete": True, "viewport_physical": [4, 1383, 1268, 2740]},
            "image_paths": [],
        },
    )

    # 4. Toutiao: WebView parent + leaf child XML deduplication
    tt_cap = run_dir / "调试产物" / "toutiao" / "001" / "capture-tt"
    tt_cap.mkdir(parents=True)
    _make_obs(
        tt_cap / "010-first-frame",
        package="com.ss.android.article.news",
        nodes=[
            _node("根据年龄选择退烧药。 1. 成人选对乙酰氨基酚或布洛芬。2. 3个月以下及时就医。", [98, 536, 1104, 1436]),
            _node("根据年龄选择退烧药。", [98, 536, 1104, 627]),
            _node("1. 成人选对乙酰氨基酚或布洛芬。", [98, 669, 1104, 944]),
            _node("2. 3个月以下及时就医。", [98, 986, 1104, 1169]),
        ],
        screenshot_hash="tt1",
    )
    _write_json(
        run_dir / "调试产物" / "toutiao" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": False,
            "citations_expanded": False,
            "frame_files": [str(tt_cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 350, 1272, 2200]}],
            "seams": [],
            "products": {"present": False, "mode": "none", "complete": True},
            "image_paths": [],
        },
    )

    # 5. Qianwen: XML body + XML citation sheet
    qw_cap = run_dir / "调试产物" / "qianwen" / "001" / "capture-qw"
    qw_cap.mkdir(parents=True)
    _make_obs(
        qw_cap / "006-citation-sheet-first",
        package="com.aliyun.tongyi",
        size=(1080, 2400),
        nodes=[
            _node("发烧吃什么退烧药", [265, 283, 1047, 408]),
            _node("参考来源（2）", [55, 633, 365, 732]),
            _node("1.药品说明书对乙酰氨基酚片", [77, 820, 1003, 883]),
            _node("2.药品说明书布洛芬片", [77, 1221, 767, 1287]),
        ],
    )
    _make_obs(
        qw_cap / "014-first-frame",
        package="com.aliyun.tongyi",
        size=(1080, 2400),
        nodes=[
            _node("参考了2篇资料，来自 药监局数据中心 等", [72, 495, 777, 547]),
            _node("优先单一退热药，根据体温和年龄按说明书给药。", [33, 579, 1047, 867]),
        ],
        screenshot_hash="qw1",
    )
    _write_json(
        run_dir / "调试产物" / "qianwen" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": True,
            "citations_expanded": True,
            "citation_sheet": {
                "present": True,
                "header": "参考来源(2)",
                "frame_viewports": [{"viewport_physical": [0, 781, 1064, 2356]}],
            },
            "frame_files": [str(qw_cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 400, 1080, 2100]}],
            "seams": [],
            "products": {"present": False, "mode": "none", "complete": True},
            "image_paths": [],
        },
    )

    summary = extract_run(run_dir)
    assert summary["tasks"] == 6
    assert summary["captured"] == 5
    assert summary["with_product_card"] == 2
    assert summary["total_product_cards"] == 4

    records = [json.loads(line) for line in Path(summary["jsonl"]).read_text(encoding="utf-8").splitlines()]
    by_key = {r["unique_key"]: r for r in records}

    # Xiaohe checks
    xh = by_key["发热|xiaohe|发烧吃什么退烧药"]
    assert xh["has_product_card"] is True and xh["product_card_mode"] == "inline"
    assert xh["product_scan_coverage"] == "active"
    assert [c["brand"] for c in xh["product_cards"]] == ["施宁", "美林"]
    assert xh["product_cards"][0]["spec"] == "6.5g：0.5g（以对乙酰氨基酚计）"
    assert xh["product_cards"][0]["truncated"] is False
    assert xh["citations_count"] == 3
    assert xh["citations"][0] == {"index": 1, "title": "疼痛专业", "tag": "人卫社"}
    assert "施宁" not in xh["answer_text"]
    assert "成人发烧常用的退烧药" in xh["answer_text"]

    # Doubao checks
    db = by_key["发热|doubao|发烧吃什么退烧药"]
    assert db["answer_source"] == "xml"
    assert db["product_scan_coverage"] == "passive_only"
    assert "\u200b" not in db["answer_text"]
    assert "首选对乙酰氨基酚和布洛芬" in db["answer_text"]

    # Douyin-direct checks
    dd = by_key["发热|douyin-direct|发烧吃什么退烧药"]
    assert dd["answer_source"] == "capture_ocr"
    assert dd["has_product_card"] is True and dd["product_card_mode"] == "drawer"
    assert dd["product_card_count"] == 2
    assert dd["product_cards"][0]["truncated"] is True
    assert dd["product_cards"][1]["tags"] == ["医保乙类"]
    assert dd["citations_count"] == 2
    assert dd["citations"][0]["title"] == "解热镇痛抗炎品类发展蓝皮书"
    assert "中国医药科技出版社" in dd["citations"][0].get("detail", "")
    assert "布洛芬_药品说明书" not in dd["answer_text"]
    assert "上海信谊天平" not in dd["answer_text"]
    assert "二选一即可" in dd["answer_text"]

    # Toutiao checks (no parent/child duplication)
    tt = by_key["发热|toutiao|发烧吃什么退烧药"]
    assert tt["answer_source"] == "xml"
    assert tt["answer_text"].count("根据年龄选择退烧药") == 1
    assert "3个月以下及时就医" in tt["answer_text"]

    # Qianwen checks
    qw = by_key["发热|qianwen|发烧吃什么退烧药"]
    assert qw["answer_source"] == "xml"
    assert qw["product_scan_coverage"] == "passive_only"
    assert qw["citations_count"] == 2
    assert qw["citations"][0]["title"] == "药品说明书对乙酰氨基酚片"
    assert "参考了2篇资料" not in qw["answer_text"]

    # Entry not found checks
    nf = by_key["其他|douyin|冷门问题"]
    assert nf["outcome"] == "entry_not_found"
    assert nf["has_product_card"] is False
    assert nf["answer_source"] == "none"

    # CSV UTF-8-SIG check
    csv_raw = Path(summary["csv"]).read_bytes()
    assert csv_raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(csv_raw.decode("utf-8-sig").splitlines()))
    assert len(rows) == 6
    assert rows[2]["product_card_count"] == "2"


def test_extract_fleet_and_cli_subcommand(tmp_path: Path, capsys):
    fleet_dir = tmp_path / "fleet_test"
    shard1 = fleet_dir / "devices" / "dev1" / "batch_1"
    shard2 = fleet_dir / "devices" / "dev2" / "batch_2"
    for sdir, idx, q in [(shard1, 1, "问题一"), (shard2, 2, "问题二")]:
        cap = sdir / "调试产物" / "doubao" / f"{idx:03d}" / "capture-1"
        cap.mkdir(parents=True)
        _make_obs(
            cap / "008-first-frame",
            package="com.larus.nova",
            nodes=[_node(f"{q}的完整医学科普回答内容，供测试提取验证。", [60, 500, 1000, 900])],
        )
        _write_json(
            sdir / "调试产物" / "doubao" / f"{idx:03d}" / "answer.json",
            {
                "outcome": "captured",
                "citations_found": False,
                "citations_expanded": False,
                "frame_files": [str(cap / "frame-001.png")],
                "frame_viewports": [{"viewport_physical": [0, 300, 1080, 2000]}],
                "seams": [],
                "products": {"present": False, "mode": "none", "complete": True},
                "image_paths": [],
            },
        )
        _write_json(
            sdir / "调试产物" / "run.json",
            {"status": "complete", "tasks": [{"entry": "doubao", "index": idx, "text": q, "status": "complete", "outcome": "captured"}]},
        )
    _write_json(
        fleet_dir / "fleet.json",
        {"devices": [{"serial": "dev1", "run_directory": str(shard1)}, {"serial": "dev2", "run_directory": str(shard2)}]},
    )

    rc = cli.main(["extract", str(fleet_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tasks"] == 2
    assert out["captured"] == 2
    lines = Path(out["jsonl"]).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["index"] for line in lines] == [1, 2]


def test_extract_citation_detail_bottom_wrapped_companies(tmp_path: Path):
    run_dir = tmp_path / "batch_cd_bottom"
    _write_json(
        run_dir / "调试产物" / "run.json",
        {
            "status": "complete",
            "tasks": [
                {
                    "entry": "douyin-direct",
                    "index": 1,
                    "text": "宝宝拉肚子怎么办？",
                    "category": "博叶-口服补液盐散（Ⅲ）",
                    "status": "complete",
                    "outcome": "captured",
                }
            ],
        },
    )
    cap = run_dir / "调试产物" / "douyin-direct" / "001" / "capture-cd1"
    cap.mkdir(parents=True)

    _make_obs(
        cap / "003-citations-expanded",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("参考3篇医学文献和1篇药品说明", [50, 520, 760, 580]),
            _ocr("1. 益生菌儿科临床应用循证指南", [50, 620, 760, 680]),
            _ocr("2. 腹泻治疗：医生和高年资卫生工作者使用手册（第...", [50, 720, 900, 780]),
            _ocr("3. 儿童急性感染性腹泻病诊疗规范(2020年版)", [50, 820, 880, 880]),
            _ocr("4. 口服补液盐_药品说明书", [50, 920, 620, 980]),
            _ocr("药监局", [900, 920, 1020, 980]),
        ],
    )
    # 1) Multi-screen detail with 3-line wrapped company names + orphan '·上传' line
    _make_obs(
        cap / "004-citation-detail-01",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("11:22 …", [41, 25, 244, 75]),
            _ocr("←", [52, 160, 129, 228]),
            _ocr("小荷AI医生", [415, 163, 666, 221]),
            _ocr("益生菌儿科临床应用循证指南", [58, 306, 939, 372]),
            _ocr("指南共识", [50, 417, 237, 488]),
            _ocr("发布机构：中华预防医学会微生态学分会儿科学组", [58, 523, 936, 566]),
            _ocr("● 益生菌可缩短儿童急性腹泻病程。", [55, 841, 998, 884]),
            _ocr("查看资料原文", [400, 2127, 679, 2177]),
            _ocr("以上资料由相关企业上传", [352, 2241, 729, 2280]),
        ],
    )
    _make_obs(
        cap / "005-citation-detail-01-bottom",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("11:22 …", [41, 25, 244, 75]),
            _ocr("小荷AI医生", [415, 163, 666, 221]),
            _ocr("● 益生菌可缩短儿童急性腹泻病程。", [55, 537, 998, 581]),
            _ocr("部分益生菌辅剂含有牛奶成分。", [99, 1572, 680, 1616]),
            _ocr("AI生成，仅供参考", [53, 1656, 327, 1695]),
            _ocr("青岛东海药业有限公司|深圳市康哲药业有限公司|健民", [50, 1785, 1038, 1827]),
            _ocr("药业集团股份有限公司|通化金马药业集团股份有限公司", [50, 1843, 1042, 1886]),
            _ocr("·上传", [46, 1893, 160, 1952]),
            _ocr("查看资料原文", [400, 2127, 679, 2177]),
            _ocr("以上资料由相关企业上传", [352, 2241, 729, 2280]),
        ],
    )
    # 2) Single-screen detail (no -bottom frame) with wrapped title + single company
    _make_obs(
        cap / "006-citation-detail-02",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("腹泻治疗：医生和高年资卫生工", [56, 303, 1010, 375]),
            _ocr("作者使用手册（第四次修订）", [56, 393, 903, 467]),
            _ocr("指南共识", [64, 516, 224, 567]),
            _ocr("● 轻中度脱水首选口服补液盐。", [53, 931, 999, 975]),
            _ocr("AI生成，仅供参考", [53, 1300, 329, 1344]),
            _ocr("西安安健药业·上传", [50, 1429, 393, 1478]),
            _ocr("查看资料原文", [398, 2125, 677, 2175]),
            _ocr("以上资料由相关企业上传", [349, 2236, 732, 2283]),
        ],
    )
    # 3) Bottom frame where disclaimer line is absent (fallback attribution parsing)
    _make_obs(
        cap / "007-citation-detail-03",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("儿童急性感染性腹泻病诊疗规范(2020年版)", [59, 306, 1008, 372]),
            _ocr("指南共识", [49, 505, 238, 582]),
            _ocr("● 推荐使用低渗口服补液盐。", [53, 930, 1024, 974]),
        ],
    )
    _make_obs(
        cap / "008-citation-detail-03-bottom",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[
            _ocr("● 推荐使用低渗口服补液盐。", [53, 345, 1024, 389]),
            _ocr("可配合预防脱水措施。", [99, 1558, 999, 1601]),
            _ocr("浙江苏可安药业|太极集团重庆涪陵制药", [50, 1842, 1033, 1884]),
            _ocr("厂有限公司·上传", [50, 1899, 353, 1943]),
            _ocr("查看资料原文", [400, 2127, 679, 2177]),
            _ocr("以上资料由相关企业上传", [352, 2241, 729, 2280]),
        ],
    )
    _make_obs(
        cap / "009-first-frame",
        package="com.ss.android.ugc.aweme",
        size=(1080, 2400),
        texts=[_ocr("宝宝拉肚子首要任务是预防脱水，及时口服补液盐。", [60, 700, 980, 760])],
        screenshot_hash="cd_body_1",
    )
    _write_json(
        run_dir / "调试产物" / "douyin-direct" / "001" / "answer.json",
        {
            "outcome": "captured",
            "citations_found": True,
            "citations_expanded": True,
            "citation_details": {
                "required": True,
                "present": True,
                "complete": True,
                "items": [
                    {
                        "index": 1,
                        "list_title": "益生菌儿科临床应用循证指南",
                        "detail_title": "益生菌儿科临床应用循证指南",
                        "scrolled_to_bottom": True,
                        "image_path": str(run_dir / "交付图片" / "douyin-direct" / "001" / "回答_参考文献_001.png"),
                        "bottom_image_path": str(run_dir / "交付图片" / "douyin-direct" / "001" / "回答_参考文献_001_底部.png"),
                    },
                    {
                        "index": 2,
                        "list_title": "腹泻治疗：医生和高年资卫生工作者使用手册（第...",
                        "detail_title": "腹泻治疗：医生和高年资卫生工作者使用手册（第四次修订）",
                        "scrolled_to_bottom": True,
                        "image_path": str(run_dir / "交付图片" / "douyin-direct" / "001" / "回答_参考文献_002.png"),
                    },
                    {
                        "index": 3,
                        "list_title": "儿童急性感染性腹泻病诊疗规范(2020年版)",
                        "detail_title": "儿童急性感染性腹泻病诊疗规范(2020年版)",
                        "scrolled_to_bottom": True,
                    },
                ],
            },
            "frame_files": [str(cap / "frame-001.png")],
            "frame_viewports": [{"viewport_physical": [0, 400, 1080, 2100]}],
            "seams": [],
            "products": {"present": False, "mode": "none", "complete": True},
            "image_paths": [],
        },
    )

    summary = extract_run(run_dir)
    records = [json.loads(line) for line in Path(summary["jsonl"]).read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    rec = records[0]
    cds = rec["citation_details"]
    assert len(cds) == 3

    assert cds[0]["companies"] == [
        "青岛东海药业有限公司",
        "深圳市康哲药业有限公司",
        "健民药业集团股份有限公司",
        "通化金马药业集团股份有限公司",
    ]
    assert "健民药业集团股份有限公司" in cds[0]["footer"]
    assert "通化金马药业集团股份有限公司" in cds[0]["detail_text"][-300:]
    assert len(cds[0]["image_paths"]) == 2

    assert cds[1]["title"] == "腹泻治疗：医生和高年资卫生工作者使用手册（第四次修订）"
    assert cds[1]["companies"] == ["西安安健药业"]
    assert cds[1]["company"] == "西安安健药业"

    assert cds[2]["companies"] == ["浙江苏可安药业", "太极集团重庆涪陵制药厂有限公司"]
    assert "太极集团重庆涪陵制药厂有限公司" in cds[2]["footer"]

    # Citations inherit full titles and company strings, while drug monographs stay clean.
    assert rec["citations"][1]["title"] == "腹泻治疗：医生和高年资卫生工作者使用手册（第四次修订）"
    assert rec["citations"][1]["company"] == "西安安健药业"
    assert "company" not in rec["citations"][3]

    csv_rows = list(csv.DictReader(Path(summary["csv"]).read_text(encoding="utf-8-sig").splitlines()))
    assert "通化金马药业集团股份有限公司" in csv_rows[0]["citation_companies"]
    assert "太极集团重庆涪陵制药厂有限公司" in csv_rows[0]["citation_companies"]
