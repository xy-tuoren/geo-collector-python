from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from geo_collector import cli
from geo_collector.platforms import PLATFORMS
from geo_collector.feishu import (
    DEFAULT_ENTRY_TO_PLATFORM,
    _build_remark,
    _choose_auto_round,
    _encode_multipart,
    _parse_legacy_remark,
    _parse_round_stage,
    _resolve_entry_from_platform,
    _resolve_platform_label,
    _round_columns,
    canonicalize_question_type,
    evaluate_exposure,
    infer_brand_and_generic,
    load_feishu_config,
    make_log_unique_key,
    mask_token,
    migrate_legacy_to_dual_tables,
    parse_bitable_url,
    pull_questions,
    save_feishu_config,
    seed_question_bank,
    sync_run_to_feishu,
)


class FakeMultiTableClient:
    """In-memory multi-table Feishu Bitable mock supporting question bank + log + legacy tables."""

    def __init__(self, tables: dict[str, dict[str, Any]]) -> None:
        self.app_token = "AP2TestToken"
        self.tables = tables
        self.uploaded: list[tuple[str, str, str]] = []
        self.created: list[tuple[str, dict[str, Any]]] = []
        self.updated: list[tuple[str, str, dict[str, Any]]] = []

    def list_tables(self) -> list[dict[str, Any]]:
        return [{"table_id": tid, "name": meta.get("name", tid), "revision": 1} for tid, meta in self.tables.items()]

    def list_fields(self, table_id: str) -> list[dict[str, Any]]:
        return list(self.tables[table_id]["fields"])

    def list_records(self, table_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(r)) for r in self.tables[table_id].get("records", [])]

    def upload_media(self, file_path: Path, *, parent_type: str = "bitable_image", file_name: str | None = None) -> str:
        tok = f"ftok_{len(self.uploaded) + 1}"
        self.uploaded.append((str(file_path), parent_type, file_name or file_path.name))
        return tok

    def create_record(self, table_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        rec_id = f"rec_{table_id}_{len(self.created) + 1}"
        row = {"record_id": rec_id, "fields": dict(fields)}
        self.tables[table_id].setdefault("records", []).append(row)
        self.created.append((table_id, dict(fields)))
        return row

    def update_record(self, table_id: str, record_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        self.updated.append((table_id, record_id, dict(fields)))
        for row in self.tables[table_id].get("records", []):
            if row["record_id"] == record_id:
                row["fields"].update(fields)
                return row
        return {"record_id": record_id, "fields": dict(fields)}


def _qbank_fields() -> list[dict[str, Any]]:
    return [
        {"field_name": "提问", "type": 1, "ui_type": "Text"},
        {
            "field_name": "产品",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "博叶-口服补液盐散（Ⅲ）"}, {"name": "美宝-湿润烧伤膏"}]},
        },
        {"field_name": "品牌词", "type": 1, "ui_type": "Text"},
        {"field_name": "通用名", "type": 1, "ui_type": "Text"},
        {
            "field_name": "问题类型",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "治疗/缓解方案"}, {"name": "吃什么药/用药推荐"}, {"name": "疾病亚型/细分场景"}]},
        },
        {
            "field_name": "监测状态",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "在测"}, {"name": "暂停"}, {"name": "已完成"}]},
        },
        {"field_name": "运营备注", "type": 1, "ui_type": "Text"},
    ]


def _log_fields(qbank_tid: str = "tblQBank") -> list[dict[str, Any]]:
    return [
        {"field_name": "测试问题", "type": 1, "ui_type": "Text", "is_primary": True},
        {"field_name": "唯一键", "type": 1, "ui_type": "Text"},
        {"field_name": "关联问题", "type": 18, "ui_type": "SingleLink", "property": {"table_id": qbank_tid, "multiple": False}},
        {"field_name": "对比基线行", "type": 18, "ui_type": "SingleLink", "property": {"table_id": "tblLog", "multiple": False}},
        {
            "field_name": "产品",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "博叶-口服补液盐散（Ⅲ）"}, {"name": "美宝-湿润烧伤膏"}]},
        },
        {
            "field_name": "问题类型",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "治疗/缓解方案"}, {"name": "吃什么药/用药推荐"}, {"name": "疾病亚型/细分场景"}]},
        },
        {"field_name": "提问", "type": 1, "ui_type": "Text"},
        {
            "field_name": "平台",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": {"options": [{"name": "小荷AI医生APP"}, {"name": "豆包"}, {"name": "Kimi"}]},
        },
        {"field_name": "测试阶段", "type": 3, "ui_type": "SingleSelect", "property": {"options": [{"name": "上线前"}, {"name": "上线后"}]}},
        {"field_name": "轮次", "type": 2, "ui_type": "Number"},
        {"field_name": "测试日期", "type": 5, "ui_type": "DateTime"},
        {"field_name": "采集状态", "type": 3, "ui_type": "SingleSelect"},
        {"field_name": "评测状态", "type": 3, "ui_type": "SingleSelect"},
        {"field_name": "本品露出结果", "type": 3, "ui_type": "SingleSelect"},
        {"field_name": "变化结论", "type": 3, "ui_type": "SingleSelect"},
        {
            "field_name": "变化标签",
            "type": 4,
            "ui_type": "MultiSelect",
            "property": {
                "options": [
                    {"name": "药品曝光从无到有"},
                    {"name": "药品信息纠错"},
                    {"name": "药品卡新增"},
                    {"name": "⚠药品信息劣化"},
                ]
            },
        },
        {"field_name": "评测备注", "type": 1, "ui_type": "Text"},
        {"field_name": "药品卡命中", "type": 7, "ui_type": "Checkbox"},
        {"field_name": "测试截图", "type": 17, "ui_type": "Attachment"},
        {"field_name": "人工备注", "type": 1, "ui_type": "Text"},
        {"field_name": "回答正文", "type": 1, "ui_type": "Text"},
        {"field_name": "引用来源", "type": 1, "ui_type": "Text"},
        {"field_name": "推荐药品", "type": 1, "ui_type": "Text"},
        {"field_name": "竞品/其他药名", "type": 1, "ui_type": "Text"},
        {"field_name": "是否上传至品牌中心", "type": 7, "ui_type": "Checkbox"},
        {"field_name": "是否已上月报", "type": 7, "ui_type": "Checkbox"},
        {"field_name": "批次ID", "type": 1, "ui_type": "Text"},
    ]


def _wide_fields() -> list[dict[str, Any]]:
    return [
        {"field_name": "提问", "type": 1, "ui_type": "Text"},
        {"field_name": "产品", "type": 3, "ui_type": "SingleSelect", "property": {"options": [{"name": "博叶-口服补液盐散（Ⅲ）"}]}},
        {"field_name": "问题类型", "type": 3, "ui_type": "SingleSelect", "property": {"options": [{"name": "治疗/缓解方案"}]}},
        {"field_name": "平台", "type": 3, "ui_type": "SingleSelect", "property": {"options": [{"name": "Kimi"}, {"name": "豆包"}]}},
        {"field_name": "上线前测试日期", "type": 5, "ui_type": "DateTime"},
        {"field_name": "上线前测试图图片", "type": 17, "ui_type": "Attachment"},
        {"field_name": "上线前备注", "type": 1, "ui_type": "Text"},
        {"field_name": "上线后测试日期1", "type": 5, "ui_type": "DateTime"},
        {"field_name": "上线后测试图1图片", "type": 17, "ui_type": "Attachment"},
        {"field_name": "上线后备注1", "type": 1, "ui_type": "Text"},
        {"field_name": "是否上传至品牌中心", "type": 3, "ui_type": "SingleSelect"},
        {"field_name": "此问题是否已经上传月报", "type": 7, "ui_type": "Checkbox"},
    ]


def _make_batch(tmp_path: Path, records: list[dict[str, Any]]) -> Path:
    batch = tmp_path / "batch_20261224-100311"
    struct = batch / "结构化数据"
    struct.mkdir(parents=True)
    for rec in records:
        imgs = []
        for idx, name in enumerate(rec.get("_files") or ["回答_001.png"], 1):
            p = batch / "交付图片" / rec["entry"] / f"{rec['index']:03d}" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\x89PNG\r\n\x1a\nfake" + str(idx).encode())
            imgs.append(str(p))
        rec.pop("_files", None)
        rec["image_paths"] = imgs
    with (struct / "extracted.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return batch


def test_parse_url_and_config_clears_stale_view_on_table_switch(tmp_path: Path) -> None:
    parsed = parse_bitable_url("https://my.feishu.cn/base/AP2Sb6jofaH09GsGWYnctH6g6id?table=tblAAA&view=vewBBB")
    assert parsed == {"app_token": "AP2Sb6jofaH09GsGWYnctH6g6id", "table_id": "tblAAA", "view_id": "vewBBB"}

    cfg_file = tmp_path / "feishu.json"
    saved = save_feishu_config(
        cfg_file,
        url="https://my.feishu.cn/base/AP2Sb6jofaH09GsGWYnctH6g6id?table=tblAAA&view=vewBBB",
        question_table_id="tblQ",
        log_table_id="tblLog",
        token="pt-1234567890abcdef",
    )
    assert saved["token_configured"] is True
    assert saved["question_table_id"] == "tblQ"
    assert saved["log_table_id"] == "tblLog"
    assert "1234567890abcdef" not in json.dumps(saved)
    assert mask_token("pt-1234567890abcdef") == "pt-123...ef"

    switched = load_feishu_config(cfg_file, table_id="tblOTHER")
    assert switched["default_table_id"] == "tblOTHER"
    assert switched["default_view_id"] == ""


def test_brand_generic_inference_qtype_normalization_and_exposure() -> None:
    assert canonicalize_question_type("吃什么药/用药推荐类") == "吃什么药/用药推荐"
    assert canonicalize_question_type("疾病亚类/细分场景") == "疾病亚型/细分场景"

    brands, generics = infer_brand_and_generic("博叶-口服补液盐散（Ⅲ）")
    assert brands == ["博叶"]
    assert "口服补液盐散（Ⅲ）" in generics
    assert "口服补液盐" in generics

    ev_both = evaluate_exposure(
        {
            "outcome": "captured",
            "answer_text": "腹泻补水首选博叶口服补液盐散（Ⅲ）按比例冲服。",
            "answer_char_count": 23,
            "citations": [{"index": 1, "title": "口服补液盐临床指南"}],
            "product_cards": [
                {"rank": 1, "raw_title": "博叶·口服补液盐散（Ⅲ）"},
                {"rank": 2, "raw_title": "思密达·蒙脱石散"},
            ],
        },
        brand_keywords=brands,
        generic_keywords=generics,
    )
    assert ev_both["verdict"] == "品牌+通用名"
    assert ev_both["drug_card_hit"] is True
    assert ev_both["citation_hit"] is True
    assert "思密达·蒙脱石散" in ev_both["competitors"]
    assert "博叶" not in ev_both["competitors"]

    ev_generic_only = evaluate_exposure(
        {"outcome": "captured", "answer_text": "腹泻时建议喝口服补液盐（ORS）预防脱水。", "answer_char_count": 21},
        brand_keywords=brands,
        generic_keywords=generics,
    )
    assert ev_generic_only["verdict"] == "仅通用名"
    assert "口服补液盐" in ev_generic_only["evidence"]

    ev_absent = evaluate_exposure({"outcome": "entry_not_found"}, brand_keywords=brands, generic_keywords=generics)
    assert ev_absent["verdict"] == "入口未出现"


def test_round_helpers_and_multipart() -> None:
    assert _parse_round_stage("pre") == ("上线前", 0)
    assert _parse_round_stage("post45") == ("上线后", 45)  # longitudinal supports >30 rounds
    assert _round_columns("post3") == ("上线后测试日期3", "上线后测试图3图片", "上线后备注3")
    with pytest.raises(ValueError):
        _round_columns("post99")

    names = {"上线前测试日期", "上线前测试图图片", "上线后测试日期1", "上线后测试图1图片"}
    assert _choose_auto_round({}, names)[0] == "pre"
    assert _choose_auto_round({"上线前测试日期": 1700000000000}, names)[0] == "post1"

    body, ctype = _encode_multipart({"parent_type": "bitable_image"}, "file", "a.png", b"PNGDATA", "image/png")
    assert "multipart/form-data; boundary=" in ctype
    assert b"PNGDATA" in body
    assert "未出现" in _build_remark({"outcome": "entry_not_found"}, brand_keywords=["博叶"])


def test_seed_pull_and_dual_table_longitudinal_sync(tmp_path: Path) -> None:
    client = FakeMultiTableClient({
        "tblLegacy": {
            "name": "小荷AI效果测试",
            "fields": _wide_fields(),
            "records": [
                {
                    "record_id": "leg1",
                    "fields": {
                        "产品": "博叶-口服补液盐散（Ⅲ）",
                        "问题类型": "吃什么药/用药推荐类",
                        "提问": "腹泻喝水有用吗？",
                        "平台": "豆包",
                        "是否上传至品牌中心": "是",
                        "此问题是否已经上传月报": True,
                    },
                },
                {
                    "record_id": "leg2",
                    "fields": {
                        "产品": "博叶-口服补液盐散（Ⅲ）",
                        "问题类型": "吃什么药/用药推荐类",
                        "提问": "腹泻喝水有用吗？",
                        "平台": "Kimi",
                        "是否上传至品牌中心": "是",
                    },
                },
            ],
        },
        "tblQBank": {"name": "GEO问题库", "fields": _qbank_fields(), "records": []},
        "tblLog": {"name": "GEO采集监测流水", "fields": _log_fields("tblQBank"), "records": []},
    })

    # 1) Seed deduplicated questions from legacy table into GEO问题库
    seeded = seed_question_bank(
        client,
        question_table_id="tblQBank",
        from_table_id="tblLegacy",
        product="博叶-口服补液盐散（Ⅲ）",
    )
    assert seeded["candidates"] == 1
    assert seeded["created"] == 1
    q_row = client.tables["tblQBank"]["records"][0]
    assert q_row["fields"]["问题类型"] == "吃什么药/用药推荐"  # canonicalized!
    assert q_row["fields"]["品牌词"] == "博叶"
    assert q_row["fields"]["通用名"] == "口服补液盐散（Ⅲ）"
    assert "是否上传至品牌中心" not in q_row["fields"]
    assert "是否已上月报" not in q_row["fields"]

    # Re-seeding must skip idempotently
    seeded2 = seed_question_bank(
        client,
        question_table_id="tblQBank",
        from_table_id="tblLegacy",
        product="博叶-口服补液盐散（Ⅲ）",
    )
    assert seeded2["skipped_existing"] == 1 and seeded2["created"] == 0

    # 2) Pull active questions from GEO问题库
    pulled_csv = tmp_path / "qbank.csv"
    pulled = pull_questions(client, table_id="tblQBank", product="博叶-口服补液盐散（Ⅲ）", output_csv=pulled_csv)
    assert pulled["schema_mode"] == "question_bank"
    assert pulled["unique_questions"] == 1
    assert pulled_csv.read_text(encoding="utf-8-sig").splitlines() == ["类别,问题", "吃什么药/用药推荐,腹泻喝水有用吗？"]

    # 3) Sync a real batch into GEO采集监测流水 (round=auto -> 上线前 / 0)
    batch = _make_batch(
        tmp_path,
        [
            {
                "entry": "kimi",
                "index": 1,
                "category": "博叶-口服补液盐散（Ⅲ）",
                "question": "腹泻喝水有用吗？",
                "status": "captured",
                "outcome": "captured",
                "answer_text": "腹泻单纯喝白开水不够，建议及时补充口服补液盐（ORS）。",
                "answer_char_count": 28,
                "citations_count": 1,
                "citations": [
                    {
                        "index": 1,
                        "title": "儿童急性感染性腹泻病诊疗规范(2020年版)",
                        "tag": "指南共识",
                        "company": "西安安健药业 | 太极集团重庆涪陵制药厂有限公司",
                    }
                ],
                "citation_details": [
                    {
                        "index": 1,
                        "title": "儿童急性感染性腹泻病诊疗规范(2020年版)",
                        "company": "西安安健药业 | 太极集团重庆涪陵制药厂有限公司",
                        "companies": ["西安安健药业", "太极集团重庆涪陵制药厂有限公司"],
                    }
                ],
                "product_card_count": 0,
                "product_cards": [],
                "_files": ["回答_001.png"],
            }
        ],
    )
    res1 = sync_run_to_feishu(client, batch, table_id="tblLog", round_spec="auto")
    assert res1["schema_mode"] == "longitudinal"
    assert res1["created"] == 1
    assert res1["questions_linked"] == 1
    assert res1["images_uploaded"] == 1
    log_row = client.tables["tblLog"]["records"][0]
    assert log_row["fields"]["关联问题"] == [q_row["record_id"]]
    assert log_row["fields"]["问题类型"] == "吃什么药/用药推荐"  # inherited from GEO问题库!
    assert log_row["fields"]["测试阶段"] == "上线前"
    assert log_row["fields"]["轮次"] == 0
    assert log_row["fields"]["评测状态"] == "待评测"
    assert "太极集团重庆涪陵制药厂有限公司" in log_row["fields"]["引用来源"]
    # Pure factual collection: NEVER write business/exposure verdicts or overwrite 人工备注!
    for forbidden in (
        "本品露出结果",
        "药品卡命中",
        "引用命中",
        "露出证据",
        "竞品/其他药名",
        "变化结论",
        "变化标签",
        "评测备注",
        "v2.6标准落表备注",
        "人工备注",
        "是否上传至品牌中心",
        "是否已上月报",
    ):
        assert forbidden not in log_row["fields"], f"collector should not write {forbidden}"

    # Simulate operator manual note/upload flags + downstream geo-eval verdicts, then overwrite: ALL MUST survive!
    log_row["fields"]["人工备注"] = "客户确认保留"
    log_row["fields"]["是否上传至品牌中心"] = True
    log_row["fields"]["是否已上月报"] = True
    log_row["fields"]["本品露出结果"] = "仅通用名"
    log_row["fields"]["药品卡命中"] = True
    log_row["fields"]["变化结论"] = "基线"
    skip_same = sync_run_to_feishu(client, batch, table_id="tblLog", round_spec="pre")
    assert skip_same["skipped_existing"] == 1
    over = sync_run_to_feishu(client, batch, table_id="tblLog", round_spec="pre", overwrite=True)
    assert over["updated"] == 1
    assert log_row["fields"]["人工备注"] == "客户确认保留"
    assert log_row["fields"]["是否上传至品牌中心"] is True
    assert log_row["fields"]["是否已上月报"] is True
    assert log_row["fields"]["本品露出结果"] == "仅通用名"
    assert log_row["fields"]["药品卡命中"] is True
    assert log_row["fields"]["变化结论"] == "基线"

    # 4) Next --round auto creates 上线后 / 1 cleanly (infinite rounds!) and links 对比基线行!
    res2 = sync_run_to_feishu(client, batch, table_id="tblLog", round_spec="auto")
    assert res2["created"] == 1
    assert res2["baselines_linked"] == 1
    assert len(client.tables["tblLog"]["records"]) == 2
    row0 = client.tables["tblLog"]["records"][0]
    row1 = client.tables["tblLog"]["records"][1]
    assert row0["fields"]["唯一键"].startswith("R0-") and len(row0["fields"]["唯一键"]) == 15
    assert row0["fields"]["测试问题"].startswith("腹泻喝水有用吗？ · Kimi · R0")
    assert row0["fields"]["评测状态"] == "待评测"
    assert row1["fields"]["测试阶段"] == "上线后"
    assert row1["fields"]["轮次"] == 1
    assert row1["fields"]["唯一键"].startswith("R1-")
    assert row1["fields"]["测试问题"].startswith("腹泻喝水有用吗？ · Kimi · R1")
    assert row1["fields"]["对比基线行"] == [row0["record_id"]]

    # 5) Legacy wide table compatibility still works automatically!
    wide_res = sync_run_to_feishu(client, batch, table_id="tblLegacy", round_spec="pre", match_only=True)
    assert wide_res["schema_mode"] == "wide"
    assert wide_res["updated"] == 1


def test_short_hash_and_legacy_migration() -> None:
    k1 = make_log_unique_key("博叶-口服补液盐散（Ⅲ）", "腹泻喝水有用吗？", "Kimi", "上线前", 0)
    k2 = make_log_unique_key("博叶-口服补液盐散(Ⅲ)", "腹泻喝水有用吗？ ", "kimi", "上线前", 0)
    assert k1 == k2 and k1.startswith("R0-") and len(k1) == 15

    parsed_opt = _parse_legacy_remark(
        "标签：药品曝光从无到有、药品卡新增｜优化维度：本品从无到有",
        is_baseline=False,
        allowed_tags={"药品曝光从无到有", "药品卡新增", "⚠药品信息劣化"},
    )
    assert parsed_opt["verdict"] == "优化-一档"
    assert set(parsed_opt["tags"]) == {"药品曝光从无到有", "药品卡新增"}

    parsed_deg = _parse_legacy_remark(
        "⚠药品信息劣化：用法错误",
        is_baseline=False,
        allowed_tags={"⚠药品信息劣化"},
    )
    assert parsed_deg["verdict"] == "劣化"

    client = FakeMultiTableClient({
        "tblLegacy": {
            "name": "小荷AI效果测试",
            "fields": _wide_fields() + [
                {"field_name": "上线后测试日期5", "type": 5, "ui_type": "DateTime"},
                {"field_name": "上线后测试图5图片", "type": 17, "ui_type": "Attachment"},
                {"field_name": "上线后备注5", "type": 1, "ui_type": "Text"},
                {"field_name": "上线后测试日期6", "type": 5, "ui_type": "DateTime"},
                {"field_name": "上线后测试图6图片", "type": 17, "ui_type": "Attachment"},
                {"field_name": "上线后备注6", "type": 1, "ui_type": "Text"},
            ],
            "records": [
                {
                    "record_id": "leg_r1",
                    "fields": {
                        "产品": "博叶-口服补液盐散（Ⅲ）",
                        "问题类型": "吃什么药/用药推荐类",
                        "提问": "拉肚子吃什么药？",
                        "平台": "豆包",
                        "上线前测试日期": 1787587200000,
                        "上线前测试图图片": [{"file_token": "tok_pre_1"}],
                        "上线前备注": "未出现（无提及）",
                        "上线后测试日期1": 1788000000000,
                        "上线后备注1": "",
                        "上线后测试日期5": 1790000000000,
                        "上线后测试图5图片": [{"file_token": "tok_p5_1"}],
                        "上线后备注5": "标签：药品曝光从无到有、药品卡新增｜优化维度：首次露出",
                        "上线后测试日期6": 1790500000000,
                        "上线后测试图6图片": [{"file_token": "tok_p6_1"}],
                        "上线后备注6": "",
                        "是否上传至品牌中心": "是",
                        "此问题是否已经上传月报": True,
                    },
                }
            ],
        },
        "tblQBank": {"name": "GEO问题库", "fields": _qbank_fields(), "records": []},
        "tblLog": {"name": "GEO采集监测流水", "fields": _log_fields("tblQBank"), "records": []},
    })

    mig = migrate_legacy_to_dual_tables(
        client,
        from_table_id="tblLegacy",
        question_table_id="tblQBank",
        log_table_id="tblLog",
    )
    assert mig["questions"]["created"] == 1
    assert mig["logs"]["created_baselines"] == 1
    assert mig["logs"]["created_latest_posts"] == 2  # both R5 (latest remarked) and R6 (latest tested)!
    assert mig["logs"]["linked_baselines"] == 2

    logs = client.tables["tblLog"]["records"]
    assert len(logs) == 3
    b_row, p5_row, p6_row = logs[0], logs[1], logs[2]
    assert b_row["fields"]["轮次"] == 0 and b_row["fields"]["变化结论"] == "基线"
    assert b_row["fields"]["评测备注"] == "未出现（无提及）"
    assert b_row["fields"]["测试截图"] == [{"file_token": "tok_pre_1"}]
    assert p5_row["fields"]["轮次"] == 5 and p5_row["fields"]["变化结论"] == "优化-一档"
    assert "药品曝光从无到有" in p5_row["fields"]["评测备注"]
    assert p5_row["fields"]["测试截图"] == [{"file_token": "tok_p5_1"}]
    assert p5_row["fields"]["对比基线行"] == [b_row["record_id"]]
    assert "是否上传至品牌中心" not in p5_row["fields"]
    assert p6_row["fields"]["轮次"] == 6
    assert p6_row["fields"]["测试截图"] == [{"file_token": "tok_p6_1"}]
    assert p6_row["fields"]["对比基线行"] == [b_row["record_id"]]
    assert p6_row["fields"]["评测状态"] == "历史迁移"
    assert p6_row["fields"]["是否上传至品牌中心"] is True
    assert p6_row["fields"]["是否已上月报"] is True
    assert "是否上传至品牌中心" not in b_row["fields"]

    # Second run is 100% idempotent
    mig2 = migrate_legacy_to_dual_tables(
        client,
        from_table_id="tblLegacy",
        question_table_id="tblQBank",
        log_table_id="tblLog",
    )
    assert mig2["questions"]["created"] == 0
    assert mig2["logs"]["created_baselines"] == 0
    assert mig2["logs"]["created_latest_posts"] == 0
    assert mig2["logs"]["backfilled_images"] == 0
    assert mig2["logs"]["skipped_existing"] == 3


def test_cli_feishu_config_redacts_token(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "feishu.json"
    code = cli.main([
        "feishu",
        "config",
        "--config",
        str(cfg),
        "--url",
        "https://my.feishu.cn/base/AP2Test?table=tbl1&view=vew1",
        "--question-table-id",
        "tblQ",
        "--log-table-id",
        "tblLog",
        "--token",
        "pt-supersecretvalue999",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "supersecretvalue999" not in out
    parsed = json.loads(out)
    assert parsed["app_token"] == "AP2Test"
    assert parsed["question_table_id"] == "tblQ"
    assert parsed["log_table_id"] == "tblLog"
    assert parsed["token_configured"] is True


def test_all_registered_entries_map_cleanly_to_feishu_platforms() -> None:
    assert set(PLATFORMS).issubset(set(DEFAULT_ENTRY_TO_PLATFORM))
    live_options = list(DEFAULT_ENTRY_TO_PLATFORM.values())
    for entry in PLATFORMS:
        label = _resolve_platform_label(entry, live_options)
        assert label == DEFAULT_ENTRY_TO_PLATFORM[entry]
        assert _resolve_entry_from_platform(label) == entry
    assert _resolve_entry_from_platform("腾讯元宝APP") == "yuanbao"
    assert _resolve_entry_from_platform("文心APP") == "wenxin"
