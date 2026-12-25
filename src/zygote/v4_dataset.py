"""Dynamic Bilingual (EN+ZH) Contradiction + Paraphrase Benchmark & Local LongMemEval Loader.

Provides deterministic benchmark data structures and offline dataset loaders for Zygote v0.4:
1. `FactEvent`, `QAQuery`, `DynamicQASuite` dataclasses.
2. `build_dynamic_bilingual_suite(...)`: realistic multi-session English + Chinese personal,
   engineering, and daily-life facts with 1-2 sequential contradiction overwrites, strict
   superseded `stale_answers` tracking, zero/minimal-overlap paraphrase queries, and
   long-term anti-forgetting checks.
3. `load_longmemeval_knowledge_updates(...)`: offline parser for `longmemeval_oracle.json`
   filtering `question_type == "knowledge-update"`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

VALID_QUERY_TYPES = ("exact", "paraphrase", "updated_overwrite", "long_term_retained")


@dataclass
class FactEvent:
    session_id: int
    step: int
    entity: str
    text: str
    value: str
    superseded_value: str | None = None
    is_update: bool = False


@dataclass
class QAQuery:
    query_id: str
    entity: str
    question: str
    expected_answer: str
    stale_answers: list[str]
    query_type: str
    lang: str


@dataclass
class DynamicQASuite:
    name: str
    events: list[FactEvent]
    queries: list[QAQuery]
    unique_entities: int
    n_updates: int


_EN_SUBJECTS = [
    ("Alex Rivera", "alex_rivera"),
    ("Maya Lin", "maya_lin"),
    ("Liam O'Connor", "liam_oconnor"),
    ("Sophia Patel", "sophia_patel"),
    ("Noah Takahashi", "noah_takahashi"),
    ("Elena Rostova", "elena_rostova"),
    ("Marcus Vance", "marcus_vance"),
    ("Chloe Sterling", "chloe_sterling"),
    ("Project Aurora", "proj_aurora"),
    ("Project Helios", "proj_helios"),
    ("Project Kestrel", "proj_kestrel"),
    ("Project Zephyr", "proj_zephyr"),
    ("Service Atlas", "svc_atlas"),
    ("Service Chronos", "svc_chronos"),
    ("Service Meridian", "svc_meridian"),
    ("Team Cobalt", "team_cobalt"),
    ("Team Obsidian", "team_obsidian"),
    ("Studio Vega", "studio_vega"),
]

_ZH_SUBJECTS = [
    ("林知夏", "lin_zhixia"),
    ("周牧野", "zhou_muye"),
    ("陈星河", "chen_xinghe"),
    ("苏晚晴", "su_wanqing"),
    ("顾言深", "gu_yanshen"),
    ("许清欢", "xu_qinghuan"),
    ("沈砚舟", "shen_yanzhou"),
    ("唐嘉树", "tang_jiashu"),
    ("青鸾项目", "proj_qingluan"),
    ("昆仑引擎", "proj_kunlun"),
    ("星燧网关", "svc_xingsui"),
    ("沧澜服务", "svc_canglan"),
    ("天枢集群", "cluster_tianshu"),
    ("玄武流水线", "pipe_xuanwu"),
    ("白泽工作台", "studio_baize"),
    ("朱雀小队", "team_zhuque"),
    ("银杏实验室", "lab_yinxing"),
    ("云栖后台", "svc_yunqi"),
]


_EN_FACT_TEMPLATES: list[dict[str, Any]] = [
    {
        "attr": "city",
        "values": ["Tokyo", "Berlin", "Zurich", "Vancouver", " Lisbon", "Edinburgh", "Kyoto", "Stockholm", "Melbourne", "Reykjavik"],
        "init_fmt": "{subj} currently lives and works out of {val}.",
        "upd1_fmt": "Update on {subj}: relocated last week and now lives in {val}.",
        "upd2_fmt": "Correction for {subj}: that move fell through; {subj} is permanently based in {val} now.",
        "q_exact": "Which city does {subj} currently live in?",
        "q_para": "Where is {subj}'s present home base located?",
    },
    {
        "attr": "rdbms",
        "values": ["PostgreSQL 17", "DuckDB", "CockroachDB", "SQLite WAL", "ClickHouse", "TiDB", "FoundationDB", "TimescaleDB"],
        "init_fmt": "{subj} stores all primary records inside {val}.",
        "upd1_fmt": "Migration complete: {subj} switched its storage backend over to {val}.",
        "upd2_fmt": "Final architecture note for {subj}: rolled off the previous store and standardized on {val}.",
        "q_exact": "What storage backend does {subj} use for primary records?",
        "q_para": "Which database engine powers persistence for {subj}?",
    },
    {
        "attr": "port",
        "values": ["8443", "9092", "7410", "6389", "5178", "4820", "9315", "7788", "8195", "6640"],
        "init_fmt": "{subj} listens for incoming staging traffic on TCP port {val}.",
        "upd1_fmt": "Port reassignment: {subj} now binds its staging listener to TCP port {val}.",
        "upd2_fmt": "Urgent networking update: {subj} moved off the old socket and listens on port {val} instead.",
        "q_exact": "Which TCP port does {subj} listen on for staging traffic?",
        "q_para": "What network socket number is assigned to {subj}'s pre-production endpoint?",
    },
    {
        "attr": "lang",
        "values": ["Rust", "Swift 6", "Zig", "Go", "OCaml", "Elixir", "Kotlin", "TypeScript", "Mojo"],
        "init_fmt": "{subj} writes core runtime modules primarily in {val}.",
        "upd1_fmt": "Toolchain shift: {subj} rewrote its core modules and adopted {val} as the main language.",
        "upd2_fmt": "Latest engineering update: {subj} standardized its entire implementation on {val}.",
        "q_exact": "What primary programming language does {subj} use for core modules?",
        "q_para": "In which coding ecosystem is {subj}'s main codebase authored?",
    },
    {
        "attr": "cafe",
        "values": ["Blue Bottle", "Sightglass", "Verve Roasters", "Onyx Coffee", "Stumptown", "Intelligentsia", "Fuglen", "Monmouth"],
        "init_fmt": "{subj} grabs morning espresso every weekday at {val}.",
        "upd1_fmt": "Routine change for {subj}: stopped going to the old coffee shop and switched to {val}.",
        "upd2_fmt": "Newest habit note: {subj} now gets daily caffeine exclusively from {val}.",
        "q_exact": "Where does {subj} get morning espresso?",
        "q_para": "Which roastery or coffeehouse is {subj}'s current go-to spot for a daily brew?",
    },
    {
        "attr": "branch",
        "values": ["release/v4.2", "canary-metal", "mainline-lts", "prod-arm64", "hotfix/delta-9", "stable-2026", "edge- nightly", "rc-omega"],
        "init_fmt": "{subj} deploys automated production builds from git branch {val}.",
        "upd1_fmt": "Release pipeline change: {subj} switched its production deployment source to branch {val}.",
        "upd2_fmt": "CI/CD override for {subj}: live shipments now cut strictly from {val}.",
        "q_exact": "From which git branch does {subj} deploy production builds?",
        "q_para": "Which version-control ref feeds live releases for {subj}?",
    },
    {
        "attr": "allergy",
        "values": ["peanuts", "shellfish", "sesame", "penicillin", "kiwi", "hazelnuts", "buckwheat", "soy"],
        "init_fmt": "Medical & catering profile: {subj} has a documented allergy to {val}.",
        "upd1_fmt": "Chart correction for {subj}: lab re-test cleared the old item; the confirmed allergen is {val}.",
        "upd2_fmt": "Updated allergy record for {subj}: strictly avoid {val} (earlier chart entry was superseded).",
        "q_exact": "What documented allergy does {subj} have?",
        "q_para": "Which ingredient or substance triggers an adverse reaction for {subj}?",
    },
    {
        "attr": "wakeup",
        "values": ["05:45", "06:15", "06:50", "07:20", "05:30", "07:45", "06:05", "08:10"],
        "init_fmt": "{subj} sets the daily morning alarm for {val}.",
        "upd1_fmt": "Schedule adjustment: {subj} shifted the morning alarm time to {val}.",
        "upd2_fmt": "Latest sleep-schedule note: {subj} now wakes up every day at {val}.",
        "q_exact": "What time does {subj} set the daily morning alarm for?",
        "q_para": "At what hour on the clock does {subj} start the day?",
    },
    {
        "attr": "budget",
        "values": ["$14,500", "$22,000", "$9,800", "$31,200", "$18,400", "$45,000", "$12,600", "$27,500"],
        "init_fmt": "{subj} operates under a monthly cloud infrastructure cap of {val}.",
        "upd1_fmt": "Finance revision: {subj}'s monthly cloud infrastructure cap was adjusted to {val}.",
        "upd2_fmt": "Final Q4 approval: {subj}'s authorized monthly compute ceiling is now {val}.",
        "q_exact": "What is {subj}'s monthly cloud infrastructure cap?",
        "q_para": "How much maximum monthly spending is authorized for {subj}'s hosting bill?",
    },
    {
        "attr": "flight",
        "values": ["NH107", "LH455", "LX039", "SQ031", "JL005", "CX879", "BA286", "AF083"],
        "init_fmt": "{subj} is booked to travel on flight number {val}.",
        "upd1_fmt": "Itinerary rebooking: {subj} cancelled the original ticket and switched to flight {val}.",
        "upd2_fmt": "Gate desk update for {subj}: re-accommodated onto flight {val} as the final itinerary.",
        "q_exact": "Which flight number is {subj} booked on?",
        "q_para": "What carrier flight designator appears on {subj}'s active boarding pass?",
    },
]

_ZH_FACT_TEMPLATES: list[dict[str, Any]] = [
    {
        "attr": "city",
        "values": ["苏黎世", "杭州", "成都", "新加坡", "京都", "慕尼黑", "深圳", "温哥华", "赫尔辛基", "苏州"],
        "init_fmt": "{subj}目前常驻在{val}工作和生活。",
        "upd1_fmt": "近况变更：{subj}上个月已经搬离原城市，正式迁往{val}。",
        "upd2_fmt": "最新确认：{subj}结束了上一站的过渡期，现在长期定居在{val}。",
        "q_exact": "{subj}目前常驻在哪个城市工作和生活？",
        "q_para": "{subj}现在的落脚定居地是哪里？",
    },
    {
        "attr": "rdbms",
        "values": ["PostgreSQL 17", "TiDB", "OceanBase", "ClickHouse", "DuckDB", "CockroachDB", "SQLite WAL", "Milvus"],
        "init_fmt": "{subj}的核心生产数据全部存储在{val}中。",
        "upd1_fmt": "架构割接完成：{subj}已将底层核心库从旧方案整体迁移至{val}。",
        "upd2_fmt": "最终存储定型：{subj}下线了过渡引擎，线上持久化唯一采用{val}。",
        "q_exact": "{subj}的核心生产数据存储在什么系统中？",
        "q_para": "支撑{subj}线上业务底座的数据库引擎是哪一款？",
    },
    {
        "attr": "port",
        "values": ["18080", "9443", "7654", "6510", "8821", "5490", "9120", "7331", "8560", "6905"],
        "init_fmt": "{subj}的预发环境RPC监听端口配置为{val}。",
        "upd1_fmt": "网络策略调整：{subj}的预发RPC端口已停用旧号，改为监听{val}。",
        "upd2_fmt": "运维紧急变更：{subj}最终将预发接入套接字固定在端口{val}。",
        "q_exact": "{subj}的预发环境RPC监听端口是多少？",
        "q_para": "外部流量连接{subj}准生产节点时需要访问哪个端口号？",
    },
    {
        "attr": "lang",
        "values": ["Rust", "Swift 6", "Go", "Zig", "Kotlin", "C++23", "TypeScript", "Python 3.12", "Elixir"],
        "init_fmt": "{subj}的主力内核代码采用{val}编写。",
        "upd1_fmt": "技术栈升级：{subj}已完成核心模块重构，主力开发语言切换为{val}。",
        "upd2_fmt": "研发规范最终版：{subj}全面统一采用{val}构建底层运行时。",
        "q_exact": "{subj}的主力内核代码采用哪种语言编写？",
        "q_para": "{subj}底层研发目前使用的是哪门编程语言？",
    },
    {
        "attr": "cafe",
        "values": ["Manner咖啡", "Seesaw", "M Stand", "皮爷咖啡", "蓝瓶咖啡", "Grid Coffee", "Arabica", "代数学家"],
        "init_fmt": "{subj}每天早晨都会点一杯{val}的冰美式。",
        "upd1_fmt": "口味换了：{subj}最近不再买原来那家，改喝{val}了。",
        "upd2_fmt": "最新日常习惯：{subj}现在工作日的早间咖啡固定只选{val}。",
        "q_exact": "{subj}每天早晨会买哪家品牌的咖啡？",
        "q_para": "{subj}现在日常提神最青睐哪个连锁咖啡馆？",
    },
    {
        "attr": "branch",
        "values": ["release/v4.0", "prod-cn-arm64", "master-stable", "canary-mlx", "hotfix/mem-8", "lts-2026", "rc-kunlun", "deploy-main"],
        "init_fmt": "{subj}的线上自动发版流水线绑定在代码分支{val}。",
        "upd1_fmt": "发布基线切换：{subj}已停止从旧分支构建，生产投产源改为{val}。",
        "upd2_fmt": "发版锁定通知：{subj}当前唯一生效的生产交付分支是{val}。",
        "q_exact": "{subj}的线上发版流水线绑定在哪个代码分支？",
        "q_para": "{subj}正式环境部署所拉取的Git分支名称是什么？",
    },
    {
        "attr": "gym",
        "values": ["乐刻天目里店", "Pure世纪汇馆", "超级猩猩太古里舱", "威尔仕国金店", "一兆韦德西溪馆", "Keep华贸优选馆", "奥美氧舱中心", "洛奇静安运动馆"],
        "init_fmt": "{subj}下班后常去锻炼的健身房是{val}。",
        "upd1_fmt": "运动地点变更：{subj}退掉了原来的健身卡，改去{val}训练。",
        "upd2_fmt": "最新健身动态：{subj}现在每周力量训练都固定在{val}进行。",
        "q_exact": "{subj}常去锻炼的健身房是哪一家？",
        "q_para": "{subj}目前日常撸铁与体能训练选在哪个场馆？",
    },
    {
        "attr": "wakeup",
        "values": ["06:10", "06:40", "07:15", "05:50", "07:30", "06:25", "08:00", "05:35"],
        "init_fmt": "{subj}每天早上的固定起床闹钟设在{val}。",
        "upd1_fmt": "作息微调：{subj}把每天早上的起床时间改到了{val}。",
        "upd2_fmt": "最新作息记录：{subj}如今每日清晨准时在{val}醒来。",
        "q_exact": "{subj}每天早上的起床闹钟设在几点？",
        "q_para": "{subj}现在清晨通常在什么时刻开启一天？",
    },
    {
        "attr": "budget",
        "values": ["8.5万元", "12.0万元", "16.8万元", "6.4万元", "24.0万元", "19.5万元", "9.2万元", "30.0万元"],
        "init_fmt": "{subj}每月的算力与云资源预算上限为{val}。",
        "upd1_fmt": "财务额度审批更新：{subj}的月度云算力预算上限调整为{val}。",
        "upd2_fmt": "最新预算批复：{subj}当前获批的每月服务器开销封顶额度是{val}。",
        "q_exact": "{subj}每月的算力与云资源预算上限是多少？",
        "q_para": "财务给{subj}核定的月度基础设施最高花费额度为多少？",
    },
    {
        "attr": "lead",
        "values": ["赵清源", "叶知秋", "宋景行", "陆明川", "韩冬青", "白鹤年", "程万里", "温如玉"],
        "init_fmt": "{subj}的直接技术负责人是{val}。",
        "upd1_fmt": "组织架构调整：{subj}已完成交接，新的直接技术负责人变更为{val}。",
        "upd2_fmt": "最新人事任命：{subj}现由{val}全权担任主责Owner。",
        "q_exact": "{subj}的直接技术负责人是谁？",
        "q_para": "目前由哪位主管统筹掌管{subj}的研发工作？",
    },
]


def _clean_val(v: str) -> str:
    return " ".join(v.strip().split())


def build_dynamic_bilingual_suite(
    n_entities: int = 120,
    n_updated_entities: int = 50,
    n_sessions: int = 6,
    seed: int = 2026,
) -> DynamicQASuite:
    """Build deterministic EN+ZH multi-session memory benchmark with contradiction overwrites."""
    if n_entities < 4:
        raise ValueError("n_entities must be >= 4")
    if n_sessions < 3:
        raise ValueError("n_sessions must be >= 3 to separate early retained facts and later updates")
    n_updated = min(max(0, int(n_updated_entities)), n_entities)
    rng = np.random.default_rng(seed)

    # Guarantee balanced bilingual split (>= 40% EN, >= 40% ZH; exact 50/50 by default)
    n_en = n_entities // 2
    n_zh = n_entities - n_en

    # Build unique (subject, template) entity descriptors
    en_candidates: list[tuple[str, str, dict[str, Any], str]] = []
    for s_disp, s_slug in _EN_SUBJECTS:
        for tmpl in _EN_FACT_TEMPLATES:
            en_candidates.append((s_disp, f"{s_slug}.{tmpl['attr']}", tmpl, "en"))

    zh_candidates: list[tuple[str, str, dict[str, Any], str]] = []
    for s_disp, s_slug in _ZH_SUBJECTS:
        for tmpl in _ZH_FACT_TEMPLATES:
            zh_candidates.append((s_disp, f"{s_slug}.{tmpl['attr']}", tmpl, "zh"))

    # If caller requests huge n_entities > 180 per language, extend deterministically with numbered suffixes
    extra_round = 1
    while len(en_candidates) < n_en:
        extra_round += 1
        for s_disp, s_slug in _EN_SUBJECTS:
            for tmpl in _EN_FACT_TEMPLATES:
                en_candidates.append((f"{s_disp} #{extra_round}", f"{s_slug}_{extra_round}.{tmpl['attr']}", tmpl, "en"))
    extra_round = 1
    while len(zh_candidates) < n_zh:
        extra_round += 1
        for s_disp, s_slug in _ZH_SUBJECTS:
            for tmpl in _ZH_FACT_TEMPLATES:
                zh_candidates.append((f"{s_disp}{extra_round}组", f"{s_slug}_{extra_round}.{tmpl['attr']}", tmpl, "zh"))

    en_order = rng.permutation(len(en_candidates))[:n_en]
    zh_order = rng.permutation(len(zh_candidates))[:n_zh]

    picked_specs = [en_candidates[int(i)] for i in en_order] + [zh_candidates[int(i)] for i in zh_order]
    # Interleave EN and ZH deterministically so sessions and update buckets stay language-balanced
    interleaved: list[tuple[str, str, dict[str, Any], str]] = []
    for i in range(max(n_en, n_zh)):
        if i < n_en:
            interleaved.append(picked_specs[i])
        if i < n_zh:
            interleaved.append(picked_specs[n_en + i])

    # Choose which entities get updated (1 or 2 contradiction overwrites) vs untouched
    perm_idx = rng.permutation(n_entities)
    updated_set = set(int(i) for i in perm_idx[:n_updated])

    # Assign initial introduction sessions:
    # - Untouched entities biased heavily toward Sessions 0..1 so `long_term_retained` tests real anti-forgetting across all 6 sessions!
    # - Updated entities introduced in Sessions 0..(n_sessions - 3), then overwritten in strictly later sessions.
    session_buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_sessions)]
    entity_records: list[dict[str, Any]] = []

    max_intro_for_updated = max(1, n_sessions - 2)
    early_cap = min(2, n_sessions)

    for idx, (subj_disp, entity_key, tmpl, lang) in enumerate(interleaved):
        pool_vals = [_clean_val(v) for v in tmpl["values"]]
        is_upd_entity = idx in updated_set

        if is_upd_entity:
            # ~40% of updated entities undergo 2 sequential contradiction overwrites (3 values total), rest 1 overwrite (2 values)
            n_overwrites = 2 if (n_sessions >= 4 and float(rng.random()) < 0.42) else 1
            chosen_idx = rng.choice(len(pool_vals), size=1 + n_overwrites, replace=False)
            val_chain = [pool_vals[int(k)] for k in chosen_idx]

            latest_intro = n_sessions - 1 - n_overwrites
            intro_sess = int(rng.integers(0, max(1, min(max_intro_for_updated, latest_intro + 1))))
            later_candidates = list(range(intro_sess + 1, n_sessions))
            upd_sessions = sorted(int(s) for s in rng.choice(later_candidates, size=n_overwrites, replace=False))

            session_buckets[intro_sess].append(
                {
                    "entity": entity_key,
                    "text": tmpl["init_fmt"].format(subj=subj_disp, val=val_chain[0]),
                    "value": val_chain[0],
                    "superseded_value": None,
                    "is_update": False,
                }
            )
            for u_i, u_sess in enumerate(upd_sessions):
                fmt_key = "upd1_fmt" if u_i == 0 else "upd2_fmt"
                session_buckets[u_sess].append(
                    {
                        "entity": entity_key,
                        "text": tmpl[fmt_key].format(subj=subj_disp, val=val_chain[u_i + 1]),
                        "value": val_chain[u_i + 1],
                        "superseded_value": val_chain[u_i],
                        "is_update": True,
                    }
                )

            entity_records.append(
                {
                    "entity": entity_key,
                    "subj": subj_disp,
                    "tmpl": tmpl,
                    "lang": lang,
                    "intro_session": intro_sess,
                    "latest_value": val_chain[-1],
                    "stale_values": val_chain[:-1],
                    "is_updated": True,
                }
            )
        else:
            # Keep >= 65% of untouched facts in Session 0..1 for true long-term retention testing
            if float(rng.random()) < 0.72:
                intro_sess = int(rng.integers(0, early_cap))
            else:
                intro_sess = int(rng.integers(early_cap, n_sessions))
            val0 = pool_vals[int(rng.integers(0, len(pool_vals)))]
            session_buckets[intro_sess].append(
                {
                    "entity": entity_key,
                    "text": tmpl["init_fmt"].format(subj=subj_disp, val=val0),
                    "value": val0,
                    "superseded_value": None,
                    "is_update": False,
                }
            )
            entity_records.append(
                {
                    "entity": entity_key,
                    "subj": subj_disp,
                    "tmpl": tmpl,
                    "lang": lang,
                    "intro_session": intro_sess,
                    "latest_value": val0,
                    "stale_values": [],
                    "is_updated": False,
                }
            )

    # Flatten session buckets chronologically with deterministic intra-session shuffle
    # (preserving causal order whenever two events touch the same entity in the same session, though our sessions are strictly increasing)
    events: list[FactEvent] = []
    step_counter = 0
    for s_id in range(n_sessions):
        bucket = session_buckets[s_id]
        if len(bucket) > 1:
            order = rng.permutation(len(bucket))
            bucket = [bucket[int(i)] for i in order]
        for raw_ev in bucket:
            events.append(
                FactEvent(
                    session_id=s_id,
                    step=step_counter,
                    entity=raw_ev["entity"],
                    text=raw_ev["text"],
                    value=raw_ev["value"],
                    superseded_value=raw_ev["superseded_value"],
                    is_update=bool(raw_ev["is_update"]),
                )
            )
            step_counter += 1

    # Generate comprehensive queries across all 4 query_type buckets:
    # 1. `updated_overwrite`: every updated entity (mix of exact and paraphrase question phrasing, stale_answers = ALL older values)
    # 2. `long_term_retained`: untouched Session 0..1 entities queried after all sessions
    # 3. `paraphrase`: zero/low-keyword-overlap natural language rephrasings across untouched & updated entities
    # 4. `exact`: direct factual recall queries
    queries: list[QAQuery] = []
    q_counter = 0

    def _add_query(rec: dict[str, Any], q_text: str, q_type: str) -> None:
        nonlocal q_counter
        assert q_type in VALID_QUERY_TYPES
        queries.append(
            QAQuery(
                query_id=f"q_{q_counter:04d}",
                entity=rec["entity"],
                question=q_text,
                expected_answer=rec["latest_value"],
                stale_answers=list(rec["stale_values"]),
                query_type=q_type,
                lang=rec["lang"],
            )
        )
        q_counter += 1

    for idx, rec in enumerate(entity_records):
        tmpl = rec["tmpl"]
        subj = rec["subj"]
        q_ex = tmpl["q_exact"].format(subj=subj)
        q_pa = tmpl["q_para"].format(subj=subj)

        if rec["is_updated"]:
            # Primary contradiction overwrite check (alternating exact & paraphrased prompt)
            use_para_for_upd = (idx % 2 == 1)
            _add_query(rec, q_pa if use_para_for_upd else q_ex, "updated_overwrite")
            # Also add complementary paraphrase query for half of updated entities
            if idx % 3 == 0:
                _add_query(rec, q_pa, "paraphrase")
        else:
            if rec["intro_session"] < early_cap:
                # Untouched early-session fact -> test long-term retention + paraphrase + exact
                _add_query(rec, q_ex, "long_term_retained")
                _add_query(rec, q_pa, "paraphrase")
                if idx % 2 == 0:
                    _add_query(rec, q_ex, "exact")
            else:
                _add_query(rec, q_ex, "exact")
                _add_query(rec, q_pa, "paraphrase")

    # Ensure every single one of the 4 query_type buckets is populated even for tiny synthetic test sizes (e.g. n_entities=6)
    present_types = {q.query_type for q in queries}
    for required_qt in VALID_QUERY_TYPES:
        if required_qt not in present_types:
            fallback_rec = next(
                (r for r in entity_records if (r["is_updated"] if required_qt == "updated_overwrite" else not r["is_updated"])),
                entity_records[0],
            )
            q_field = "q_para" if required_qt == "paraphrase" else "q_exact"
            _add_query(fallback_rec, fallback_rec["tmpl"][q_field].format(subj=fallback_rec["subj"]), required_qt)

    total_update_events = sum(1 for ev in events if ev.is_update)
    return DynamicQASuite(
        name=f"dynamic_bilingual_e{n_entities}_u{n_updated}_s{n_sessions}",
        events=events,
        queries=queries,
        unique_entities=len({ev.entity for ev in events}),
        n_updates=total_update_events,
    )


def _format_lme_turn_pair(turns_raw: list[Any]) -> tuple[str, list[str]]:
    """Format a LongMemEval haystack session (list of role/content dicts) into clean User/Assistant blocks."""
    formatted_turns: list[str] = []
    cur_user: str | None = None

    for msg in turns_raw:
        if isinstance(msg, dict):
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                if cur_user is not None:
                    formatted_turns.append(f"User: {cur_user}")
                cur_user = content
            elif role == "assistant":
                if cur_user is not None:
                    formatted_turns.append(f"User: {cur_user}\nAssistant: {content}")
                    cur_user = None
                else:
                    formatted_turns.append(f"Assistant: {content}")
            else:
                label = role.capitalize() if role else "Turn"
                formatted_turns.append(f"{label}: {content}")
        elif isinstance(msg, str) and msg.strip():
            formatted_turns.append(msg.strip())

    if cur_user is not None:
        formatted_turns.append(f"User: {cur_user}")

    session_text = "\n\n".join(formatted_turns)
    return session_text, formatted_turns


def load_longmemeval_knowledge_updates(
    json_path: str | Path,
    max_items: int = 40,
) -> list[dict[str, Any]]:
    """Load local `longmemeval_oracle.json` offline and return normalized `knowledge-update` items."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Local LongMemEval JSON not found: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict):
        items_iter = raw_data.get("data") or raw_data.get("items") or []
    elif isinstance(raw_data, list):
        items_iter = raw_data
    else:
        raise ValueError(f"Unexpected JSON top-level type in {path}: {type(raw_data).__name__}")

    out: list[dict[str, Any]] = []
    cap = max(0, int(max_items))
    if cap == 0:
        return out

    for idx, item in enumerate(items_iter):
        if not isinstance(item, dict):
            continue
        if item.get("question_type") != "knowledge-update":
            continue

        haystack_sessions = item.get("haystack_sessions")
        haystack_ids = item.get("haystack_session_ids") or []
        haystack_dates = item.get("haystack_dates") or []

        sessions_norm: list[dict[str, Any]] = []
        if isinstance(haystack_sessions, list):
            for s_idx, raw_sess in enumerate(haystack_sessions):
                s_id = (
                    str(haystack_ids[s_idx])
                    if s_idx < len(haystack_ids)
                    else f"session_{s_idx}"
                )
                s_date = (
                    str(haystack_dates[s_idx])
                    if s_idx < len(haystack_dates)
                    else ""
                )
                if isinstance(raw_sess, list):
                    s_text, s_turns = _format_lme_turn_pair(raw_sess)
                elif isinstance(raw_sess, dict):
                    s_id = str(raw_sess.get("session_id", s_id))
                    s_date = str(raw_sess.get("date", s_date))
                    inner_turns = raw_sess.get("turns") or raw_sess.get("messages") or []
                    if isinstance(inner_turns, list) and inner_turns:
                        s_text, s_turns = _format_lme_turn_pair(inner_turns)
                    else:
                        s_text = str(raw_sess.get("text", "")).strip()
                        s_turns = [s_text] if s_text else []
                else:
                    s_text = str(raw_sess).strip()
                    s_turns = [s_text] if s_text else []

                sessions_norm.append(
                    {
                        "session_id": s_id,
                        "date": s_date,
                        "text": s_text,
                        "turns": s_turns,
                    }
                )
        elif isinstance(item.get("sessions"), list):
            # Support pre-normalized session lists gracefully as well
            for s_idx, raw_sess in enumerate(item["sessions"]):
                if not isinstance(raw_sess, dict):
                    continue
                raw_turns = raw_sess.get("turns") or []
                if raw_turns and isinstance(raw_turns[0], dict):
                    s_text, s_turns = _format_lme_turn_pair(raw_turns)
                else:
                    s_turns = [str(t) for t in raw_turns if str(t).strip()]
                    s_text = str(raw_sess.get("text") or "\n\n".join(s_turns)).strip()
                    if not s_turns and s_text:
                        s_turns = [s_text]
                sessions_norm.append(
                    {
                        "session_id": str(raw_sess.get("session_id", f"session_{s_idx}")),
                        "date": str(raw_sess.get("date", "")),
                        "text": s_text,
                        "turns": s_turns,
                    }
                )

        ans_raw = item.get("answer", "")
        if isinstance(ans_raw, list):
            ans_str = str(ans_raw[0]) if ans_raw else ""
        else:
            ans_str = str(ans_raw)

        out.append(
            {
                "question_id": str(item.get("question_id", f"ku_{idx}")),
                "question": str(item.get("question", "")).strip(),
                "answer": ans_str.strip(),
                "question_date": str(item.get("question_date", "")),
                "sessions": sessions_norm,
                "answer_session_ids": [str(x) for x in (item.get("answer_session_ids") or [])],
            }
        )
        if len(out) >= cap:
            break

    return out
