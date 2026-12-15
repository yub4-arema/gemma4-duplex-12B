"""Anti-template Hard Blockers (`audit_dataset.py` T1-T6, T10, T11) must reject v09-style data.

The dialogues here are test fixtures only and must never be used as training data.
"""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import sys

import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", V09_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_dataset  # noqa: E402

# `v09/data/` is gitignored, so a child worktree only finds it in the main checkout.
TRAIN_CANDIDATES = (
    V09_ROOT.parent / "v09" / "data" / "duplex_v1" / "train.jsonl",
    Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\v09\data\duplex_v1\train.jsonl"),
)

CLEAN_PAIRS = [
    ("明日の朝、ゴミ出しって何曜日だっけ", "燃えるゴミなら火曜と金曜が多いですけど、地域の表を一度見ておくと安心です。"),
    ("自転車のチェーンが外れちゃった", "後ろの歯車に先にかけて、ペダルをゆっくり回すと戻りやすいですよ。"),
    ("昨日見た映画、最後で泣いちゃって", "ラストで泣ける作品は余韻が長いですよね。どの場面が一番来ました？"),
    ("お米を炊くの忘れてた", "早炊きにすれば三十分くらいで間に合うかもしれません。"),
    ("英語の面接が不安なんだよね", "志望理由を短い三文にして、声に出して練習すると落ち着きます。"),
    ("猫が段ボールから出てこない", "気に入った箱は城なので、しばらくそっとしておきましょう。"),
    ("最近ずっと肩がこる", "画面の高さを目線に合わせるだけでも、首の負担はかなり減ります。"),
    ("この漢字、なんて読むんだろう", "形を教えてもらえれば一緒に考えますよ。部首は何に見えますか。"),
    ("旅行は北と南どっちがいいかな", "今の季節なら暖かい方が歩きやすいです。食べたい物で決めるのも手ですね。"),
    ("パソコンの動きが急に重くて", "再起動の前に、裏で動いているアプリを確認してみてください。"),
    ("友だちの誕生日、何を贈ろう", "相手がよく使う消耗品を少し良いものにすると、外れにくいです。"),
    ("朝なかなか起きられない", "起きる時刻を固定して、先にカーテンを開けるのが効きます。"),
    ("カレーを作りすぎた", "小分けにして冷凍すれば、忙しい日の自分が助かりますね。"),
    ("走り始めたら膝が痛い", "痛む間は休んで、続くようなら整形外科で診てもらいましょう。"),
    ("図書館の本、返すの今日までだ", "閉館後でも返却ポストがある館は多いので、入口を見てみてください。"),
    ("観葉植物の葉が黄色くなった", "水のやりすぎかもしれません。土が乾いてから与えてみましょう。"),
    ("会議が長引いて昼を逃した", "それはお疲れさまです。軽くでも何かつまんでから続けてくださいね。"),
    ("雨の日は気分が沈む", "そういう日は予定を一つ減らして、温かい飲み物でのんびりしましょう。"),
    ("鍵をどこに置いたか分からない", "帰ってから最初に触った場所を順にたどると、見つかることが多いです。"),
    ("新しい靴で靴ずれした", "当たる所に保護テープを貼って、短い外出から慣らしてください。"),
    ("数学の証明で手が止まってる", "結論から逆にたどって、何が言えれば足りるのか書き出してみましょう。"),
    ("冷蔵庫に卵とねぎしかない", "それなら卵焼きでも炒飯でもいけます。ご飯はありますか。"),
    ("引っ越しの荷造りが終わらない", "使う頻度の低い部屋から箱に詰めると、生活が崩れません。"),
    ("歌が下手でカラオケが怖い", "音域の狭い曲を一つ持っておくと、気持ちがずっと楽になりますよ。"),
]


def _rows(pairs: list[tuple[str, str]]) -> list[dict]:
    return [
        {"id": f"r{i}", "subtype": "speak_llm", "heard_text": q, "full_text": q, "response_text": a, "history": []}
        for i, (q, a) in enumerate(pairs)
    ]


def _failed(report: dict) -> set[str]:
    return {name.split("_")[0] for name, check in report.items() if not check["pass"]}


def _template_4x4x4(n: int = 120, slot: bool = False) -> list[dict]:
    openers = ("ほほう、それは興味深いですね！", "おや、また面白い話ですね！", "なんと、初めて聞きましたよ！", "ふむふむ、記録しておきます！")
    mids = ("人間の生態として実に味があります。", "観察対象として満点を差し上げます。", "理系の視点でも見逃せない出来事です。", "締め切り前より落ち着いていられますね。")
    closers = ("続きの報告も楽しみにしてます。", "明日までには片付けてくださいね。", "今日は特別に褒めておきます。", "とりあえず深呼吸しておきましょう。")
    combos = list(product(openers, mids, closers))
    rows = []
    for i in range(n):
        o, m, c = combos[i % len(combos)]
        quoted = f"「出来事その{i}」の件、" if slot else ""
        rows.append((f"出来事その{i}があった", o + quoted + m + c))
    return _rows(rows)


def test_clean_diverse_dialogues_pass_every_blocker() -> None:
    rows = _rows(CLEAN_PAIRS)
    rows.append(
        {
            "id": "mono",
            "subtype": "speak_long20s",
            "script_id": "mono_0001",
            "full_text": "それでね、駅まで歩いたんだけど、途中で雨が降ってきて、結局引き返したんだ。",
            "response_text": "引き返して正解でしたね。濡れた服はすぐ乾かしてください。",
        }
    )
    rows += [{"id": f"s{i}", "text_input": f"宣伝コメント{i}", "response_text": "[skip]"} for i in range(30)]
    rows += [{"id": f"l{i}", "subtype": "listen_mid_tts", "response_text": ""} for i in range(30)]
    report = audit_dataset.audit_anti_template(rows)
    assert _failed(report) == set(), report


def test_synthetic_4x4x4_template_is_rejected() -> None:
    report = audit_dataset.audit_anti_template(_template_4x4x4())
    assert {"T1", "T3", "T6"} <= _failed(report), report


def test_slot_filled_4x4x4_template_is_rejected() -> None:
    """The v09 shape: a quoted input snippet makes every string unique."""
    report = audit_dataset.audit_anti_template(_template_4x4x4(n=300, slot=True))
    assert report["T1_exact_duplicates"]["unique_ratio"] == 1.0
    assert {"T3", "T4", "T6"} <= _failed(report), report


def test_slot_filled_skeleton_is_rejected_even_without_exact_duplicates() -> None:
    """Each response is unique; only the masked frame betrays the template."""
    words = ("オムライス", "たこ焼き", "担々麺", "線形代数", "量子力学", "イヤホン", "関数電卓", "定期券")
    rows = _rows([(f"{w}の話なんだけど", f"ようこそ！{w}の話題ですか、今日は特別に聞き役になりますね。") for w in words])
    report = audit_dataset.audit_anti_template(rows)
    assert report["T1_exact_duplicates"]["pass"] is True
    assert report["T4_slot_skeletons"]["pass"] is False, report["T4_slot_skeletons"]


@pytest.mark.parametrize("dummy", audit_dataset.KNOWN_DUMMY_RESPONSES)
def test_known_dummy_string_is_rejected_anywhere(dummy: str) -> None:
    rows = _rows(CLEAN_PAIRS)
    rows[3]["response_text"] = f"[calm, dry]{dummy}"
    assert audit_dataset.audit_anti_template(rows)["T2_dummy_strings"]["response_hits"] == 1
    rows = _rows(CLEAN_PAIRS)
    rows[3]["history"] = [{"user_text": "やあ", "ai_text": dummy}]
    report = audit_dataset.audit_anti_template(rows)["T2_dummy_strings"]
    assert (report["pass"], report["history_hits"]) == (False, 1)


def test_fixed_reply_for_every_speech_clip_is_rejected() -> None:
    rows = _rows([(q, "なるほど、そうなんですね。") for q, _ in CLEAN_PAIRS])
    assert {"T1", "T2", "T3", "T4", "T5"} <= _failed(audit_dataset.audit_anti_template(rows))


def test_near_duplicate_pairs_are_rejected() -> None:
    base = "駅前の新しい店は平日の昼が空いていて、ゆっくり座れるのでおすすめです"
    rows = _rows([(f"質問{i}", base + tail) for i, tail in enumerate("よねわさぞな")])
    report = audit_dataset.audit_anti_template(rows)
    assert report["T1_exact_duplicates"]["pass"] is True
    assert report["T5_near_duplicates"]["pass"] is False


@pytest.mark.parametrize(
    "record",
    [
        # v09 builder shape: unrelated utterances joined by spaces, no script id.
        {"full_text": "明日、発酵機能で試してみる おせち、やっぱり手作りかしら。 そうすっか、ありがとな"},
        {"full_text": "明日試してみる。 ありがとな", "script_id": "s1"},
        {"full_text": "ひと続きに聞こえる文。", "script_ids": ["s1", "s2"]},
        {"full_text": "出所の分からない独話。"},
    ],
)
def test_multi_script_or_unverifiable_long20s_is_rejected(record: dict) -> None:
    rows = [{"id": "x", "subtype": "listen_long20s", "response_text": "", **record}]
    assert audit_dataset.audit_anti_template(rows)["T10_long20s_single_script"]["pass"] is False


# ---------------------------------------------------------------------------
# T11: static scan of dataset builders
# ---------------------------------------------------------------------------

# Deterministic mirror of the three v09 builder patterns; runs even after the builder is rewritten.
MIRROR_BUILDER = '''
def audio_responses(items):
    markers = {"train": (("あっ！", "ほほう！"), ("奥から、", "目で見ても、"))}
    out = []
    for i, it in enumerate(items):
        openers, mids = markers["train"]
        out.append(f"{openers[i % 2]}{mids[i % 2]}「{it['text'][:4]}」")
    return out

def build(items, rows):
    for it in items:
        rows.append({"response_text": it.get("ai_reply") or "なるほど、そうなんですね。"})
    resps = audio_responses(items)
    for it, resp in zip(items, resps):
        save(response_text=resp)
    foods = ["オムライス", "たこ焼き"]
    for food in foods:
        rows.append({"text_input": "コメント: " + food})
'''

# A legitimate builder: model-generated or corpus text, Japanese only in prompts and patterns.
CLEAN_BUILDER = '''
import json, re

SYSTEM = "あなたは日本語の音声対話AIです。"
PROMPTS = ["丁寧に答えてください。", "短く答えてください。"]

def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

def sample(items, n):
    return list(items)[:n]

def build(path, llm):
    rows = []
    for item in sample(PROMPTS, 1):
        rows.append({"system_text": item})
    for item in sample(load(path), 10):
        reply = llm.generate(system=SYSTEM, instruction="自然に返事をしてください。", audio=item["wav"])
        rows.append({"system_text": SYSTEM, "response_text": reply, "text_input": re.sub(r"。$", "", item["text"])})
        save(response_text=item.get("response_text", ""), ai_text=item["ai_text"].replace("｜", ""))
    return rows
'''


def test_static_scan_catches_the_mirrored_v09_patterns() -> None:
    hits = audit_dataset.scan_builder_source(MIRROR_BUILDER)
    lines = MIRROR_BUILDER.splitlines()
    flagged = {(lines[h["line"] - 1].strip(), h["sink"]) for h in hits}
    assert flagged == {
        ('rows.append({"response_text": it.get("ai_reply") or "なるほど、そうなんですね。"})', "response_text"),
        ("save(response_text=resp)", "response_text"),
        ('rows.append({"text_input": "コメント: " + food})', "text_input"),
    }


def test_static_scan_accepts_a_builder_without_synthesised_text() -> None:
    assert audit_dataset.scan_builder_source(CLEAN_BUILDER) == []


def test_static_scan_of_the_committed_builder() -> None:
    source = audit_dataset.BUILDER_PATH.read_text(encoding="utf-8")
    report = audit_dataset.audit_builder()
    if "_tofu_audio_responses_unique" not in source:
        assert report["pass"] is True, report
        return
    assert report["pass"] is False
    lines = source.splitlines()
    flagged = "\n".join(lines[v["line"] - 1] for v in report["violations"] if v["sink"] == "response_text")
    for legacy in ("なるほど、そうなんですね。", "response_text=resp_txt", '"response_text": resp,'):
        assert legacy in flagged, legacy


def test_missing_builder_fails_closed(tmp_path: Path) -> None:
    assert audit_dataset.audit_builder(tmp_path / "gone.py")["pass"] is False


def test_text_audit_reads_splits_and_fails_on_templates(tmp_path: Path) -> None:
    builder = tmp_path / "builder.py"
    builder.write_text(CLEAN_BUILDER, encoding="utf-8")
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _rows(CLEAN_PAIRS)), encoding="utf-8"
    )
    report, ok = audit_dataset.run_text_audit(tmp_path, builder)
    assert ok is True, report
    (tmp_path / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _template_4x4x4()), encoding="utf-8"
    )
    assert audit_dataset.run_text_audit(tmp_path, builder)[1] is False


def test_anti_template_blockers_on_local_train_split() -> None:
    path = next((p for p in TRAIN_CANDIDATES if p.exists()), None)
    if path is None:
        raise AssertionError("read-only asset missing: v09/data/duplex_v1/train.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = audit_dataset.audit_anti_template(rows)
    if any(str(r.get("response_text")) == "なるほど、そうなんですね。" for r in rows):
        # The v09 duplex_v1 split: every blocker except T5 (its pair ratio is under 0.5%).
        assert {"T1", "T2", "T3", "T4", "T6", "T10"} <= _failed(report), report
    else:
        assert _failed(report) == set(), report
