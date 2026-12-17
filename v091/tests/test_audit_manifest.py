"""audit_dataset.py の manifest 入口（ヘッド学習データの学習前監査）。

機械テンプレが 1 件でも混ざる・評価と重なる・ラベルが成り立たないなら、非 0 で終わる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_dataset as A  # noqa: E402

UTTER = [
    "昨日の夜に急に思い立って、押し入れの奥から古いアルバムを引っ張り出してみたんだ",
    "駅前のパン屋さんが来月で閉まるって聞いて、ちょっとショックを受けてます",
    "来週の月曜に健康診断があるのに、今日の夕飯をうっかりラーメンにしてしまった",
    "このまえ借りた小説、後半の展開が読めなくて一気に最後まで読み切っちゃいました",
    "ベランダのトマトが初めて赤くなったので、写真を撮って母に送りました",
    "新しいイヤホンの低音がすごくて、通学の電車で思わず目を閉じてしまった",
    "雨の日の図書館って妙に落ち着くから、レポートの前はいつもそこに籠もります",
    "猫が机の上のコップを落としたのに、まったく悪びれない顔でこっちを見ていた",
    "引っ越しの荷造りがなかなか終わらなくて、段ボールの山に囲まれて寝ています",
    "自転車のチェーンが外れて、坂の途中で押して歩く羽目になったよ",
    "祖母が作ってくれた梅干しの味が忘れられなくて、作り方を教わりに行くつもり",
    "今朝ホームで落としたハンカチを、見知らぬ人が走って届けてくれたんです",
    "夏フェスのチケットが当たったから、それまでに体力をつけておかないと",
    "うちの近所に新しくできた銭湯が、思ったよりずっと広くて驚きました",
    "友達に勧められて始めた将棋アプリに、すっかりはまってしまっている",
    "コーヒーミルを買ってから、毎朝の豆を挽く時間が一日の楽しみになった",
    "深夜に見つけた古い映画が思いがけず面白くて、朝まで観てしまいました",
    "兄の結婚式で読むスピーチの原稿が、何度書き直してもしっくりこない",
    "最近ランニングを始めたら、いつもの景色が少し違って見えてきた",
    "ずっと探していた絶版の図鑑が、古本屋の棚の隅にひっそり置いてあった",
    "お弁当のおかずを前の晩に仕込むようにしたら、朝がだいぶ楽になりました",
    "台風が近づいているので、ベランダの植木鉢を全部部屋に避難させたところ",
    "ひさしぶりに会った幼なじみが、昔と変わらない笑い方をしていて安心した",
    "どうしても眠れない夜は、窓を少し開けて虫の声を聞くことにしている",
    "会社の先輩に教わったショートカットキーが、仕事の速さを劇的に変えた",
    "商店街の福引で一等の温泉旅行を引き当てて、一緒にいた家族が全員固まった",
    "手帳に書き込む予定より、空白の日のほうが愛おしく感じる年頃になった",
    "山小屋で飲んだ温かいスープの味を、いまだに時々思い出すことがあるよ",
    "水族館のクラゲの水槽の前で、気づいたら三十分も立ち尽くしていました",
    "大掃除で出てきた小学生の頃の日記に、自分でも笑うような夢が書かれていた",
]
PAIRS = [
    ("週末は何をして過ごしましたか", "近所の公園を歩いて、帰りに商店街でコロッケを買いました。"),
    ("最近寝不足でさ", "それはつらいですね。寝る前に画面を見る時間を少し減らしてみませんか。"),
    ("おすすめの本ある？", "短編集なら通勤の合間にも読みやすいので、まずそこから試してみてください。"),
    ("明日の天気が心配で", "午後から雨が降る予報なので、折りたたみ傘を持っていくと安心ですよ。"),
    ("カレーに隠し味って入れる？", "チョコレートを少しだけ入れると、コクが出て深い味になりますよ。"),
]


def build(tmp: Path, mutate=None):
    root = tmp / "root"
    rail = root / "rail"
    prev = root / "prev"
    rail.mkdir(parents=True)
    (prev / "b1").mkdir(parents=True)
    rows = []
    for i, t in enumerate(UTTER):
        a = root / "audio" / f"c{i}.npy"
        a.parent.mkdir(exist_ok=True)
        a.write_bytes(f"audio-{i}".encode())
        hist = [list(PAIRS[i % len(PAIRS)])] if i % 3 == 0 else []
        rows.append({
            "id": f"c{i}", "src": "prev", "kind": "talks" if i % 2 else "short_reply",
            "audio": a.relative_to(root).as_posix(), "split": "train", "speaker": f"spk_{i % 6}",
            "text": t, "lead_ms": 400.0, "end_ms": 3000.0, "reply": True, "n_ticks": 20, "system": None,
            "history": hist,
        })
    (rail / "talks_test.jsonl").write_text(json.dumps({"id": "t1", "audio_sha256": "e" * 64}) + "\n", encoding="utf-8")
    (prev / "b1" / "clips.jsonl").write_text(
        json.dumps({"id": "t1", "speaker": "spk_test", "audio_text": "評価側にだけ出てくる独特な話題について語っている長めの文章です"}) + "\n",
        encoding="utf-8")
    if mutate:
        mutate(rows, root, rail, prev)
    ev = A.rail_eval_index(rail_dir=rail, v09_eval=root / "none.jsonl", prev_dir=prev)
    return rows, root, ev


def run(tmp, mutate=None):
    rows, root, ev = build(tmp, mutate)
    return A.audit_manifest(rows, root=root, ev=ev, sample=5)


def test_clean_manifest_passes(tmp_path):
    rep, ok = run(tmp_path)
    failed = {k: v for k, v in rep["checks"].items() if not v["pass"]}
    assert ok and not failed, failed
    assert len(rep["meaning_sample"]) == 5 and rep["n_utterances"] == 30


def test_duplicate_utterances_fail(tmp_path):
    def m(rows, *_):
        for r in rows[1:6]:
            r["text"] = rows[0]["text"]
    rep, ok = run(tmp_path, m)
    assert not ok and not rep["checks"]["U_T1_exact_duplicates"]["pass"]


def test_known_dummy_reply_in_history_fails(tmp_path):
    def m(rows, *_):
        rows[0]["history"] = [["元気？", "なるほど、そうなんですね。"]]
    rep, ok = run(tmp_path, m)
    assert not ok and not rep["checks"]["R_T2_dummy_strings"]["pass"]


def test_fixed_reply_template_in_history_fails(tmp_path):
    def m(rows, *_):
        for i, r in enumerate(rows[:12]):
            r["history"] = [[f"質問その{i}です", "それはいい考えですね、ぜひ続けてみてください。"]]
    rep, ok = run(tmp_path, m)
    assert not ok
    assert not rep["checks"]["R_T1_exact_duplicates"]["pass"] or not rep["checks"]["R_T3_sentence_reuse"]["pass"]


def test_prefix_boilerplate_fails(tmp_path):
    def m(rows, *_):
        for r in rows[:10]:
            r["text"] = "えっとですね実はですね、" + r["text"]
    rep, ok = run(tmp_path, m)
    assert not ok and not rep["checks"]["U_T6_affix_boilerplate"]["pass"]


@pytest.mark.parametrize("what", ["speaker", "sentence", "ngram", "audio"])
def test_overlap_with_rail_data_fails(tmp_path, what):
    def m(rows, root, rail, prev):
        if what == "speaker":
            rows[0]["speaker"] = "spk_test"
        elif what == "sentence":
            rows[0]["text"] = "評価側にだけ出てくる独特な話題について語っている長めの文章です"
        elif what == "ngram":
            rows[0]["text"] = "ところで評価側にだけ出てくる独特な話題の件ですが"
        else:
            rows[0]["audio"] = "audio/c0.npy"
            import hashlib
            h = hashlib.sha256((root / rows[0]["audio"]).read_bytes()).hexdigest()
            (rail / "talks_test.jsonl").write_text(
                json.dumps({"id": "t1", "audio_sha256": "e" * 64}) + "\n" + json.dumps({"id": "t2", "audio_sha256": h}) + "\n",
                encoding="utf-8")
    rep, ok = run(tmp_path, m)
    leak = rep["checks"]["M2_no_overlap_with_rail_data"]
    assert not ok and not leak["pass"]
    key = {"speaker": "speaker_overlap", "sentence": "sentence_overlap", "ngram": "ngram8_overlap_clips", "audio": "audio_sha256_overlap"}[what]
    assert leak[key] >= 1


def test_nested_eval_hashes_and_texts_are_collected(tmp_path):
    rail = tmp_path / "r"
    rail.mkdir()
    (rail / "blind_scenarios.jsonl").write_text(
        json.dumps({"id": "b", "turns": [{"audio_sha256": "a" * 64}]}) + "\n", encoding="utf-8")
    (rail / "initiative.jsonl").write_text(
        json.dumps({"id": "i", "history": [{"role": "user", "text": "評価の発話"}]}) + "\n", encoding="utf-8")
    ev = A.rail_eval_index(rail_dir=rail, v09_eval=tmp_path / "x", prev_dir=tmp_path / "y")
    assert "a" * 64 in ev["hashes"] and "評価の発話" in ev["texts"]


def test_reply_clip_without_speak_tick_fails(tmp_path):
    def m(rows, *_):
        rows[0]["end_ms"], rows[0]["n_ticks"] = 4800.0, 20  # 発話終了 + 240 ms が 20 tick (4800 ms) に収まらない
    rep, ok = run(tmp_path, m)
    assert not ok
    assert rep["checks"]["M1_label_reachability"]["n_reply_clips_without_speak_tick"] == 1


def test_schema_problems_fail(tmp_path):
    def m(rows, *_):
        del rows[0]["speaker"]
    rep, ok = run(tmp_path, m)
    assert not ok and not rep["checks"]["M0_schema"]["pass"]

    def m2(rows, root, *_):
        (root / rows[1]["audio"]).unlink()
    rep, ok = run(tmp_path / "2", m2)
    assert not ok and rep["checks"]["M0_schema"]["n_missing_audio"] == 1

    def m3(rows, *_):
        rows[1]["id"] = rows[0]["id"]
    rep, ok = run(tmp_path / "3", m3)
    assert not ok and rep["checks"]["M0_schema"]["duplicate_ids"] == 1


def test_empty_manifest_fails(tmp_path):
    rep, ok = A.audit_manifest([], root=tmp_path, ev={"hashes": set(), "texts": set(), "speakers": set(), "unresolved_eval_ids": 0})
    assert not ok


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    rows, root, ev = build(tmp_path)
    mp = root / "manifest.jsonl"
    mp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(A, "rail_eval_index", lambda: ev)
    monkeypatch.setattr(A, "REPO_ROOT", root)
    monkeypatch.setattr(sys, "argv", ["audit_dataset.py", "--manifest", str(mp), "--sample", "3"])
    monkeypatch.setattr(A, "run_manifest_audit", lambda p, root=root, sample=3: A.audit_manifest(A._read_jsonl(p), root=root, ev=ev, sample=sample))
    assert A.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["all_pass"] and len(out["meaning_sample"]) == 3

    rows[0]["text"] = rows[1]["text"] = rows[2]["text"] = rows[3]["text"] = "同じ文章が何度も出てくる"
    mp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert A.main() == 1


@pytest.mark.parametrize("gram", ["てしまいました。", "っちゃったんだよ", "ってるんだよね。", "ちゃうんだよね。", "ってたんだけど、", "なるんですよね。"])
def test_ending_only_grams_are_recognised(gram):
    assert A.is_ending_only_gram(gram)


@pytest.mark.parametrize("gram", ["ておけばよかった", "ありがとうございます"[:8], "を読み上げます。", "評価側にだけ出てく", "コーヒーミルを買っ", "ABCDEFGH", "ってるんだよ12"])
def test_grams_with_a_content_word_are_not_ending_only(gram):
    assert not A.is_ending_only_gram(gram)


def _overlap_run(tmp_path, own, eval_text):
    def m(rows, root, rail, prev):
        rows[0]["text"] = own
        (prev / "b1" / "clips.jsonl").write_text(
            json.dumps({"id": "t1", "speaker": "spk_test", "audio_text": eval_text}) + "\n", encoding="utf-8")
    return run(tmp_path, m)


def test_ending_only_overlap_passes(tmp_path):
    rep, ok = _overlap_run(tmp_path, "犬を散歩させていたら滑ってしまいました。", "財布を落としてしまいました。")
    leak = rep["checks"]["M2_no_overlap_with_rail_data"]
    assert leak["pass"] and leak["ngram8_overlap_clips"] == 0 and leak["ngram8_ending_only_ignored"] >= 1


def test_content_overlap_still_fails(tmp_path):
    rep, ok = _overlap_run(tmp_path, "犬を散歩させていたら転んでしまいました。", "朝から犬を散歩させていたら雨が降った")
    leak = rep["checks"]["M2_no_overlap_with_rail_data"]
    assert not leak["pass"] and leak["ngram8_overlap_clips"] == 1


def test_hiragana_content_word_overlap_still_fails(tmp_path):
    rep, ok = _overlap_run(tmp_path, "帰り際に、ありがとうございますと言われた", "先生にありがとうございますと伝えた")
    assert not rep["checks"]["M2_no_overlap_with_rail_data"]["pass"]
