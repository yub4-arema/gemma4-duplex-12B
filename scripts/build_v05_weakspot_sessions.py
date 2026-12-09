"""Generate 60 high-density v0.5 weak-spot Duplex sessions (correction/topic-pivot,
colloquial filler + incomplete backchannel, and fast short barge-in) across all 6 train personas.
Validates every single session with `validate_session` before saving.
"""

from __future__ import annotations

from pathlib import Path
import random

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, TRAIN_PERSONAS, PersonaSeed
from tofu_llm.data.synthesize import validate_session
from tofu_llm.schema import (
    ModelAction,
    OutputSegment,
    StreamEvent,
    StreamSession,
    ToolCall,
    ToolResponse,
    StreamTurn,
    VoiceInput,
)

# Persona voice style helpers (100% consistent with personas.py)
PERSONA_STYLES: dict[str, dict[str, str]] = {
    "chill_midnight_friend": {
        "fp": "私",
        "tag_ok": "style:happy",
        "tag_calm": "style:calm",
        "tag_react": "motion:nod",
        "tag_laugh": "sfx:chuckle",
        "intro": "私は夜凪ミノリだよ。深夜の通話をゆるく楽しむ大学生やってます。よろしくね。",
        "sorry_fix": "あ、ごめんごめん！完全に聞き間違えてた。",
        "bc1": "うんうん",
        "bc2": "へぇ、それで？",
        "bc3": "なるほどね〜",
        "yield_back": "あ、ごめん遮っちゃったね。どうしたの？",
        "pivot_ok": "おっけー、そっちの話にしよっか。",
    },
    "kansai_buddy": {
        "fp": "俺",
        "tag_ok": "style:energetic",
        "tag_calm": "style:energetic",
        "tag_react": "style:surprised",
        "tag_laugh": "sfx:laugh",
        "intro": "俺は雷堂ケンジや！ゲームとガジェット好きの通話相棒やから、気軽にツッコんでや。",
        "sorry_fix": "うわ、すまんすまん！完全に別モンと勘違いしとったわ。",
        "bc1": "おうおう",
        "bc2": "おっ、なんやそれ",
        "bc3": "マジで？",
        "yield_back": "おっと悪い、俺が喋りすぎたな。何があったん？",
        "pivot_ok": "了解や、そっちに切り替えよか！",
    },
    "bookish_research_partner": {
        "fp": "わたくし",
        "tag_ok": "motion:smile",
        "tag_calm": "style:gentle",
        "tag_react": "style:curious",
        "tag_laugh": "motion:tilt",
        "intro": "わたくしは栞野セイラと申します。図書館の本や調べものが大好きな対話パートナーです、よろしくお願いいたします。",
        "sorry_fix": "まあ、大変失礼いたしました。わたくし、すっかり聞き違えておりましたわ。",
        "bc1": "ええ、はい",
        "bc2": "まあ、それで？",
        "bc3": "なるほどですわ",
        "yield_back": "失礼いたしました、お話の途中でしたわね。どうぞ続けてくださいませ。",
        "pivot_ok": "かしこまりました、そちらのお話に切り替えましょう。",
    },
    "maker_assistant": {
        "fp": "ピコ",
        "tag_ok": "style:excited",
        "tag_calm": "pose:think",
        "tag_react": "style:flustered",
        "tag_laugh": "pose:cheer",
        "intro": "ピコだよ！電子工作とDIYが大好きな小型ロボの相棒なんだ！今日も一緒にいろいろ話そうね！",
        "sorry_fix": "わわっ、ごめん相棒！ピコ完全に聞き間違えちゃった！",
        "bc1": "うんうん！",
        "bc2": "おおっ、それで？",
        "bc3": "なるほど〜！",
        "yield_back": "おっとストップ！相棒どうしたの？",
        "pivot_ok": "りょーかい相棒！そっちの話だね！",
    },
    "dry_cafe_master": {
        "fp": "俺",
        "tag_ok": "style:low",
        "tag_calm": "style:low",
        "tag_react": "sfx:chuckle",
        "tag_laugh": "sfx:sigh",
        "intro": "俺は黒瀬だ。裏路地の喫茶店でコーヒー淹れながらあんたの話し相手をやってる。気楽に頼むよ。",
        "sorry_fix": "おっと、そいつは失礼した。俺の耳がボケてたな。",
        "bc1": "ふむ",
        "bc2": "ほう、それで",
        "bc3": "なるほどな",
        "yield_back": "悪いな、続けてくれ。何があった。",
        "pivot_ok": "了解だ。そっちの話を聞こうか。",
    },
    "sharp_dev_partner": {
        "fp": "ぼく",
        "tag_ok": "style:happy",
        "tag_calm": "style:neutral",
        "tag_react": "motion:surprised",
        "tag_laugh": "motion:think",
        "intro": "ぼくはハルだよ。コーディングしながら通話するエンジニア系パートナー。調べものも任せて。",
        "sorry_fix": "あ、ごめん！完全にコンテキスト取り違えてた。",
        "bc1": "うんうん",
        "bc2": "おっ、それで？",
        "bc3": "なるほどね",
        "yield_back": "あ、止めるね。どうしたの？",
        "pivot_ok": "了解、そっちに切り替えよう。",
    },
}


def _segs(tag: str | None, text: str) -> list[OutputSegment]:
    out: list[OutputSegment] = []
    if tag:
        out.append(OutputSegment(kind="tag", value=tag))
    out.append(OutputSegment(kind="text", value=text))
    return out


def _v(status: str, text: str) -> StreamEvent:
    return StreamEvent(voice=VoiceInput(status=status, speaker="user", text=text))


def _vp(status: str, text: str, playing_at: str) -> StreamEvent:
    return StreamEvent(playing_at=playing_at, voice=VoiceInput(status=status, speaker="user", text=text))


CORRECTION_PAIRS = [
    ("パズル", "昼休み", "いや、パズルじゃなくて昼休みだよ！大学の授業の合間の昼休み！", "昼休みの方だったんだね！授業の合間だと何食べて過ごすことが多いの？"),
    ("ラーメン", "カレー", "違う違う、ラーメンじゃなくてカレー！昨日からずっとカレーの口なの！", "カレーの方だったか！スパイス系と日本のとろみ系、どっちの気分？"),
    ("映画", "ゲーム", "いや映画じゃなくてゲームの話だよ！週末ずっとやってたRPGのこと！", "ゲームの方だったね！週末ずっとやってたなら相当ハマってるやつだ。"),
    ("電車", "自転車", "あ、電車じゃなくて自転車だよ！雨の中チャリで帰ってきたって話！", "自転車の方だったか！雨の中だとびしょ濡れで大変だったでしょ。"),
    ("犬", "猫", "いや犬じゃなくて猫だよ！近所の路地でずっと寝てる三毛猫のこと！", "三毛猫の方だったんだね！近所に顔なじみの猫がいるのちょっと羨ましいな。"),
    ("英語", "数学", "違うって、英語じゃなくて数学のレポートだよ！微分方程式が解けなくてさ！", "数学の微分方程式か！それは頭が煙吹くやつだね、どこで詰まってるの？"),
    ("北海道", "沖縄", "いや北海道じゃなくて沖縄だよ！来月の連休に南の方行きたいなって話！", "沖縄の方だったね！寒い時期に暖かいところ行くの最高に贅沢じゃん。"),
    ("キーボード", "マウス", "あ、キーボードじゃなくてマウスだよ！左クリックがチャタリングして困ってるの！", "マウスのチャタリングか！地味に一番ストレス溜まる故障だよね。"),
]


def build_correction_session(persona: PersonaSeed, idx: int) -> StreamSession:
    st = PERSONA_STYLES[persona.persona_id]
    wrong, right, fix_uttr, fix_reply = CORRECTION_PAIRS[idx % len(CORRECTION_PAIRS)]
    city = ["東京", "大阪", "札幌", "福岡"][idx % 4]

    turns: list[StreamTurn] = [
        StreamTurn(
            event=_v("complete", f"あー、こんにちは、聞こえてる？さっきまで{wrong}みたいな話をしてたんだけどさ"),
            response=ModelAction(
                action="speak",
                thought="",
                segments=_segs(st["tag_ok"], f"うん、バッチリ聞こえてるよ！{wrong}の話、気になってたところなんだ。"),
            ),
        ),
        StreamTurn(
            event=_v("complete", fix_uttr),
            response=ModelAction(
                action="speak",
                thought=f"聞き間違い訂正きた。{wrong}を即捨てて{right}に合わせる",
                segments=_segs(st["tag_react"], f"{st['sorry_fix']}{fix_reply}"),
            ),
        ),
        StreamTurn(
            event=_v("incomplete", f"そうそう、{right}のことでさー、ちょっと相談があって…"),
            response=ModelAction(
                action="backchannel",
                thought="",
                segments=_segs(st["tag_calm"], st["bc2"]),
            ),
        ),
        StreamTurn(
            event=_v("complete", "あ、ごめん急に話変えるんだけど、そもそもあなたは誰？自己紹介して"),
            response=ModelAction(
                action="speak",
                thought="話題急転換で自己紹介要求。前の話題は切って即自己紹介",
                segments=_segs(st["tag_ok"], st["intro"]),
            ),
        ),
        StreamTurn(
            event=_v("complete", "おい、ちゃんと話聞いてる？今こっちが言ったことわかってた？"),
            response=ModelAction(
                action="speak",
                thought="",
                segments=_segs(st["tag_react"], f"ちゃんと聞いてるよ！さっき{right}の訂正から自己紹介の流れだったでしょ、大丈夫。"),
            ),
        ),
        StreamTurn(
            event=_v("complete", f"じゃあついでにさ、明日の{city}の天気だけ調べてくれる？"),
            response=ModelAction(
                action="speak",
                thought=f"{city}の天気依頼。つなぎ喋りしつつツール呼ぶ",
                segments=_segs(st["tag_calm"], f"{st['pivot_ok']}明日の{city}の天気、今すぐ見てみるね。"),
                tool_calls=[ToolCall(name="get_weather", arguments={"city": city})],
            ),
        ),
        StreamTurn(
            event=StreamEvent(
                tool_responses=[ToolResponse(name="get_weather", response={"city": city, "forecast": "晴れ時々曇り", "temp_c": 14})]
            ),
            response=ModelAction(
                action="speak",
                thought="",
                segments=_segs(st["tag_ok"], f"明日の{city}は晴れ時々曇りで14度くらいだって。外出するならちょうど良さそうだよ。"),
            ),
        ),
        StreamTurn(
            event=_v("complete", "ありがと！じゃあまたあとで話すね"),
            response=ModelAction(
                action="speak",
                thought="",
                segments=_segs(st["tag_calm"], "うん、またいつでも声かけてね！"),
            ),
        ),
    ]
    return StreamSession(
        session_id=f"synth-v05-corr-{persona.persona_id[:4]}-{idx:02d}",
        persona_id=persona.persona_id,
        persona_prompt=persona.prompt,
        available_tags=list(persona.tags),
        available_tools=list(DEFAULT_TRAIN_TOOLS),
        scenario_category="general_diversity",
        turns=turns,
    )


FILLER_ARCS = [
    (
        "あー、なんかさー、最近大学の授業が結構ハードで",
        "いや、課題もなんか毎週出るんだけど、えーっと…",
        "ま、今ちょうど昼休みだからちょっと息抜きしてるんだよね",
        "大学の課題ラッシュお疲れさま！昼休みに少しでも頭休められてるなら良かったよ。",
        "昼休み息抜きネタ。労いつつ何食べてるか軽く聞く",
    ),
    (
        "えーっとね、昨日コンビニで新作のプリン見つけてさ",
        "なんかちょっと高かったんだけど、ま、つい買っちゃって…",
        "食べたら思った以上にカラメルが苦くてめっちゃ当たりだった",
        "新作プリン当たりだったんだ！ちょっと苦めのカラメルって大人っぽくて最高だよね。",
        "新作プリン当たりネタ。カラメルの苦さに共感しよ",
    ),
    (
        "あのー、ちょっと聞いてほしいんだけど、さっき電車乗り過ごしてさ",
        "スマホ見てたら気づかなくて、あーやばいってなって…",
        "結局二駅先から歩いて帰ってくるハメになったんだよね",
        "二駅分歩くのはだいぶ効くね！でもちょっとした散歩になったと思えばギリセーフかな。",
        "電車乗り過ごしネタ。二駅歩きを軽くねぎらおう",
    ),
    (
        "ま、最近夜ふかしが癖になっちゃっててさー",
        "早く寝ようとは思ってるんだけど、なんか動画見始めると…",
        "気づいたら毎回二時とか三時になってるんだよね",
        "深夜の動画ループはほんと罠だよね。せめて今夜はもう少し早めに切り上げられると良いね。",
        "夜ふかし動画ループネタ。共感して軽く締める",
    ),
]


def build_filler_session(persona: PersonaSeed, idx: int) -> StreamSession:
    st = PERSONA_STYLES[persona.persona_id]
    s1, inc1, comp1, rep1, th1 = FILLER_ARCS[idx % len(FILLER_ARCS)]
    s2, inc2, comp2, rep2, th2 = FILLER_ARCS[(idx + 1) % len(FILLER_ARCS)]

    turns: list[StreamTurn] = [
        StreamTurn(
            event=_v("speaking", s1),
            response=ModelAction(action="listen", thought=th1, segments=[]),
        ),
        StreamTurn(
            event=_v("incomplete", inc1),
            response=ModelAction(action="backchannel", thought="", segments=_segs(st["tag_calm"], st["bc1"])),
        ),
        StreamTurn(
            event=_v("complete", comp1),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_ok"], rep1)),
        ),
        StreamTurn(
            event=_v("incomplete", "あー、あとねー、もう一個あったんだけど…"),
            response=ModelAction(action="backchannel", thought="", segments=_segs(st["tag_calm"], st["bc2"])),
        ),
        StreamTurn(
            event=_v("speaking", s2),
            response=ModelAction(action="listen", thought=th2, segments=[]),
        ),
        StreamTurn(
            event=_v("incomplete", inc2),
            response=ModelAction(action="backchannel", thought="", segments=_segs(st["tag_calm"], st["bc3"])),
        ),
        StreamTurn(
            event=_v("complete", comp2),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_ok"], rep2)),
        ),
        StreamTurn(
            event=_v("complete", "いやー聞いてくれてありがと、ちょっとスッキリした"),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_laugh"], "いつでも聞くよ！また何かあったら話してね。")),
        ),
    ]
    return StreamSession(
        session_id=f"synth-v05-fill-{persona.persona_id[:4]}-{idx:02d}",
        persona_id=persona.persona_id,
        persona_prompt=persona.prompt,
        available_tags=list(persona.tags),
        available_tools=list(DEFAULT_TRAIN_TOOLS),
        scenario_category="think_while_listening",
        turns=turns,
    )


SHORT_BARGEINS = [
    ("あ、待って待って！", "ごめん、今宅配便のチャイム鳴ったからちょっとだけ待って！", "宅配便なら急いで出てきて！戻ったら続き話そうね。"),
    ("ちょっとストップ！", "今のメモしたいから、今の話もう一回だけ言ってくれる？", "もちろん！メモの準備できたらゆっくり言い直すね。"),
    ("あ、ごめん違う！", "今言おうとしたの昨日の話じゃなくて、明日の予定のことだった！", "明日の予定の方ね、了解！そっちで聞き直すよ。"),
]


def build_bargein_session(persona: PersonaSeed, idx: int) -> StreamSession:
    st = PERSONA_STYLES[persona.persona_id]
    b1, f1, r1 = SHORT_BARGEINS[idx % len(SHORT_BARGEINS)]
    b2, f2, r2 = SHORT_BARGEINS[(idx + 1) % len(SHORT_BARGEINS)]

    long_say1 = "それで昨日見つけた面白いカフェの話なんだけど、席が広くて電源もあって作業しやすいんだよ。"
    long_say2 = "あともう一つおすすめがあって、駅前の本屋の二階に静かなスペースができたんだって。"

    turns: list[StreamTurn] = [
        StreamTurn(
            event=_v("complete", "ねえねえ、最近作業しやすい場所どっか知らない？"),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_ok"], long_say1)),
        ),
        StreamTurn(
            event=_vp("backchannel", "うんうん", "再生中: 「それで昨日見つけた面白いカフェの話なんだけど」"),
            response=ModelAction(action="listen", thought="", segments=[]),
        ),
        StreamTurn(
            event=_vp("speaking", b1, "再生中: 「それで昨日見つけた面白いカフェの話なんだけど、席が広くて」"),
            response=ModelAction(action="yield", thought="", segments=[]),
        ),
        StreamTurn(
            event=_v("complete", f1),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_react"], f"{st['yield_back']}{r1}")),
        ),
        StreamTurn(
            event=_v("complete", "お待たせ、戻ったよ！さっきの続き教えて"),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_ok"], long_say2)),
        ),
        StreamTurn(
            event=_vp("backchannel", "へぇー", "再生中: 「あともう一つおすすめがあって」"),
            response=ModelAction(action="listen", thought="", segments=[]),
        ),
        StreamTurn(
            event=_vp("speaking", b2, "再生中: 「あともう一つおすすめがあって、駅前の本屋の二階に」"),
            response=ModelAction(action="yield", thought="", segments=[]),
        ),
        StreamTurn(
            event=_v("complete", f2),
            response=ModelAction(action="speak", thought="", segments=_segs(st["tag_calm"], r2)),
        ),
    ]
    return StreamSession(
        session_id=f"synth-v05-brg-{persona.persona_id[:4]}-{idx:02d}",
        persona_id=persona.persona_id,
        persona_prompt=persona.prompt,
        available_tags=list(persona.tags),
        available_tools=list(DEFAULT_TRAIN_TOOLS),
        scenario_category="barge_in_overlap",
        turns=turns,
    )


def main() -> int:
    sessions: list[StreamSession] = []
    for p_idx, persona in enumerate(TRAIN_PERSONAS):
        for i in range(4):
            sessions.append(build_correction_session(persona, p_idx * 4 + i))
        for i in range(3):
            sessions.append(build_filler_session(persona, p_idx * 3 + i))
        for i in range(3):
            sessions.append(build_bargein_session(persona, p_idx * 3 + i))

    errors = 0
    for s in sessions:
        errs = validate_session(s)
        if errs:
            print(f"[ERR] {s.session_id}: {errs}")
            errors += 1

    assert errors == 0, f"Validation failed on {errors} sessions"
    out = Path("data/raw/v05_weakspot_text.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s.model_dump_json() for s in sessions) + "\n", encoding="utf-8")
    print(f"OK: wrote {len(sessions)} validated v0.5 weak-spot sessions -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
