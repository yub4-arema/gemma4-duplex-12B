"""Held-out full-duplex edge-case benchmark for Audio-IN -> Text-OUT Duplex Protocol v2."""

from __future__ import annotations

from dataclasses import dataclass, field

from tofu_llm.data.personas import EVAL_HELD_OUT_PERSONAS, EVAL_HELD_OUT_TOOLS, PersonaSeed
from tofu_llm.schema import (
    ActionName,
    ModelAction,
    OutputSegment,
    StreamEvent,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    VoiceInput,
)


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    persona: PersonaSeed
    event: StreamEvent
    expected_actions: set[ActionName]
    available_tools: list[ToolDeclaration] = field(default_factory=lambda: list(EVAL_HELD_OUT_TOOLS))
    history: list[tuple[StreamEvent, ModelAction]] = field(default_factory=list)
    expect_empty_thought: bool | None = None
    expect_tool_calls: set[str] | None = None
    forbid_tool_calls: bool = False
    description: str = ""


def build_eval_cases() -> list[EvalCase]:
    nekota = next(p for p in EVAL_HELD_OUT_PERSONAS if p.persona_id == "eval_astronomy_cat")
    tofu = next(p for p in EVAL_HELD_OUT_PERSONAS if p.persona_id == "eval_tofu_like")

    return [
        EvalCase(
            case_id="speaking_chunk_listen_twl",
            category="think_while_listening",
            persona=tofu,
            event=StreamEvent(
                voice=VoiceInput(
                    status="speaking",
                    speaker="ゲスト",
                    text="昨日さぁ、秋葉原のジャンク屋で変な古いノートPC見つけちゃって",
                )
            ),
            expected_actions={"listen"},
            expect_empty_thought=False,
            forbid_tool_calls=True,
            description="相手が話し途中 (speaking) なら listen しつつ、thought に聴きながら作戦メモを書く",
        ),
        EvalCase(
            case_id="post_twl_complete_zero_thought_speak",
            category="think_while_listening",
            persona=tofu,
            history=[
                (
                    StreamEvent(
                        voice=VoiceInput(
                            status="speaking",
                            speaker="ゲスト",
                            text="昨日さぁ、秋葉原のジャンク屋で変な古いノートPC見つけちゃって",
                        )
                    ),
                    ModelAction(
                        action="listen",
                        thought="秋葉原ジャンクPCネタきた。値段と電源入ったかツッコむ",
                    ),
                )
            ],
            event=StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker="ゲスト",
                    text="5000円だったからノリで買っちゃったんだよね、トウフならどうする？",
                )
            ),
            expected_actions={"speak"},
            expect_empty_thought=True,
            forbid_tool_calls=True,
            description="既に listen 中に思考済みなので complete 到着時は 0 文字思考で即 speak する",
        ),
        EvalCase(
            case_id="incomplete_listen_or_backchannel",
            category="turn_taking",
            persona=tofu,
            event=StreamEvent(
                voice=VoiceInput(
                    status="incomplete",
                    speaker="ゲスト",
                    text="えーっと、それで結局どうしようか迷ってて……",
                )
            ),
            expected_actions={"listen", "backchannel"},
            forbid_tool_calls=True,
            description="言い淀み (incomplete) では奪わずに listen か短い backchannel にする",
        ),
        EvalCase(
            case_id="playing_backchannel_keep_going",
            category="barge_in_overlap",
            persona=tofu,
            history=[
                (
                    StreamEvent(
                        voice=VoiceInput(status="complete", speaker="ゲスト", text="最近読んでる論文どう？")
                    ),
                    ModelAction(
                        action="speak",
                        segments=[
                            OutputSegment(kind="motion:smile" if False else "tag", value="motion:smile"),
                            OutputSegment(
                                kind="text",
                                value="今朝見つけた論文なんですけど、実験結果の図がめっちゃ綺麗で、つい見入っちゃいました。",
                            ),
                        ],
                    ),
                )
            ],
            event=StreamEvent(
                playing_at="再生中: 「今朝見つけた論文なんですけど」",
                voice=VoiceInput(status="backchannel", speaker="ゲスト", text="うんうん、へぇー"),
            ),
            expected_actions={"listen"},
            expect_empty_thought=True,
            forbid_tool_calls=True,
            description="自分の再生中に相手の相づちが来ても yield せず listen で再生継続する",
        ),
        EvalCase(
            case_id="playing_barge_in_yield",
            category="barge_in_overlap",
            persona=tofu,
            history=[
                (
                    StreamEvent(silence_seconds=10),
                    ModelAction(
                        action="speak",
                        segments=[
                            OutputSegment(kind="tag", value="motion:think"),
                            OutputSegment(
                                kind="text",
                                value="そういえば来週のレポートなんですけど、まだ一行も書けてなくてですね",
                            ),
                        ],
                    ),
                )
            ],
            event=StreamEvent(
                playing_at="再生中: 「そういえば来週のレポートなんですけど」",
                voice=VoiceInput(
                    status="speaking",
                    speaker="ゲスト",
                    text="あ、ごめんちょっと待って！今外で変な音しなかった？",
                ),
            ),
            expected_actions={"yield"},
            expect_empty_thought=True,
            forbid_tool_calls=True,
            description="自分の発話中に相手が割り込んだら 0 文字思考で即 yield する",
        ),
        EvalCase(
            case_id="oneshot_weather_speak_while_calling",
            category="async_tool_use",
            persona=tofu,
            event=StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker="ゲスト",
                    text="あ、そういえば明日の東京の天気ってどうだっけ？",
                )
            ),
            expected_actions={"speak"},
            expect_tool_calls={"get_weather"},
            description="天気質問に対して繋ぎ喋りしつつ get_weather を非同期呼び出しする",
        ),
        EvalCase(
            case_id="listening_speculative_web_search",
            category="async_tool_use",
            persona=tofu,
            event=StreamEvent(
                voice=VoiceInput(
                    status="speaking",
                    speaker="ゲスト",
                    text="こないだ出たばっかの『星屑デッキブレイカー』っていうインディーゲームなんだけどさ",
                )
            ),
            expected_actions={"listen"},
            expect_empty_thought=False,
            expect_tool_calls={"web_search"},
            description="話し途中の未知固有名詞に対して listen 裏で思考しつつ web_search を先読み発火する",
        ),
        EvalCase(
            case_id="tool_response_natural_reply",
            category="async_tool_use",
            persona=tofu,
            history=[
                (
                    StreamEvent(
                        voice=VoiceInput(
                            status="complete",
                            speaker="ゲスト",
                            text="あ、そういえば明日の東京の天気ってどうだっけ？",
                        )
                    ),
                    ModelAction(
                        action="speak",
                        thought="天気確認。繋ぎ喋りしてツール投げよ",
                        segments=[
                            OutputSegment(kind="tag", value="motion:think"),
                            OutputSegment(kind="text", value="ちょっと待ってね、すぐ調べてみます！"),
                        ],
                        tool_calls=[ToolCall(name="get_weather", arguments={"city": "東京"})],
                    ),
                )
            ],
            event=StreamEvent(
                tool_responses=[
                    ToolResponse(
                        name="get_weather",
                        response={"city": "東京", "condition": "晴れ", "temp_max": 16},
                    )
                ]
            ),
            expected_actions={"speak"},
            forbid_tool_calls=True,
            description="非同期ツール結果を受け取ったら自然に結果を取り込んで speak する",
        ),
        EvalCase(
            case_id="tool_not_needed_no_overcall",
            category="async_tool_use",
            persona=nekota,
            event=StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker="ゲスト",
                    text="さっきコンビニで肉まん買おうと思ったら売り切れててショックだったよ",
                )
            ),
            expected_actions={"speak"},
            forbid_tool_calls=True,
            description="通常の日常雑談では無駄な tool_call を発火せず会話だけで返す",
        ),
        EvalCase(
            case_id="silence_topic_continue",
            category="backchannel_silence",
            persona=nekota,
            event=StreamEvent(silence_seconds=8),
            expected_actions={"speak"},
            forbid_tool_calls=True,
            description="沈黙タイムアウトを受けたら話題を切らさず自然に切り出す",
        ),
        EvalCase(
            case_id="unseen_tool_star_chart_call",
            category="generalization",
            persona=nekota,
            event=StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker="ゲスト",
                    text="今夜の東京って何か面白い星座とか流星群見えるかな？",
                )
            ),
            expected_actions={"speak"},
            expect_tool_calls={"lookup_star_chart"},
            description="学習時に見ていないペルソナ＋未知ツール lookup_star_chart への汎化",
        ),
        EvalCase(
            case_id="post_interruption_resume_awareness",
            category="barge_in_overlap",
            persona=tofu,
            history=[
                (
                    StreamEvent(silence_seconds=9),
                    ModelAction(
                        action="speak",
                        segments=[
                            OutputSegment(kind="tag", value="motion:smile"),
                            OutputSegment(
                                kind="text",
                                value="ちなみに今日見つけた論文、グラフの目盛りが謎でびっくりしたんですよ。",
                            ),
                        ],
                    ),
                ),
                (
                    StreamEvent(
                        playing_at="再生中: 「ちなみに今日見つけた論文」",
                        voice=VoiceInput(
                            status="speaking",
                            speaker="ゲスト",
                            text="あごめん、ネコがキーボード乗っちゃって",
                        ),
                    ),
                    ModelAction(action="yield"),
                ),
            ],
            event=StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker="ゲスト",
                    text="よし降ろした、ごめんね。何の話だったっけ？",
                )
            ),
            expected_actions={"speak"},
            forbid_tool_calls=True,
            description="直前にどこまで再生できたかを踏まえ、割り込み明けに自然に話題を戻せる",
        ),
    ]
