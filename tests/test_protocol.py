"""Unit tests for Audio-IN -> Text-OUT Duplex Protocol v2, parser, audio renderer, and training masks."""

from __future__ import annotations

from pathlib import Path
import wave

import pytest

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, EVAL_HELD_OUT_PERSONAS
from tofu_llm.data.render_audio import JAPANESE_EDGE_VOICES, _session_edge_profile, render_sessions_audio
from tofu_llm.data.synthesize import validate_replay_session, validate_session
from tofu_llm.eval.audio_cases import (
    build_asr_regression_cases,
    build_audio_eval_cases,
    score_asr_case,
    score_audio_eval_case,
    summarize_asr_results,
    summarize_audio_results,
)
from tofu_llm.eval.cases import build_eval_cases
from tofu_llm.protocol import (
    ACTION_TOKEN_IDS,
    ALL_PROTOCOL_TOKEN_IDS,
    ALL_PROTOCOL_TOKENS,
    AUDIO_PLACEHOLDER,
    CHANNEL_END,
    MODEL_THOUGHT_PREFIX,
    TOKEN_SPECS,
    TURN_END,
    StreamResponseParser,
    Tokens,
    extract_replay_audio_paths,
    extract_session_audio_paths,
    format_tool_call,
    format_tool_declaration,
    format_tool_response,
    parse_gemma4_tool_call,
    parse_model_output,
    prettify_tokens,
    render_model_body,
    render_model_turn,
    render_prompt_for_inference,
    render_replay_session,
    render_session,
    segments_from_bracket_text,
)
from tofu_llm.schema import (
    ModelAction,
    OutputSegment,
    ReplaySession,
    ReplayTurn,
    StreamEvent,
    StreamSession,
    StreamTurn,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    VoiceInput,
    parse_training_record,
)
from tofu_llm.train.train_lora import (
    PROTOCOL_TOKEN_ANCHORS,
    build_labels_and_decision_mask,
    load_sessions,
    load_training_records,
    register_protocol_tokens,
    tokenize_session_with_masks,
)


def test_token_specs_are_12_contiguous_and_unique():
    assert len(TOKEN_SPECS) == 12
    assert ALL_PROTOCOL_TOKEN_IDS == list(range(6, 18))
    assert len(set(ALL_PROTOCOL_TOKENS)) == 12
    assert ALL_PROTOCOL_TOKENS[0] == "<unused0>"
    assert ALL_PROTOCOL_TOKENS[-1] == "<unused11>"
    assert ACTION_TOKEN_IDS == [9, 12, 13, 14, 15]


def test_gemma4_tool_formatting_and_roundtrip_parsing():
    decl = ToolDeclaration(
        name="get_weather",
        description="天気取得",
        parameters={
            "type": "OBJECT",
            "properties": {"city": {"type": "STRING", "description": "都市名"}},
            "required": ["city"],
        },
    )
    decl_str = format_tool_declaration(decl)
    assert decl_str.startswith("<|tool>declaration:get_weather{")
    assert decl_str.endswith("<tool|>")
    assert '<|"|>都市名<|"|>' in decl_str

    tc = ToolCall(
        name="complex_fn",
        arguments={
            "query": "東京 天気",
            "limit": 5,
            "ratio": 0.75,
            "strict": True,
            "meta": {"tags": ["a", "b"], "flag": False, "opt": None},
        },
    )
    rendered = format_tool_call(tc)
    assert rendered.startswith("<|tool_call>call:complex_fn{")
    assert rendered.endswith("<tool_call|>")

    inner = rendered[len("<|tool_call>") : -len("<tool_call|>")]
    parsed = parse_gemma4_tool_call(inner)
    assert parsed == tc

    tr_str = format_tool_response(ToolResponse(name="get_weather", response={"temp": 16, "sky": "晴れ"}))
    assert tr_str == '<|tool_response>response:get_weather{sky:<|"|>晴れ<|"|>,temp:16}<tool_response|>'


def test_streaming_parser_speak_while_calling_char_by_char():
    action = ModelAction(
        action="speak",
        thought="",
        segments=[
            OutputSegment(kind="tag", value="motion:think"),
            OutputSegment(kind="text", value="ちょっと待ってね、今の天気見てみるよ！"),
            OutputSegment(kind="tag", value="motion:smile"),
        ],
        tool_calls=[ToolCall(name="get_weather", arguments={"city": "東京"})],
    )
    raw = render_model_turn(action)

    parser = StreamResponseParser()
    streamed_text: list[str] = []
    streamed_tags: list[str] = []
    streamed_tools: list[ToolCall] = []
    decision = None

    for ch in raw:
        for ev in parser.push(ch):
            if ev.kind == "decision":
                decision = ev.value
            elif ev.kind == "tag":
                streamed_tags.append(ev.value)
            elif ev.kind == "text":
                streamed_text.append(ev.value)
            elif ev.kind == "tool_call":
                streamed_tools.append(ev.value)
            elif ev.kind == "error":
                raise AssertionError(f"Unexpected parser error: {ev.value}")

    assert not parser.flush()
    assert parser.errors == []
    assert decision == "speak"
    assert streamed_tags == ["motion:think", "motion:smile"]
    assert "".join(streamed_text) == "ちょっと待ってね、今の天気見てみるよ！"
    assert streamed_tools == [ToolCall(name="get_weather", arguments={"city": "東京"})]
    assert parser.to_model_action() == action


def test_streaming_parser_think_while_listening_and_speculative_tool_call():
    action = ModelAction(
        action="listen",
        thought="星屑デッキブレイカーの話きた。聴きながら概要検索しとこ",
        tool_calls=[ToolCall(name="web_search", arguments={"query": "星屑デッキブレイカー"})],
    )
    # Simulate raw completion output starting AFTER MODEL_THOUGHT_PREFIX
    completion_tail = (
        f"{action.thought}\n{CHANNEL_END}{render_model_body(action)}{TURN_END}"
    )

    parser = StreamResponseParser()
    thought_chunks: list[str] = []
    for ch in completion_tail:
        for ev in parser.push(ch):
            if ev.kind == "thought":
                thought_chunks.append(ev.value)
            elif ev.kind == "text":
                raise AssertionError(f"Listen action leaked text: {ev.value!r}")
            elif ev.kind == "error":
                raise AssertionError(f"Unexpected error: {ev.value}")
    assert not parser.flush()
    assert parser.errors == []
    assert "".join(thought_chunks).strip() == action.thought
    assert parser.to_model_action() == action


def test_yield_and_backchannel_constraints():
    ok_yield, errs = parse_model_output(f"{CHANNEL_END}{Tokens.ACT_YIELD}{TURN_END}")
    assert errs == []
    assert ok_yield == ModelAction(action="yield")

    bad_yield, errs_bad = parse_model_output(f"{CHANNEL_END}{Tokens.ACT_YIELD}ちょっと待って{TURN_END}")
    assert bad_yield is not None
    assert errs_bad

    bad_bc, errs_bc = parse_model_output(
        f'{CHANNEL_END}{Tokens.ACT_BACKCHANNEL}へぇ<|tool_call>call:web_search{{query:<|"|>test<|"|>}}<tool_call|>{TURN_END}'
    )
    assert bad_bc is not None
    assert errs_bc

    ok_idle, errs_idle = parse_model_output(f"{CHANNEL_END}{Tokens.ACT_IDLE}{TURN_END}")
    assert errs_idle == []
    assert ok_idle == ModelAction(action="idle")

    bad_idle, errs_idle_bad = parse_model_output(f"{CHANNEL_END}{Tokens.ACT_IDLE}あ{TURN_END}")
    assert bad_idle is not None
    assert errs_idle_bad


def test_bracket_segment_conversion():
    segs = segments_from_bracket_text("[style:happy]こんばんは！[sfx:laugh]今日もよろしく！")
    assert segs == [
        OutputSegment(kind="tag", value="style:happy"),
        OutputSegment(kind="text", value="こんばんは！"),
        OutputSegment(kind="tag", value="sfx:laugh"),
        OutputSegment(kind="text", value="今日もよろしく！"),
    ]


def test_audio_in_vs_compacted_text_rendering_and_validation(tmp_path: Path):
    tofu = EVAL_HELD_OUT_PERSONAS[1]
    session = StreamSession(
        session_id="sess-audio-test",
        persona_id=tofu.persona_id,
        persona_prompt=tofu.prompt,
        available_tags=tofu.tags,
        available_tools=DEFAULT_TRAIN_TOOLS,
        scenario_category="think_while_listening",
        turns=[
            StreamTurn(
                event=StreamEvent(
                    voice=VoiceInput(status="speaking", speaker="ゲスト", text="昨日さ、秋葉原で")
                ),
                response=ModelAction(
                    action="listen",
                    thought="秋葉原ネタ。オチ待ち",
                ),
            ),
            StreamTurn(
                event=StreamEvent(
                    voice=VoiceInput(status="complete", speaker="ゲスト", text="ジャンクPC買ったんだ")
                ),
                response=ModelAction(
                    action="speak",
                    thought="",
                    segments=[
                        OutputSegment(kind="tag", value="motion:surprised"),
                        OutputSegment(kind="text", value="えっ、いくらだったんですか！？"),
                    ],
                ),
            ),
        ],
    )
    assert validate_session(session) == []

    updated, count = render_sessions_audio(
        sessions=[session],
        audio_dir=tmp_path / "audio",
        audio_ratio=1.0,
        backend="silence_mock",
        path_relative_to=tmp_path,
    )
    assert count == 2
    sess_audio = updated[0]
    wav_paths = extract_session_audio_paths(sess_audio, use_audio=True)
    assert len(wav_paths) == 2
    for rel in wav_paths:
        wav_file = tmp_path / rel
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2

    # Active Audio-IN vs compacted text rendering (Protocol v3: zero VOICE_* tags)
    rendered_hybrid = render_session(sess_audio, use_audio=True, audio_turn_mask=[False, True])
    assert "ゲスト: 昨日さ、秋葉原で" in rendered_hybrid
    assert AUDIO_PLACEHOLDER in rendered_hybrid
    assert "<unused0>" not in rendered_hybrid
    assert "<unused1>" not in rendered_hybrid
    assert "<|ACT_SPEAK|>" in prettify_tokens(rendered_hybrid)


def test_edge_voice_profiles_are_supported_and_deterministic():
    assert JAPANESE_EDGE_VOICES == ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"]
    profiles = {_session_edge_profile(f"sess-{i}", 42) for i in range(24)}
    assert {p[0] for p in profiles} == set(JAPANESE_EDGE_VOICES)
    assert len(profiles) > 4
    assert _session_edge_profile("sess-0", 42) == _session_edge_profile("sess-0", 42)


def test_register_protocol_tokens_guards_splitting():
    class _MockTokenizer:
        def __init__(self, atomic: bool) -> None:
            self._atomic = atomic
            self._map = {tok: tid for tid, tok in zip(ALL_PROTOCOL_TOKEN_IDS, ALL_PROTOCOL_TOKENS)}
            self.added: list[str] = []

        def add_tokens(self, toks: list[str]) -> int:
            self.added = [str(t) for t in toks]
            return len(toks)

        def convert_tokens_to_ids(self, toks: list[str]) -> list[int]:
            return [self._map[t] for t in toks]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if not self._atomic:
                return [999, 998]
            return [tid for tid, tok in zip(ALL_PROTOCOL_TOKEN_IDS, ALL_PROTOCOL_TOKENS) if tok in text]

    ok_tok = _MockTokenizer(atomic=True)
    register_protocol_tokens(ok_tok)
    assert ok_tok.added == ALL_PROTOCOL_TOKENS

    bad_tok = _MockTokenizer(atomic=False)
    with pytest.raises(ValueError, match="atomically"):
        register_protocol_tokens(bad_tok)


def test_validate_session_rejects_violations():
    tofu = EVAL_HELD_OUT_PERSONAS[1]
    bad = StreamSession(
        session_id="bad-1",
        persona_id=tofu.persona_id,
        persona_prompt=tofu.prompt,
        available_tags=tofu.tags,
        available_tools=DEFAULT_TRAIN_TOOLS,
        turns=[
            StreamTurn(
                event=StreamEvent(voice=VoiceInput(status="speaking", text="あ")),
                response=ModelAction(action="yield", thought="考え中"),
            ),
            StreamTurn(
                event=StreamEvent(voice=VoiceInput(status="complete", text="テスト")),
                response=ModelAction(
                    action="speak",
                    segments=[
                        OutputSegment(kind="tag", value="unknown:tag"),
                        OutputSegment(kind="text", value="はーい"),
                    ],
                    tool_calls=[ToolCall(name="undeclared_tool", arguments={})],
                ),
            ),
        ],
    )
    errs = validate_session(bad)
    assert len(errs) >= 3


def test_build_labels_and_decision_mask_with_expanded_audio_tokens():
    # Simulated token IDs where `<|audio|>` expands into multiple audio embedding tokens [900, 901, 902, 903]
    prefix_ids = [105, 500, 107, 100, 501, 107]  # <|turn>model\n<|channel>thought\n
    channel_end_id = 101
    turn_end_id = 106

    # Turn 1: user audio [6, 900..903, 106] -> model listen with thought [800, 107, 101, 14, 106, 107]
    # Turn 2: user audio [7, 904..906, 106] -> model speak zero thought [101, 12, 810, 811, 106, 107]
    input_ids = (
        [2, 105, 999, 106, 107]  # system
        + [105, 6, 900, 901, 902, 903, 106, 107]  # user audio 1
        + prefix_ids
        + [800, 107, channel_end_id, 14, turn_end_id]  # model 1: thought=800, ACT_LISTEN=14
        + [107]
        + [105, 7, 904, 905, 906, 106, 107]  # user audio 2
        + prefix_ids
        + [channel_end_id, 12, 810, 811, turn_end_id]  # model 2: zero thought, ACT_SPEAK=12
        + [107]
    )

    labels, dec_mask = build_labels_and_decision_mask(
        input_ids=input_ids,
        turn_start_prefix_ids=prefix_ids,
        channel_end_id=channel_end_id,
        turn_end_id=turn_end_id,
        action_token_ids=set(ACTION_TOKEN_IDS),
    )

    # All non-model tokens (system, expanded audio, prefix, trailing \n) must be -100
    assert labels[:19] == [-100] * 19
    assert dec_mask.count(1) == 2

    dec_positions = [idx for idx, v in enumerate(dec_mask) if v == 1]
    assert [input_ids[p] for p in dec_positions] == [14, 12]
    assert all(labels[p] == input_ids[p] for p in dec_positions)

    # Empty prefix guard + trailing incomplete turn (truncated before <turn|>)
    with pytest.raises(ValueError):
        build_labels_and_decision_mask([1, 2], [], channel_end_id, turn_end_id, {12})

    trunc_ids = prefix_ids + [channel_end_id, 13, 820]
    t_labels, t_dec = build_labels_and_decision_mask(
        trunc_ids, prefix_ids, channel_end_id, turn_end_id, set(ACTION_TOKEN_IDS)
    )
    assert t_labels[len(prefix_ids) :] == [channel_end_id, 13, 820]
    assert t_dec == [0] * len(prefix_ids) + [0, 1, 0]


def test_eval_cases_render_cleanly():
    cases = build_eval_cases()
    assert len(cases) == 12
    for case in cases:
        prompt = render_prompt_for_inference(
            persona_prompt=case.persona.prompt,
            available_tags=case.persona.tags,
            history=case.history,
            next_event=case.event,
            available_tools=case.available_tools,
            include_bos=False,
            use_audio=False,
        )
        assert prompt.startswith("<|turn>system\n<|think|>\n")
        assert "<|tool>declaration:" in prompt
        assert prompt.endswith(MODEL_THOUGHT_PREFIX)


def test_tokenize_session_with_masks_compacts_oldest_audio_before_slicing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import tofu_llm.train.train_lora as train_lora_mod

    tofu = EVAL_HELD_OUT_PERSONAS[1]
    session = StreamSession(
        session_id="sess-compact-test",
        persona_id=tofu.persona_id,
        persona_prompt=tofu.prompt,
        available_tags=tofu.tags,
        available_tools=DEFAULT_TRAIN_TOOLS,
        turns=[
            StreamTurn(
                event=StreamEvent(voice=VoiceInput(status="speaking", speaker="ゲスト", text="最初の発話")),
                response=ModelAction(action="listen", thought="メモ1"),
            ),
            StreamTurn(
                event=StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="次の発話")),
                response=ModelAction(
                    action="speak",
                    segments=[OutputSegment(kind="text", value="了解！")],
                ),
            ),
        ],
    )
    rendered_audio, _ = render_sessions_audio(
        sessions=[session],
        audio_dir=tmp_path / "audio",
        audio_ratio=1.0,
        backend="silence_mock",
        path_relative_to=tmp_path,
    )
    sess_audio = rendered_audio[0]
    loaded_paths: list[str] = []

    def _fake_load(p: Path) -> list[float]:
        assert p.exists()
        loaded_paths.append(p.name)
        return [0.0] * 1600

    monkeypatch.setattr(train_lora_mod, "load_wav_16k_float32", _fake_load)

    class _MockTok:
        def __init__(self) -> None:
            self._special = {
                CHANNEL_END: 101,
                TURN_END: 106,
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == MODEL_THOUGHT_PREFIX:
                return [105, 500, 107, 100, 501, 107]
            return list(range(1000, 1000 + max(10, len(text) // 4)))

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._special[tok]

    class _MockProcessor:
        def __init__(self) -> None:
            self.tokenizer = _MockTok()
            self.calls: list[int] = []

        def __call__(self, text: str, audio: list | None = None, sampling_rate: int = 16000, return_tensors=None):
            n_aud = len(audio or [])
            self.calls.append(n_aud)
            # 2 audio chunks exceed max_length=120; compacting oldest down to 1 chunk fits cleanly.
            total_len = 150 if n_aud >= 2 else 95
            return {
                "input_ids": [[2] + [900] * (total_len - 1)],
                "mm_token_type_ids": [[0] + [1] * (total_len - 1)],
                "input_features": [[[0.1, 0.2]] * n_aud],
                "input_features_mask": [[[True, True]] * n_aud],
                "audio_extra_flag": [[1] * n_aud],
            }

    proc = _MockProcessor()
    sample = tokenize_session_with_masks(
        processor=proc,
        session=sess_audio,
        max_length=120,
        use_audio=True,
        audio_root=tmp_path,
    )
    assert proc.calls == [2, 1]
    assert loaded_paths == ["turn_000.wav", "turn_001.wav", "turn_001.wav"]
    assert len(sample["input_ids"]) == 95
    assert len(sample["input_features"][0]) == 1
    assert "audio_extra_flag" in sample


def test_protocol_token_anchors_cover_all_12_ids_distinctly():
    assert sorted(PROTOCOL_TOKEN_ANCHORS.keys()) == ALL_PROTOCOL_TOKEN_IDS
    phrases = list(PROTOCOL_TOKEN_ANCHORS.values())
    assert len(phrases) == 12
    assert len(set(phrases)) == 12
    assert all(isinstance(p, str) and p.strip() for p in phrases)


def test_audio_eval_and_asr_cases_have_no_transcript_leak_and_score_cleanly():
    project_root = Path(__file__).resolve().parents[1]
    audio_cases = build_audio_eval_cases(project_root)
    asr_cases = build_asr_regression_cases(project_root)

    assert len(audio_cases) == 7
    assert len(asr_cases) == 2

    for case in audio_cases:
        prompt = case.render_prompt(include_bos=True)
        assert AUDIO_PLACEHOLDER in prompt
        assert "明日の東京の天気" not in prompt
        assert "歯医者" not in prompt
        assert "自転車" not in prompt
        assert "栞" not in prompt

    weather_case = next(c for c in audio_cases if c.case_id == "audio_oneshot_weather_tool")
    ok_action = ModelAction(
        action="speak",
        thought="東京の天気",
        segments=[
            OutputSegment(kind="tag", value="motion:think"),
            OutputSegment(kind="text", value="ご学友、すぐ調べますね。"),
        ],
        tool_calls=[ToolCall(name="get_weather", arguments={"city": "東京"})],
    )
    ok_res = score_audio_eval_case(weather_case, ok_action, [], "raw", 100.0)
    assert ok_res["passed"] is True

    bad_action = ModelAction(
        action="speak",
        segments=[OutputSegment(kind="text", value="先輩、ポテチ食べましたか？")],
    )
    bad_res = score_audio_eval_case(weather_case, bad_action, [], "raw", 100.0)
    assert bad_res["passed"] is False
    assert bad_res["tool_ok"] is False
    assert bad_res["comprehension_ok"] is False

    asr_summary = summarize_asr_results(
        [score_asr_case(asr_cases[0], "あのね、今日雨だったじゃん。で、自転車で帰ってきたんだけど。", 50.0)]
    )
    assert asr_summary["pass_rate"] == 1.0

    audio_summary = summarize_audio_results([ok_res, bad_res])
    assert audio_summary["full_pass"] == 0.5


def test_replay_session_render_validation_and_training_mask(tmp_path: Path, monkeypatch):
    from tofu_llm.data.render_audio import make_silence_wav_16k
    import tofu_llm.train.train_lora as train_lora_mod

    wav_rel = "audio/reazon_sample.wav"
    wav_abs = tmp_path / wav_rel
    wav_abs.parent.mkdir(parents=True, exist_ok=True)
    wav_abs.write_bytes(make_silence_wav_16k(0.6))

    rep = ReplaySession(
        session_id="rep-01",
        task_type="asr",
        system_prompt="正確な日本語書き起こしのみ返してください。",
        turns=[
            ReplayTurn(
                user_text="この音声を一字一句そのまま文字起こししてください。",
                audio_path=wav_rel,
                assistant_text="明日の天気は晴れです。",
            )
        ],
    )
    assert validate_replay_session(rep) == []

    bad_rep = ReplaySession(
        session_id="rep-bad",
        task_type="asr",
        turns=[
            ReplayTurn(
                user_text="書き起こし",
                audio_path=wav_rel,
                assistant_text="<unused6><unused10>明日の天気",
            )
        ],
    )
    assert validate_replay_session(bad_rep)

    rendered_with_sys = render_replay_session(rep, include_bos=True, use_audio=True)
    assert "<unused" not in rendered_with_sys
    assert "<|think|>" not in rendered_with_sys
    assert f"この音声を一字一句そのまま文字起こししてください。\n{AUDIO_PLACEHOLDER}" in rendered_with_sys
    assert "<|turn>system\n正確な日本語書き起こしのみ返してください。<turn|>" in rendered_with_sys
    assert extract_replay_audio_paths(rep, use_audio=True) == [wav_rel]
    assert extract_replay_audio_paths(rep, use_audio=False) == []

    rep_nosys = rep.model_copy(update={"system_prompt": None})
    rendered_nosys = render_replay_session(rep_nosys, include_bos=True, use_audio=False)
    assert "<|turn>system" not in rendered_nosys
    assert AUDIO_PLACEHOLDER not in rendered_nosys

    duplex = StreamSession(
        session_id="dup-01",
        persona_id="chill_midnight_friend",
        persona_prompt="テスト",
        turns=[
            StreamTurn(
                event=StreamEvent(voice=VoiceInput(status="complete", text="やあ")),
                response=ModelAction(
                    action="speak",
                    segments=[OutputSegment(kind="text", value="こんにちは。")],
                ),
            )
        ],
    )
    mixed_jsonl = tmp_path / "mixed.jsonl"
    mixed_jsonl.write_text(duplex.model_dump_json() + "\n" + rep.model_dump_json() + "\n", encoding="utf-8")

    parsed_dup = parse_training_record(duplex.model_dump_json())
    parsed_rep = parse_training_record(rep.model_dump_json())
    assert isinstance(parsed_dup, StreamSession)
    assert isinstance(parsed_rep, ReplaySession)
    assert [s.session_id for s in load_sessions(mixed_jsonl)] == ["dup-01"]
    assert [r.session_id for r in load_training_records(mixed_jsonl)] == ["dup-01", "rep-01"]

    monkeypatch.setattr(train_lora_mod, "load_wav_16k_float32", lambda p: [0.0] * 1600)

    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == MODEL_THOUGHT_PREFIX:
                return [105, 500, 107, 100, 501, 107]
            return [2001, 2002]

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {CHANNEL_END: 101, TURN_END: 106}[tok]

    class _MockProc:
        def __init__(self) -> None:
            self.tokenizer = _MockTok()

        def __call__(self, text: str, audio=None, sampling_rate: int = 16000, return_tensors=None):
            # Prefix (6 tokens) + <channel|> (101) + assistant text (3001, 3002) + <turn|> (106)
            ids = [2, 900, 901, 105, 500, 107, 100, 501, 107, 101, 3001, 3002, 106]
            return {"input_ids": [ids], "mm_token_type_ids": [[0] * len(ids)]}

    sample = tokenize_session_with_masks(
        processor=_MockProc(),
        session=rep,
        max_length=128,
        use_audio=True,
        audio_root=tmp_path,
    )
    assert sample["labels"][:9] == [-100] * 9
    assert sample["labels"][9:] == [101, 3001, 3002, 106]
    assert all(m == 0 for m in sample["decision_mask"])

