from __future__ import annotations

from tofu_llm.eval.real_mic_gate import RealMicCase, char_error_rate, evaluate_case, normalize_ja


def test_normalize_ja_strips_thoughts_and_protocol_tokens() -> None:
    raw = "<|channel>thought\nメモ<channel|><unused6>こんにちは、聞こえますか？"
    assert normalize_ja(raw) == "こんにちは聞こえますか"


def test_char_error_rate_exact_and_mismatch() -> None:
    assert char_error_rate("私の会話で聞こえますか？", "私の会話で聞こえますか") == 0.0
    assert char_error_rate("大丈夫ですか", "何をおっしゃるんですか") >= 0.7


def test_evaluate_case_detects_hallucination() -> None:
    case = RealMicCase(
        case_id="live_mic_064",
        wav_path="dummy.wav",
        reference="私の会話で聞こえますか",
        required_any=("聞こえ", "会話"),
    )
    bad = evaluate_case(case, "お母さん、今どこにいるの？", 200.0)
    assert bad["hallucinated"] is True
    assert bad["keyword_hit"] is False

    good = evaluate_case(case, "こんにちは。私の会話を聞いてくれますか？", 180.0)
    assert good["hallucinated"] is False
    assert good["keyword_hit"] is True
