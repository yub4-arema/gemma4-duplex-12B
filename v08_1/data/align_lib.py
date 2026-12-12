"""強制アラインメント（PLAN §5-1）: pyopenjtalk の音素列＋pydomino（DwangoMediaVillage, MIT）。
台本の文 → 音素（pau 挿入）→ 16 kHz の音声に対して時刻を取る。
pyopenjtalk の G2P は読みを決めるので、台本の文字と音素の対応は 'phones' の列で持つ。"""
import pathlib, numpy as np
import pyopenjtalk, pydomino

HERE = pathlib.Path(__file__).resolve().parent
# pydomino の学習済みモデル（pydomino リポジトリの onnx_model/。MIT）。git には入れない（*.onnx は除外）
ONNX = HERE.parent / "models" / "phoneme_transition_model.onnx"


def onnx_path():
    return str(ONNX)


def phones_of(text: str) -> list[str]:
    """台本の文 → 音素列（先頭・末尾に pau）。読みは pyopenjtalk に任せる。"""
    p = pyopenjtalk.g2p(text, kana=False).split(" ")
    # 無声化した母音（U・I）は、pydomino の遷移モデルに定義のない組がある（"Transition from U to i is not defined"）。
    # 小文字（有声）にして同じ位置で整列する。音の時刻はほぼ変わらない（私の決め。2026-12-12）
    p = [x.lower() if x in ("U", "I") else x for x in p]
    return ["pau"] + [x for x in p if x != "pau"] + ["pau"]


_al = None


def aligner():
    global _al
    if _al is None:
        _al = pydomino.Aligner(onnx_path())
    return _al


def align(y16k: np.ndarray, text: str, min_frame: int = 3):
    """[(start_s, end_s, phone)]。y16k は 16 kHz・モノラルの float32。"""
    ph = phones_of(text)
    return aligner().align(y16k.astype(np.float32), " ".join(ph), min_frame), ph
