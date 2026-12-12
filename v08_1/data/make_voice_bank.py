"""【使わない・2026-12-12 決定】声の指定（説明文）から参照を作る方法は、オーナーの決定でゼロショット扱いになり禁止。
PLAN は SI の声だけを使う。このファイルは以前の（MF）版の記録として残す。

話者の声（参照音声 → voice GGUF）を作る（PHASE2 #1・PLAN §4.3）。

実在の人の声は使わない。Irodori-TTS v5 MF（MIT、モデルの metadata に MIT と出る）に
声の指定（instructions = 話者の説明文）と seed を与えて、参照の合成音を 1 本ずつ作り、
`speech voice` で voice GGUF にする。作り方（文・説明文・seed・コマンド）は voice_bank.json に残す。

- ユーザー側: v08/configs/speaker_pool_v08.yaml の spk_tr_001〜048（学習）と spk_ev_001〜016（評価）
- AI 側: ai_tofu_v5（既存の自前の Tofu の voice）、ai_tr_001〜008（学習）、ai_ev_001〜004（評価）
  AI 側の説明文はここで決める（私の決め）。

出力: v08_1/work/voices/（gitignore 対象: *.wav, *.gguf）、data/voice_bank.json（git に入れる）。
"""
from __future__ import annotations

import hashlib, json, pathlib, re, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
V08_1 = HERE.parent
WORK = V08_1 / "work" / "voices"
TOFU_VOICE = pathlib.Path("/mnt/c/Users/tsuch/dev/tofu/voice/tofu-v5.voice.gguf")
POOL_YAML = V08_1.parent / "v08" / "configs" / "speaker_pool_v08.yaml"
REF_TEXT = "はい、よろしくお願いします。今日はいい天気ですね。"  # 参照の合成文（全話者で同じ）

AI_SPEAKERS = [  # (id, split, seed, 説明文)
    ("ai_tr_001", "train", 30001, "落ち着いた女性の声、やわらかく丁寧な話し方"),
    ("ai_tr_002", "train", 30002, "明るく親しみやすい若い女性の声、自然な会話調"),
    ("ai_tr_003", "train", 30003, "低めの穏やかな男性の声、ゆっくり丁寧"),
    ("ai_tr_004", "train", 30004, "はきはきした中性的な声、聞き取りやすい"),
    ("ai_tr_005", "train", 30005, "落ち着いた大人の女性の声、少し低め"),
    ("ai_tr_006", "train", 30006, "やさしい男性の声、テンポはゆったり"),
    ("ai_tr_007", "train", 30007, "明るい少し高めの女性の声、軽快"),
    ("ai_tr_008", "train", 30008, "落ち着いた中低音の男性の声、はっきり話す"),
    ("ai_ev_001", "eval", 40001, "穏やかな若い男性の声、丁寧語で話す"),
    ("ai_ev_002", "eval", 40002, "元気な女性の声、柔らかい口調"),
    ("ai_ev_003", "eval", 40003, "落ち着いた中年の女性の声、ゆっくり"),
    ("ai_ev_004", "eval", 40004, "やや低めの男性の声、明瞭に話す"),
]


def user_speakers():
    out = []
    pat = re.compile(r'speaker_id: "(spk_(?:tr|ev)_\d+)", split: "(\w+)".*?speaker_seed: (\d+).*?voice_caption: "([^"]+)"')
    for line in POOL_YAML.read_text(encoding="utf-8").splitlines():
        m = pat.search(line)
        if m:
            out.append(dict(speaker_id=m[1], split=m[2], seed=int(m[3]), caption=m[4], role="user"))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    raise SystemExit("make_voice_bank.py は 2026-12-12 の決定で使わない（ゼロショット扱い）。")
    from tts_worker import TTSWorker, write_wav48, SPEECH, MODEL
    WORK.mkdir(parents=True, exist_ok=True)
    spk = user_speakers()
    for sid, split, seed, cap in AI_SPEAKERS:
        spk.append(dict(speaker_id=sid, split=split, seed=seed, caption=cap, role="ai"))
    assert len(spk) == 64 + 12, len(spk)
    # 1) 参照の合成音（声の指定なし・説明文と seed だけ）
    w = TTSWorker(voices={}, device="gpu")
    for s in spk:
        ref = WORK / f"ref_{s['speaker_id']}.wav"
        if not ref.exists():
            x = w.synth(REF_TEXT, voice="none", seed=s["seed"], instructions=s["caption"])
            write_wav48(ref, x)
        s["ref_wav"] = str(ref.relative_to(V08_1))
    w.close()
    # 2) 参照から voice GGUF
    for s in spk:
        ref = V08_1 / s["ref_wav"]
        gguf = WORK / f"{s['speaker_id']}.voice.gguf"
        if not gguf.exists():
            # speech.exe は WSL の絶対パス（/mnt/c/...）を読めないので、v08_1 から相対パスで渡す
            subprocess.run([SPEECH, "voice", MODEL, str(ref.relative_to(V08_1)), str(gguf.relative_to(V08_1))],
                           check=True, cwd=V08_1, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s["voice_gguf"] = str(gguf.relative_to(V08_1))
        s["voice_sha256"] = sha256(gguf)
        s["ref_sha256"] = sha256(ref)
    # 3) AI の Tofu（既存の自前の voice）
    spk.append(dict(speaker_id="ai_tofu_v5", split="train", seed=None,
                    caption="（既存の Tofu の voice。参照音声は自前）", role="ai",
                    ref_wav=None, voice_gguf=str(TOFU_VOICE), voice_sha256=sha256(TOFU_VOICE), ref_sha256=None))
    bank = dict(
        model=MODEL, model_license="MIT（speech の model metadata。Aratako/Irodori-TTS-v5-Small-MF。上流の LICENSE は未照合）",
        speech_version="0.17.0", ref_text=REF_TEXT,
        method="instructions（説明文）と seed を指定して v5 MF で参照音声を合成し、speech voice で voice GGUF にする",
        commands=[f"speech worker {MODEL} --voice none（instructions=説明文, seed=seed, text=ref_text）",
                  f"speech voice {MODEL} REF.wav VOICE.voice.gguf"],
        speakers=spk,
    )
    (HERE / "voice_bank.json").write_text(json.dumps(bank, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"voices: {len(spk)} (user {sum(s['role']=='user' for s in spk)}, ai {sum(s['role']=='ai' for s in spk)})")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
