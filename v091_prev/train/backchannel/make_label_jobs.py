"""Jobs for the talks of one synthesised batch.

    python make_label_jobs.py align <data_dir>   # for `scripts/align_cache.py` (WSL)
    python make_label_jobs.py teach <data_dir>   # after the alignment: for `teacher.py` and `inner.py sample` (gpu02)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from tofu_duplex.server import DEFAULT_TALK_PROMPT  # noqa: E402

# The free form: the model reads the whole talk and writes its own reactions into it.
FREE = (
    "次は、相手が話した内容の書き起こしです。あなたはこの話の聞き手です。相手が話している間に、あなたが実際に声を出したい所にだけ、"
    "出したい言葉を〈 〉で囲んで書き込み、本文はそのまま写してください。声を出したくない所には何も入れません。"
    "何も入れずにそのまま写してもかまいません。\n\n書き起こし：\n{T}\n\n書き込み済みの全文だけを出力してください。"
)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write(path: Path, items: list[dict]) -> None:
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
    print(path.name, len(items))


def main() -> None:
    mode, data = sys.argv[1], Path(sys.argv[2])
    clips = rows(data / "clips.jsonl")
    if mode == "align":
        (data / "system.txt").write_text(DEFAULT_TALK_PROMPT, encoding="utf-8", newline="")
        wav = {c["id"]: (data / "clean" / f"{c['id']}.wav").resolve().as_posix() for c in clips}
        write(data / "align_jobs.jsonl", [{"key": i, "wav_path": f"/mnt/{w[0].lower()}{w[2:]}", "text": c["audio_text"]} for c in clips for i, w in [(c["id"], wav[c["id"]])]])
        return
    cuts = {r["key"]: r["word_cuts"] for r in rows(data / "align.jsonl") if r.get("ok")}
    talks = [c for c in clips if c["source"] == "talks" and c["id"] in cuts]
    write(data / "teach_jobs.jsonl", [
        {"id": c["id"], "system": DEFAULT_TALK_PROMPT, "text": c["audio_text"],
         "positions": [k["chars"] for k in cuts[c["id"]] if k["is_bunsetsu"] and k["chars"] < len(c["audio_text"])]} for c in talks])
    write(data / "free_jobs.jsonl", [
        {"id": c["id"] + "|A", "utt": c["id"], "wording": "A", "system": DEFAULT_TALK_PROMPT, "history": [], "question": FREE.replace("{T}", c["audio_text"]),
         "temps": [0.7] * 4 + [1.0] * 4, "max_new": int(len(c["audio_text"]) * 1.3) + 50} for c in talks])


if __name__ == "__main__":
    main()
