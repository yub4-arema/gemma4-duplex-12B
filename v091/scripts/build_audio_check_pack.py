"""Build a listenable ~109-clip audio check pack under `v09/work/audio_check_pack/` from existing WAV assets.

Reads only existing read-only audio/script assets (`scripts_v11.jsonl`, `work/tts/`, `common_voice_ja/`),
runs WSL `align_cache.py` for forced-aligned cuts, renders 16 kHz float32 + PCM16 audition WAVs via
`tofu_duplex.audio_dsp`, writes `manifest.jsonl` + `summary.md` + minimal `review.html`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_SRC = REPO_ROOT / "v09" / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402

SCRIPTS_PATH = REPO_ROOT / "v08_1" / "data" / "scripts_v11.jsonl"
TTS_INDEX_PATH = REPO_ROOT / "v08_1" / "work" / "tts" / "index.json"
CV_TRAIN_PATH = REPO_ROOT / "v08" / "data" / "common_voice_ja" / "common_voice_ja_train.jsonl"
OUT_ROOT = REPO_ROOT / "v09" / "work" / "audio_check_pack"
WSL_PYTHON = "/mnt/c/Users/tsuch/dev/tofu/tofu-llm/v08_1/.venv/bin/python"
WSL_ALIGN_SCRIPT = "/mnt/c/Users/tsuch/dev/tofu/tofu-llm/v09/scripts/align_cache.py"


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _load_tts_vt_map() -> dict[tuple[str, str], dict]:
    raw = json.loads(TTS_INDEX_PATH.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict] = {}
    for key, val in raw.items():
        wav = REPO_ROOT / "v08_1" / val["file"]
        if wav.exists():
            out[(val["voice"], val["text"])] = {**val, "key": key, "abs_wav": wav}
    return out


def _load_scripts() -> list[dict]:
    return [
        json.loads(line)
        for line in SCRIPTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_cv_train() -> list[dict]:
    rows = []
    for line in CV_TRAIN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("acoustic_profile") != "headset_clean":
            continue
        md = r.get("metadata") or {}
        if int(md.get("up_votes", 0)) < 2 or int(md.get("down_votes", 0)) != 0:
            continue
        for t in r.get("turns", []):
            if t.get("action") == "ACT_SPEAK" and t.get("audio_path"):
                txt = t.get("user_text") or ""
                dur = float((t.get("measured_audio_stats") or {}).get("duration_s") or 0.0)
                cps = (len(txt) / dur) if dur > 0 else 99.0
                if not (1.4 <= dur <= 5.0 and 3.5 <= cps <= 7.8):
                    continue
                cand = REPO_ROOT / Path(t["audio_path"].replace("\\", "/"))
                if cand.exists():
                    rows.append(
                        {
                            "speaker": r["speaker_id"],
                            "wav": cand,
                            "text": txt,
                            "id": r["session_id"],
                        }
                    )
                    break
    return rows


def _pick_active_mid_cut(full_sp: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Slice inside active voiced speech between 32% and 74% so pause_ms=0 never lands in an internal comma gap."""
    hop = max(1, int(round(dsp.SAMPLE_RATE * 0.01)))
    n_fr = full_sp.size // hop
    if n_fr < 40:
        frac = float(rng.uniform(0.40, 0.70))
        cut = max(int(0.35 * dsp.SAMPLE_RATE), int(round(full_sp.size * frac)))
        return full_sp[:cut], frac
    fr = np.sqrt(np.mean(full_sp[: n_fr * hop].reshape(n_fr, hop).astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(fr, 95))
    thresh = ref * (10.0 ** (-10.0 / 20.0))
    lo = max(35, int(n_fr * 0.32))
    hi = min(n_fr - 8, int(n_fr * 0.74))
    active_cands = [
        idx
        for idx in range(lo, max(lo + 1, hi))
        if fr[idx] >= thresh and fr[idx - 1] >= thresh and fr[idx - 2] >= thresh
    ]
    if active_cands:
        chosen_fr = int(active_cands[int(rng.integers(0, len(active_cands)))])
        jitter = int(rng.integers(0, hop))
        cut = min(full_sp.size, chosen_fr * hop + jitter)
        return full_sp[:cut], cut / float(full_sp.size)
    frac = float(rng.uniform(0.40, 0.70))
    cut = max(int(0.35 * dsp.SAMPLE_RATE), int(round(full_sp.size * frac)))
    return full_sp[:cut], frac


def _run_wsl_align(jobs: list[dict], jobs_path: Path, out_path: Path) -> dict[str, dict]:
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    jobs_path.write_text(
        "\n".join(json.dumps(j, ensure_ascii=False) for j in jobs) + "\n",
        encoding="utf-8",
    )
    cmd = [
        "wsl",
        "-d",
        "Ubuntu-26.04",
        "--",
        WSL_PYTHON,
        WSL_ALIGN_SCRIPT,
        "--jobs",
        _win_to_wsl(jobs_path),
        "--out",
        _win_to_wsl(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL align_cache failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    results: dict[str, dict] = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            results[r["key"]] = r
    return results


def _slice_aligned(y16: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    a_ac, _ = dsp.find_speech_bounds(y16, frame_ms=10.0, rel_db=-35.0)
    a_al = max(0, int(round((start_s - 0.015) * dsp.SAMPLE_RATE))) if start_s > 0.015 else a_ac
    a = min(a_al, a_ac) if start_s > 0.0 else a_ac
    b = max(a + int(0.08 * dsp.SAMPLE_RATE), int(round(end_s * dsp.SAMPLE_RATE)))
    sliced = y16[a : min(y16.size, b)].astype(np.float32)
    # Strip pure TTS silence/breath (<-26dB) stretched into aligned boundaries while keeping speech intact.
    return dsp.trim_to_speech(sliced, margin_ms=15.0, rel_db=-26.0)


def _trim_cv_noisy_edges(wav: np.ndarray, margin_ms: float = 35.0) -> np.ndarray:
    """Trim pre-baked room-tone lead/tail on v08 Common Voice WAVs above noise floor."""
    hop = max(1, int(round(dsp.SAMPLE_RATE * 0.01)))
    n_fr = wav.size // hop
    if n_fr < 10:
        return wav.astype(np.float32)
    fr = np.sqrt(np.mean(wav[: n_fr * hop].reshape(n_fr, hop).astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(fr, 95))
    noise_floor = float(np.percentile(fr, 10))
    thresh = max(ref * (10.0 ** (-28.0 / 20.0)), noise_floor * 1.8)
    act = np.where(fr >= thresh)[0]
    if act.size == 0:
        return wav.astype(np.float32)
    m = int(round(dsp.SAMPLE_RATE * margin_ms / 1000.0))
    s = max(0, int(act[0] * hop) - m)
    e = min(wav.size, int((act[-1] + 1) * hop) + m)
    return wav[s:e].astype(np.float32)


def _pick_yield_cut(al: dict, full_text: str, require_complete: bool = False) -> dict | None:
    if not al.get("ok"):
        return None
    if require_complete:
        # Complete short interruption (<= 1.15s) or clear imperative/clause-stop ending in '待って'/'違う' etc.
        if float(al.get("speech_dur_s", 99.0)) <= 1.15:
            last = (al.get("word_cuts") or [None])[-1]
            if last and int(last.get("mora", 0)) >= 3:
                return {
                    "chars": len(full_text),
                    "text": full_text,
                    "end_s": al["speech_end_s"],
                    "dur_s": al["speech_dur_s"],
                    "mora": last["mora"],
                    "is_punct": True,
                    "is_bunsetsu": True,
                    "is_complete": True,
                }
        complete_cands = [
            c
            for c in al.get("word_cuts", [])
            if c.get("phone_match")
            and 0.30 <= float(c.get("dur_s", 0.0)) <= 1.05
            and (
                c["text"].rstrip("、。！？").endswith(("待って", "違う", "ちょっと待って", "ストップ", "だめ", "やめて"))
            )
        ]
        return complete_cands[0] if complete_cands else None

    cands = [
        c
        for c in al.get("word_cuts", [])
        if (c.get("is_bunsetsu") or c.get("is_punct"))
        and c.get("phone_match")
        and int(c.get("mora", 0)) >= 4
        and 0.32 <= float(c.get("dur_s", 0.0)) <= 0.90
    ]
    if cands:
        punct_cands = [c for c in cands if c.get("is_punct") and c["dur_s"] <= 0.85]
        return punct_cands[0] if punct_cands else cands[0]
    if float(al.get("speech_dur_s", 99.0)) <= 0.90:
        last = (al.get("word_cuts") or [None])[-1]
        if last and int(last.get("mora", 0)) >= 3:
            return {
                "chars": len(full_text),
                "text": full_text,
                "end_s": al["speech_end_s"],
                "dur_s": al["speech_dur_s"],
                "mora": last["mora"],
                "is_punct": True,
                "is_bunsetsu": True,
                "is_complete": True,
            }
    return None


def _pick_ai_bleed(
    rng: np.random.Generator,
    ai_wav_pool: list[Path],
    n_samples_min: int,
    db_range: tuple[float, float] = (-46.0, -38.0),
) -> tuple[np.ndarray | None, float | None, float | None]:
    if not ai_wav_pool:
        return None, None, None
    wav_p = ai_wav_pool[int(rng.integers(0, len(ai_wav_pool)))]
    ai = dsp.trim_to_speech(dsp.read_wav_16k(wav_p))
    if ai.size < n_samples_min:
        reps = (n_samples_min // max(1, ai.size)) + 1
        ai = np.tile(ai, reps)
    bleed_db = float(rng.uniform(db_range[0], db_range[1]))
    delay_ms = float(rng.uniform(20.0, 40.0))
    return ai, bleed_db, delay_ms


def _emit_clip(
    rows: list[dict],
    clip_id: str,
    category: str,
    action: str,
    evt: str,
    split: str,
    speaker: str,
    full_text: str,
    heard_text: str,
    y: np.ndarray,
    meta: dict,
    speech_dur_ms: float,
    note: str = "",
) -> None:
    rel_f32 = f"wavs_f32/{category}/{clip_id}.wav"
    rel_listen = f"wavs_listen/{category}/{clip_id}.wav"
    dsp.save_wav_f32(OUT_ROOT / rel_f32, y)
    dsp.save_wav_pcm16(OUT_ROOT / rel_listen, y)
    rows.append(
        {
            "id": clip_id,
            "category": category,
            "action": action,
            "evt": evt,
            "split": split,
            "speaker": speaker,
            "full_text": full_text,
            "heard_text": heard_text,
            "speech_dur_ms": round(speech_dur_ms, 1),
            **meta,
            "wav_f32": rel_f32,
            "wav_listen": rel_listen,
            "note": note,
        }
    )


def _write_review_html(rows: list[dict], out_path: Path) -> None:
    cats = sorted({r["category"] for r in rows})
    row_html = []
    for r in rows:
        badge_cls = {
            "ACT_SPEAK": "b-speak",
            "ACT_LISTEN": "b-listen",
            "ACT_YIELD": "b-yield",
            "ACT_IDLE": "b-idle",
        }.get(r["action"], "b-listen")
        sub = (
            f'<div class="sub">{html.escape(r["full_text"])}</div>'
            if r["full_text"] and r["full_text"] != r["heard_text"]
            else ""
        )
        bleed = f" leak {r['ai_bleed_db']}dB" if r.get("ai_bleed_db") is not None else ""
        gate = " gate" if r.get("hard_gate") else ""
        timing = (
            f"{r['speech_dur_ms']:.0f}ms speech / "
            f"+{r['lead_in_ms']:.0f}ms lead / "
            f"{r['measured_pause_ms']:.0f}ms tail{gate}{bleed}"
        )
        row_html.append(
            f'<tr data-id="{html.escape(r["id"])}" data-cat="{html.escape(r["category"])}">'
            f'<td><code>{html.escape(r["id"])}</code><div class="sub">{html.escape(r["category"])}</div></td>'
            f'<td><span class="badge {badge_cls}">{html.escape(r["action"])}</span>'
            f'<div class="sub">{html.escape(r["evt"])} / {html.escape(r["speaker"])}</div></td>'
            f'<td><audio controls preload="none" src="{html.escape(r["wav_listen"])}"></audio></td>'
            f'<td><div>{html.escape(r["heard_text"] or "—")}</div>{sub}</td>'
            f'<td class="num">{html.escape(timing)}</td>'
            f'<td class="act">'
            f'<button class="ok" onclick="mark(\'{html.escape(r["id"])}\',\'OK\')">OK</button>'
            f'<button class="ng" onclick="mark(\'{html.escape(r["id"])}\',\'NG\')">NG</button>'
            f'<span class="st" id="st-{html.escape(r["id"])}"></span>'
            f"</td></tr>"
        )
    cat_opts = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in cats)
    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>v09 Audio Check Pack</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #111418; color: #e6edf3; }}
  .bar {{ display: flex; gap: 12px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }}
  select, button {{ background: #1f242c; color: #e6edf3; border: 1px solid #30363d; padding: 6px 10px; border-radius: 6px; cursor: pointer; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #21262d; padding: 8px; text-align: left; vertical-align: middle; }}
  th {{ color: #8b949e; font-weight: 600; position: sticky; top: 0; background: #111418; }}
  audio {{ height: 32px; width: 240px; }}
  .sub {{ color: #8b949e; font-size: 11px; margin-top: 2px; }}
  .num {{ font-variant-numeric: tabular-nums; white-space: nowrap; font-size: 12px; color: #c9d1d9; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .b-speak {{ background: #1f6feb33; color: #58a6ff; }}
  .b-listen {{ background: #2ea04333; color: #3fb950; }}
  .b-yield {{ background: #f8514933; color: #ff7b72; }}
  .b-idle {{ background: #8b949e33; color: #c9d1d9; }}
  .act {{ white-space: nowrap; }}
  button.ok.on {{ background: #238636; border-color: #2ea043; }}
  button.ng.on {{ background: #da3633; border-color: #f85149; }}
  .st {{ margin-left: 6px; font-weight: 700; font-size: 12px; }}
</style>
</head>
<body>
<div class="bar">
  <strong>v09 Audio Check Pack ({len(rows)})</strong>
  <select id="cat" onchange="filterCat()"><option value="">All</option>{cat_opts}</select>
  <button onclick="exportMarks()">Export JSON</button>
  <span id="cnt" class="num"></span>
</div>
<table>
  <thead><tr><th>ID</th><th>Label</th><th>Audio</th><th>Text</th><th>Timing</th><th>Audit</th></tr></thead>
  <tbody>{"".join(row_html)}</tbody>
</table>
<script>
const KEY = "v09_audio_check_marks";
const marks = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function render() {{
  let ok = 0, ng = 0;
  document.querySelectorAll("tbody tr").forEach(tr => {{
    const id = tr.dataset.id, v = marks[id] || "";
    const st = document.getElementById("st-" + id);
    st.textContent = v;
    tr.querySelector("button.ok").classList.toggle("on", v === "OK");
    tr.querySelector("button.ng").classList.toggle("on", v === "NG");
    if (v === "OK") ok++; else if (v === "NG") ng++;
  }});
  document.getElementById("cnt").textContent = `OK: ${{ok}} / NG: ${{ng}}`;
}}
function mark(id, v) {{
  marks[id] = marks[id] === v ? "" : v;
  if (!marks[id]) delete marks[id];
  localStorage.setItem(KEY, JSON.stringify(marks));
  render();
}}
function filterCat() {{
  const c = document.getElementById("cat").value;
  document.querySelectorAll("tbody tr").forEach(tr => {{
    tr.style.display = (!c || tr.dataset.cat === c) ? "" : "none";
  }});
}}
function exportMarks() {{
  const blob = new Blob([JSON.stringify(marks, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "v09_audio_check_marks.json";
  a.click();
}}
render();
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def _write_summary(rows: list[dict], out_path: Path) -> None:
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    zeros_max = max(r["digital_zero_ratio"] for r in rows) if rows else 1.0
    chopped = sum(
        1
        for r in rows
        if r["speech_dur_ms"] > 0
        and r["total_ms"] < r["lead_in_ms"] + r["speech_dur_ms"] + r.get("added_pause_ms", r["target_pause_ms"]) - 50.0
    )
    speak_pauses = [r["measured_pause_ms"] for r in rows if r["category"] in ("01_speak_synth", "02_speak_common_voice") and r["target_pause_ms"] <= 600]
    gap_pauses = [r["measured_pause_ms"] for r in rows if r["category"] == "05_listen_gap_bar"]
    yield_durs = [r["speech_dur_ms"] for r in rows if r["category"] == "06_yield_barge"]
    play_listen_durs = [r["speech_dur_ms"] for r in rows if r["category"] == "07_listen_play_bc_ambig"]

    lines = [
        "# v09 抜き取り音声チェックパック 集計",
        "",
        f"- 総クリップ数: **{len(rows)}**（すべて 16 kHz / `float32` + 試聴用 `PCM16`）",
        f"- デジタルゼロ率最大値: **`{zeros_max:.6f}`**（基準 `0.0`）",
        f"- 発話末尾欠損クリップ数 (`lost > 50ms`): **`{chopped} / {len(rows)}`**（基準 `0`）",
        f"- `SPEAK` (160–600ms帯) 末尾無音 実測中央値 / 範囲: `{np.median(speak_pauses):.0f}ms` / `{min(speak_pauses):.0f}–{max(speak_pauses):.0f}ms`",
        f"- `LISTEN_gap` (`｜`) 末尾無音 実測中央値 / 範囲: `{np.median(gap_pauses):.0f}ms` / `{min(gap_pauses):.0f}–{max(gap_pauses):.0f}ms`",
        f"- `YIELD` 発話長 中央値 / 範囲: `{np.median(yield_durs):.0f}ms` / `{min(yield_durs):.0f}–{max(yield_durs):.0f}ms`",
        f"- `PLAYING-LISTEN` (相槌+曖昧頭) 発話長 中央値 / 範囲: `{np.median(play_listen_durs):.0f}ms` / `{min(play_listen_durs):.0f}–{max(play_listen_durs):.0f}ms`",
        "",
        "## カテゴリ別内訳",
        "",
        "| Category | Count | Action | Speech ms (min–med–max) | Tail ms (min–med–max) |",
        "| --- | :---: | --- | --- | --- |",
    ]
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        sp = [r["speech_dur_ms"] for r in rs]
        tl = [r["measured_pause_ms"] for r in rs]
        lines.append(
            f"| `{cat}` | {len(rs)} | `{rs[0]['action']}` | "
            f"{min(sp):.0f}–{np.median(sp):.0f}–{max(sp):.0f} | "
            f"{min(tl):.0f}–{np.median(tl):.0f}–{max(tl):.0f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_gemini_review_prompt(out_path: Path, n_clips: int) -> None:
    text = f"""# Web Gemini Task 音声検品プロンプト（そのまま指示として実行）

この ZIP には Gemma 4 12B 全二重対話モデル (`v09`) 向けの学習データ抜き取りサンプル **{n_clips} 本** が入っています。
`manifest.jsonl`（メタデータ）と `wavs_listen/**/*.wav`（16 kHz 音声本体）をすべて確認・聴取し、**異常・不自然なクリップだけ**を洗い出してください。

## 検品チェック観点（カテゴリ別）
1. **全般**:
   - 語尾や発話の最後が不自然に途切れていないか（音が途中で切れて意味が欠けていないか）
   - 音声崩れ・極端な早口/スロー・ロボット音・ノイズ過多・無音すぎがないか
   - `heard_text` の文字と実際に聞こえる音声が一致しているか
2. **`01_speak_synth` / `02_speak_common_voice` (`ACT_SPEAK`)**: 言い切って返事を待つ自然な発話＋間になっているか
3. **`03_listen_mid_synth` / `04_listen_mid_common_voice` (`ACT_LISTEN` 途中)**: 発話の途中で切れており、末尾に不自然な無音ギャップが無いか
4. **`05_listen_gap_bar` (`ACT_LISTEN` 間)**: `｜` の切れ目で「まだ続きを話しそう」に聞こえるか（完結して聞こえないか）
5. **`06_yield_barge` (`ACT_YIELD`)**: 「あ、ちょっと待って」のように本当に割り込みと聞き取れるか（意味不明な単語途中のゴミ切れがないか）
6. **`07_listen_play_bc_ambig` (`ACT_LISTEN` 再生中)**: 相槌が「割り込み」に誤解されない自然さか／曖昧頭が十分短く区別不能か
7. **`08_idle` (`ACT_IDLE`)**: 声が入っておらず、無音フロア／環境音／クリック音が不快に大きすぎないか

## 出力フォーマット（異常のみ報告・合格品は省略）
1. **総評（3行以内）**: 全体として本生成に進んでよいか (`GO` / `FIX_NEEDED`) と最大の改善点
2. **NG / 要修正クリップ一覧表**: `id | category | 問題種別(途切れ/崩壊/早口/切れ位置不自然/ノイズ) | 理由(1文)`
3. **JSON ブロック**: `[{{"id": "...", "status": "NG", "reason": "..."}}]`（問題なしの場合は空配列 `[]`）
"""
    out_path.write_text(text, encoding="utf-8")


def _build_gemini_zip(pack_root: Path, zip_path: Path) -> tuple[int, float]:
    include_files = [
        pack_root / "REVIEW_PROMPT.md",
        pack_root / "summary.md",
        pack_root / "manifest.jsonl",
        pack_root / "review.html",
    ]
    include_files.extend(sorted((pack_root / "wavs_listen").rglob("*.wav")))
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in include_files:
            zf.write(p, arcname=str(p.relative_to(pack_root)).replace("\\", "/"))
    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    return len(include_files), size_mb


def main() -> int:
    ap = argparse.ArgumentParser(description="Build v09 audio check pack.")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    vt = _load_tts_vt_map()
    scripts = _load_scripts()
    cv_rows = _load_cv_train()
    rng.shuffle(scripts)
    rng.shuffle(cv_rows)

    ai_wav_pool = [
        v["abs_wav"]
        for r in scripts
        for t in r["turns"]
        if t.get("ai") and (r["ai_speaker"], t["ai"]) in vt
        for v in [vt[(r["ai_speaker"], t["ai"])]]
    ][:200]

    # Collect candidates requiring forced alignment (`｜` gap turns + `barge` turns)
    bar_cands: list[dict] = []
    barge_cands: list[dict] = []
    speak_cands: list[dict] = []
    mid_cands: list[dict] = []
    bc_cands: list[dict] = []
    used_utts: set[str] = set()

    for conv in scripts:
        us = conv["user_speaker"]
        for t_idx, t in enumerate(conv["turns"]):
            u_raw = t.get("user") or ""
            u_clean = u_raw.replace("｜", "")
            if u_clean and (us, u_clean) in vt and u_clean not in used_utts:
                entry = vt[(us, u_clean)]
                if "｜" in u_raw and len(bar_cands) < 80:
                    prefix = u_raw.split("｜")[0].strip()
                    if len(prefix) >= 4:
                        bar_cands.append(
                            {
                                "key": f"bar_{len(bar_cands)}",
                                "conv": conv["id"],
                                "split": conv["split"],
                                "speaker": us,
                                "text": u_clean,
                                "bar_prefix": prefix,
                                "wav": entry["abs_wav"],
                            }
                        )
                        used_utts.add(u_clean)
                elif t.get("barge") is None and len(speak_cands) < 30 and entry["sec"] >= 0.8:
                    speak_cands.append(
                        {
                            "conv": conv["id"],
                            "split": conv["split"],
                            "speaker": us,
                            "text": u_clean,
                            "wav": entry["abs_wav"],
                        }
                    )
                    used_utts.add(u_clean)
                elif len(mid_cands) < 30 and entry["sec"] >= 1.8:
                    mid_cands.append(
                        {
                            "conv": conv["id"],
                            "split": conv["split"],
                            "speaker": us,
                            "text": u_clean,
                            "wav": entry["abs_wav"],
                        }
                    )
                    used_utts.add(u_clean)

            b = t.get("barge")
            if b and (us, b) in vt and b not in used_utts:
                entry = vt[(us, b)]
                is_short_or_stop = entry["sec"] <= 1.7 or any(
                    b.startswith(p) for p in ("ちょっと待って", "待って", "違う", "だめ", "ストップ")
                )
                if len(barge_cands) < 220 or (is_short_or_stop and len(barge_cands) < 300):
                    barge_cands.append(
                        {
                            "key": f"barge_{len(barge_cands)}",
                            "conv": conv["id"],
                            "split": conv["split"],
                            "speaker": us,
                            "text": b,
                            "wav": entry["abs_wav"],
                            "sec": entry["sec"],
                        }
                    )
                    used_utts.add(b)

            bc = t.get("backchannel")
            if bc and not bc.startswith("ん") and bc != "そうが" and (us, bc) in vt and len(bc_cands) < 120:
                entry = vt[(us, bc)]
                bc_cands.append(
                    {
                        "conv": conv["id"],
                        "split": conv["split"],
                        "speaker": us,
                        "text": bc,
                        "wav": entry["abs_wav"],
                        "sec": entry["sec"],
                    }
                )

    align_jobs = [
        {
            "key": c["key"],
            "wav_path": _win_to_wsl(c["wav"]),
            "text": c["text"],
            **({"bar_prefix": c["bar_prefix"]} if "bar_prefix" in c else {}),
        }
        for c in (bar_cands + barge_cands)
    ]
    aligned = _run_wsl_align(
        align_jobs,
        OUT_ROOT / "_align_jobs.jsonl",
        OUT_ROOT / "_align_cache.jsonl",
    )

    out_rows: list[dict] = []

    # 1. 01_speak_synth (12)
    for i, c in enumerate(speak_cands[:12]):
        sp = dsp.trim_to_speech(dsp.read_wav_16k(c["wav"]))
        lead = float(rng.uniform(200.0, 600.0))
        pause = float(rng.uniform(600.0, 1000.0)) if i >= 9 else float(rng.uniform(160.0, 600.0))
        y, meta = dsp.render_point_audio(sp, lead, pause, rng, hard_gate=(i % 4 == 0))
        _emit_clip(
            out_rows, f"spk_s_{i:02d}", "01_speak_synth", "ACT_SPEAK", "EVT_LISTENING",
            c["split"], c["speaker"], c["text"], c["text"], y, meta, sp.size * 1000.0 / dsp.SAMPLE_RATE
        )

    # 2. 02_speak_common_voice (10)
    for i, c in enumerate(cv_rows[:10]):
        sp = _trim_cv_noisy_edges(dsp.read_wav_16k(c["wav"]))
        lead = float(rng.uniform(200.0, 600.0))
        pause = float(rng.uniform(160.0, 600.0))
        y, meta = dsp.render_point_audio(
            sp, lead, pause, rng, hard_gate=(i % 4 == 0), skip_degradation=True
        )
        _emit_clip(
            out_rows, f"spk_cv_{i:02d}", "02_speak_common_voice", "ACT_SPEAK", "EVT_LISTENING",
            "train", c["speaker"], c["text"], c["text"], y, meta, sp.size * 1000.0 / dsp.SAMPLE_RATE
        )

    # 3. 03_listen_mid_synth (12)
    for i, c in enumerate(mid_cands[:12]):
        full_sp = dsp.trim_to_speech(dsp.read_wav_16k(c["wav"]))
        sp, frac = _pick_active_mid_cut(full_sp, rng)
        lead = float(rng.uniform(200.0, 600.0))
        y, meta = dsp.render_point_audio(sp, lead, 0.0, rng, hard_gate=(i % 4 == 0))
        _emit_clip(
            out_rows, f"mid_s_{i:02d}", "03_listen_mid_synth", "ACT_LISTEN", "EVT_LISTENING",
            c["split"], c["speaker"], c["text"], f"[mid {frac:.0%}] {c['text']}", y, meta,
            sp.size * 1000.0 / dsp.SAMPLE_RATE,
        )

    # 4. 04_listen_mid_common_voice (10)
    for i, c in enumerate(cv_rows[10:20]):
        full_sp = _trim_cv_noisy_edges(dsp.read_wav_16k(c["wav"]))
        sp, frac = _pick_active_mid_cut(full_sp, rng)
        lead = float(rng.uniform(200.0, 600.0))
        y, meta = dsp.render_point_audio(
            sp, lead, 0.0, rng, hard_gate=(i % 4 == 0), skip_degradation=True
        )
        _emit_clip(
            out_rows, f"mid_cv_{i:02d}", "04_listen_mid_common_voice", "ACT_LISTEN", "EVT_LISTENING",
            "train", c["speaker"], c["text"], f"[mid {frac:.0%}] {c['text']}", y, meta,
            sp.size * 1000.0 / dsp.SAMPLE_RATE,
        )

    # 5. 05_listen_gap_bar (15) — require clean bunsetsu boundary at `｜` (no mid-particle splits like 単語だけで|も)
    gap_n = 0
    for c in bar_cands:
        al = aligned.get(c["key"], {})
        if not (al.get("ok") and al.get("bar_phone_match") and al.get("bar_cut_s") and al.get("bar_dur_s", 0.0) >= 0.35):
            continue
        is_bunsetsu_bar = any(
            w.get("text") == c["bar_prefix"] and w.get("is_bunsetsu")
            for w in al.get("word_cuts", [])
        )
        if not is_bunsetsu_bar:
            continue
        y16 = dsp.read_wav_16k(c["wav"])
        sp = _slice_aligned(y16, al["speech_start_s"], al["bar_cut_s"])
        lead = float(rng.uniform(200.0, 600.0))
        pause = float(rng.uniform(160.0, 600.0))
        y, meta = dsp.render_point_audio(sp, lead, pause, rng, hard_gate=(gap_n % 4 == 0))
        _emit_clip(
            out_rows, f"gap_{gap_n:02d}", "05_listen_gap_bar", "ACT_LISTEN", "EVT_LISTENING",
            c["split"], c["speaker"], c["text"], c["bar_prefix"], y, meta, sp.size * 1000.0 / dsp.SAMPLE_RATE
        )
        gap_n += 1
        if gap_n >= 15:
            break

    # 6. 06_yield_barge (10 active mid-speech @ 0ms tail + 5 complete short stops @ 160-400ms tail)
    yield_n = 0
    used_yield_keys: set[str] = set()
    for c in barge_cands:
        if yield_n >= 10:
            break
        al = aligned.get(c["key"], {})
        cut = _pick_yield_cut(al, c["text"], require_complete=False)
        if cut is None:
            continue
        y16 = dsp.read_wav_16k(c["wav"])
        sp = _slice_aligned(y16, al["speech_start_s"], cut["end_s"])
        lead = float(rng.uniform(200.0, 600.0))
        bleed, bdb, bdel = _pick_ai_bleed(rng, ai_wav_pool, sp.size + dsp.SAMPLE_RATE) if (yield_n == 3) else (None, None, None)
        y, meta = dsp.render_point_audio(
            sp, lead, 0.0, rng, hard_gate=(yield_n % 4 == 0),
            ai_bleed_16k=bleed, bleed_db=bdb, bleed_delay_ms=bdel,
        )
        _emit_clip(
            out_rows, f"yld_{yield_n:02d}", "06_yield_barge", "ACT_YIELD", "EVT_PLAYING",
            c["split"], c["speaker"], c["text"], cut["text"], y, meta,
            sp.size * 1000.0 / dsp.SAMPLE_RATE,
            note=f"active mora={cut['mora']} punct={cut['is_punct']}",
        )
        used_yield_keys.add(c["key"])
        yield_n += 1

    for c in barge_cands:
        if yield_n >= 15:
            break
        if c["key"] in used_yield_keys:
            continue
        al = aligned.get(c["key"], {})
        cut = _pick_yield_cut(al, c["text"], require_complete=True)
        if cut is None:
            continue
        y16 = dsp.read_wav_16k(c["wav"])
        sp = _slice_aligned(y16, al["speech_start_s"], cut["end_s"])
        lead = float(rng.uniform(200.0, 600.0))
        pause = float(rng.uniform(160.0, 400.0))
        bleed, bdb, bdel = _pick_ai_bleed(rng, ai_wav_pool, sp.size + dsp.SAMPLE_RATE) if (yield_n == 11) else (None, None, None)
        y, meta = dsp.render_point_audio(
            sp, lead, pause, rng, hard_gate=(yield_n % 4 == 0),
            ai_bleed_16k=bleed, bleed_db=bdb, bleed_delay_ms=bdel,
        )
        _emit_clip(
            out_rows, f"yld_{yield_n:02d}", "06_yield_barge", "ACT_YIELD", "EVT_PLAYING",
            c["split"], c["speaker"], c["text"], cut["text"], y, meta,
            sp.size * 1000.0 / dsp.SAMPLE_RATE,
            note=f"complete mora={cut['mora']}",
        )
        yield_n += 1

    # 7. 07_listen_play_bc_ambig (10 backchannels 180-1050ms + 5 ambiguous onsets)
    bc_measured = []
    seen_bc_text: set[str] = set()
    for c in bc_cands:
        if c["text"] in seen_bc_text:
            continue
        sp = dsp.trim_to_speech(dsp.read_wav_16k(c["wav"]), rel_db=-26.0)
        dur_ms = sp.size * 1000.0 / dsp.SAMPLE_RATE
        char_ms = dur_ms / max(1, len(c["text"]))
        if len(c["text"]) <= 6 and char_ms > 200.0:
            continue
        if 180.0 <= dur_ms <= 1050.0:
            bc_measured.append((dur_ms, c, sp))
            seen_bc_text.add(c["text"])
    bc_measured.sort(key=lambda x: x[0])
    # Spread evenly from shortest to longest inside [180, 1300] ms
    step_idx = np.linspace(0, max(0, len(bc_measured) - 1), num=min(10, len(bc_measured)), dtype=int)
    bc_pick = [bc_measured[idx] for idx in step_idx]
    play_n = 0
    for i, (_dur, c, sp) in enumerate(bc_pick):
        lead = float(rng.uniform(200.0, 600.0))
        pause = 0.0 if (i % 3 == 0) else float(rng.uniform(160.0, 600.0))
        bleed, bdb, bdel = _pick_ai_bleed(rng, ai_wav_pool, sp.size + dsp.SAMPLE_RATE) if (i == 4) else (None, None, None)
        y, meta = dsp.render_point_audio(
            sp, lead, pause, rng, hard_gate=(play_n % 4 == 0),
            ai_bleed_16k=bleed, bleed_db=bdb, bleed_delay_ms=bdel,
        )
        _emit_clip(
            out_rows, f"play_bc_{play_n:02d}", "07_listen_play_bc_ambig", "ACT_LISTEN", "EVT_PLAYING",
            c["split"], c["speaker"], c["text"], c["text"], y, meta, sp.size * 1000.0 / dsp.SAMPLE_RATE,
            note="backchannel",
        )
        play_n += 1

    ambig_pool = [(c, aligned.get(c["key"], {})) for c in barge_cands[30:]]
    for c, al in ambig_pool:
        if not al.get("ok") or float(al.get("speech_dur_s", 0.0)) < 0.6:
            continue
        y16 = dsp.read_wav_16k(c["wav"])
        onset_ms = float(rng.uniform(160.0, 280.0))
        end_s = al["speech_start_s"] + onset_ms / 1000.0
        sp = _slice_aligned(y16, al["speech_start_s"], end_s)
        lead = float(rng.uniform(200.0, 600.0))
        bleed, bdb, bdel = _pick_ai_bleed(rng, ai_wav_pool, sp.size + dsp.SAMPLE_RATE) if (play_n == 13) else (None, None, None)
        y, meta = dsp.render_point_audio(
            sp, lead, 0.0, rng, hard_gate=(play_n % 4 == 0),
            ai_bleed_16k=bleed, bleed_db=bdb, bleed_delay_ms=bdel,
        )
        _emit_clip(
            out_rows, f"play_amb_{play_n:02d}", "07_listen_play_bc_ambig", "ACT_LISTEN", "EVT_PLAYING",
            c["split"], c["speaker"], c["text"], f"[onset {onset_ms:.0f}ms] {c['text']}", y, meta,
            sp.size * 1000.0 / dsp.SAMPLE_RATE,
            note="ambiguous_onset",
        )
        play_n += 1
        if play_n >= 15:
            break

    # 8. 08_idle (10) — keep ACT_IDLE free of intelligible voice (even in EVT_PLAYING, max faint -50dB bleed)
    for i in range(10):
        dur = float(rng.uniform(1.0, 4.5))
        is_playing = i >= 8
        hard_gate = (i in (2, 6))
        click = (i in (1, 5))
        bleed, bdb, bdel = _pick_ai_bleed(rng, ai_wav_pool, int(dur * dsp.SAMPLE_RATE) + 800, db_range=(-52.0, -48.0)) if is_playing else (None, None, None)
        y, meta = dsp.render_idle_audio(
            dur, rng, hard_gate=hard_gate, transient_click=click,
            ai_bleed_16k=bleed, bleed_db=bdb, bleed_delay_ms=bdel,
        )
        _emit_clip(
            out_rows, f"idle_{i:02d}", "08_idle", "ACT_IDLE",
            "EVT_PLAYING" if is_playing else "EVT_LISTENING",
            "train", "ambient", "", "", y, meta, 0.0,
            note=("click" if click else ("hard_gate" if hard_gate else "room")),
        )

    manifest_path = OUT_ROOT / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    _write_summary(out_rows, OUT_ROOT / "summary.md")
    _write_review_html(out_rows, OUT_ROOT / "review.html")
    _write_gemini_review_prompt(OUT_ROOT / "REVIEW_PROMPT.md", len(out_rows))
    zip_path = OUT_ROOT.parent / "audio_check_pack_for_gemini.zip"
    n_zip, zip_mb = _build_gemini_zip(OUT_ROOT, zip_path)
    print(f"Built {len(out_rows)} clips under {OUT_ROOT}")
    print(f"Built Gemini review ZIP: {zip_path} ({n_zip} files, {zip_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
