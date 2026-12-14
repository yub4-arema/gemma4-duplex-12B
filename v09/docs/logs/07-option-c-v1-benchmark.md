# Option C Empirical Benchmark Report (RTX 5070 Ti)

## 1. Step 2A: `llama.dll` Embedding API & Base-Invariance Check
- **Stock Model**: `C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-gemma-4-12B-it-BF16.gguf` (`n_ctx=8192`, `kv_q8_0=True`, `swa_full=True`)
- **Exports**:
  - `llama_set_embeddings`: exported (`True`)
  - `llama_get_embeddings_ith`: exported (`True`), returns `float[3840]` (`n_embd = 3840`, `n_embd_inp = 3840`)
  - `llama_get_embeddings_layer_inp`: **not exported** (`False`) in `llama.dll`
- **Base Invariance (10-tick native probe + rollback, then `llama_set_embeddings(False)` generate)**:
  - `exact_reply_match`: **`True`** (0% CER / intelligence degradation)
  - `tail_end_vec` norm: `368.60` (`finite=True`), `audio_frame_vec` norm: `377.59` (`finite=True`)
  - Steady-state 240ms tick latency: `41.52 ms` (`tail_emb` mode), `13.66 ms` (`audio_emb` mode, no probe tail needed per tick)

## 2. Co-Resident VRAM & 240ms Latency (`irodori-tts-v5` + Stock Gemma 4 QAT `Q4_0` + Option C GRU Probe)
- Baseline GPU VRAM: `2,105 / 16,303 MiB` (`13,891 MiB` free)
- After `irodori-tts-v5` (`speech.exe`): `4,082 / 16,303 MiB` (`11,914 MiB` free)
- Co-resident (`irodori-tts-v5` + Gemma 4 QAT `Q4_0` `n_ctx=8192` + `mmproj` + 2x Option C GRU probes): **`13,279 / 16,303 MiB`** (**`2,717 MiB` free** — vs `14,933 MiB` on `v09 Q4_K_M`, +1,654 MiB headroom)
- Co-resident 240ms median probe latency:
  - `audio_emb` mode (last audio frame hidden state + GRU): **`13.66 ms`** (Gate 0 `< 45 ms` PASS)
  - `tail_emb` mode (audio + probe tail + GRU + rollback): **`41.56 ms`** (Gate 0 `< 45 ms` PASS)

## 3. Blind `eval` Gate 2.5 Comparison vs `v09` Baselines

All Option C probes were trained on `train` (51,512 ticks / 4,745 clips), early-stopped and calibrated strictly on `val` (5,083 ticks / 455 clips), and evaluated blindly on `eval` (8,782 ticks / 784 clips + 5-min `idle_listening` ambient stream).

| Model / Variant | Params | Probe ms | Macro F1 | F1 IDLE | F1 SPEAK | F1 LISTEN | F1 YIELD | Mid-Speech False Int (`<=0.10`) | Speak Med ms (`<=480`) | Ambient `/min` (`<=0.2`) | YIELD Recall (`>=0.85`) | YIELD Med ms (`<=600`) | PLAY-LISTEN Pass (`>=0.85`) | Gate 2.5 PASS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v09` `Q4_0` (baseline) | - | 28.32 | 0.7526 | 0.8093 | 0.7409 | 0.7251 | 0.7351 | 0.1260 | 202.6 | 10.60 | **0.9250** | 142.1 | 0.3860 | False |
| `v09` `Q4_K_M` (baseline) | - | 30.69 | 0.8040 | 0.9268 | 0.7772 | 0.7676 | 0.7444 | 0.1641 | 286.2 | 1.00 | 0.8250 | 494.9 | 0.5877 | False |
| `tail_emb_mlp` | 2.00M | 0.14 | 0.8318 | 0.9683 | 0.8223 | 0.7916 | 0.7451 | 0.1949 | **52.8** | **0.20** | 0.7917 | 502.3 | 0.6491 | False |
| `tail_emb_gru` | 2.76M | 0.23 | 0.8626 | 0.9881 | 0.8557 | 0.8291 | 0.7773 | 0.1695 | 101.1 | **0.00** | 0.8000 | 499.6 | 0.7281 | False |
| `tail_emb+ac_mlp` | 2.00M | 0.15 | 0.8448 | 0.9961 | 0.8271 | 0.8000 | 0.7559 | 0.2034 | 147.8 | **0.00** | 0.8000 | 478.1 | 0.6667 | False |
| `tail_emb+ac_gru` | 2.76M | 0.23 | 0.8663 | **1.0000** | 0.8557 | 0.8453 | 0.7642 | 0.1864 | 155.4 | **0.00** | 0.6750 | 520.2 | 0.9035 | False |
| `audio_emb_mlp` | 2.00M | 0.14 | 0.8707 | 0.9881 | 0.8324 | 0.8460 | 0.8160 | **0.1186** | 409.6 | 0.40 | **0.8500** | 503.3 | 0.7544 | False |
| `audio_emb_gru` | 2.76M | 0.27 | **0.8848** | 0.9801 | **0.8747** | **0.8625** | 0.8219 | 0.1822 | 258.5 | **0.00** | 0.7500 | 567.3 | **0.9211** | False |
| `audio_emb+ac_mlp` | 2.00M | 0.19 | 0.8775 | 0.9961 | 0.8274 | 0.8567 | **0.8297** | **0.1186** | 433.2 | **0.00** | 0.7917 | 569.0 | 0.8772 | False |
| `audio_emb+ac_gru` | 2.76M | 0.25 | 0.8808 | 0.9882 | 0.8735 | 0.8563 | 0.8053 | 0.2076 | 145.0 | **0.00** | 0.7583 | 504.3 | 0.8684 | False |

## 4. Key Findings & Verdict
1. **Did Option C clear all 6 Gate 2.5 metrics on blind `eval`?** **No** (`gate25_pass = False` on `eval`, though `audio_emb+ac_gru` passed all 6 on `val` with Macro F1 `0.9195`).
2. **Massive improvement over `v09` LoRA/GGUF**:
   - **0% base intelligence/CER degradation** (stock QAT `Q4_0`, identical replies).
   - **Macro F1**: `0.8848` (`audio_emb_gru`) vs `0.8040` (`Q4_K_M`, **+8.08 pt**) and `0.7526` (`Q4_0`, **+13.22 pt**).
   - **5-min Ambient False-Fire**: **`0.00 / min`** (0 fires) vs `1.00 / min` (`Q4_K_M`) and `10.60 / min` (`Q4_0`).
   - **`PLAYING-LISTEN` Passthrough**: **`0.9211`** (`>= 0.85` PASS) vs `0.5877` (`Q4_K_M`) and `0.3860` (`Q4_0`).
   - **`audio_emb` (last audio frame, `13.66 ms`) outperforms `tail_emb` (`41.56 ms`)**: reading the hidden state directly from the last audio frame is both **3x faster** (no probe tail decode/rollback per tick) and **higher F1** (`0.8848` vs `0.8626`).
3. **Remaining Gaps on Blind `eval`**:
   - `mid_speech_false_interrupt_rate`: best `0.1186` (`audio_emb_mlp` / `audio_emb+ac_mlp`) vs `<= 0.10` (`+0.0186` over threshold). Note `speak_confirm` was `1` for `gru` on `val` because `val` hit `0.0863`, leaving `speak_latency = 145–258 ms` (large headroom below `480 ms`).
   - `yield_recall`: best `0.8500` (`audio_emb_mlp` PASS, `0.7500–0.8000` on others) vs `>= 0.85`.
