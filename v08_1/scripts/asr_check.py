"""rendered shard の各 wav を音声認識し、heard と並べて asr JSON を出す。 usage: asr_check.py rendered_shard.jsonl out.json"""
import json, sys, numpy as np, torch
sys.path.insert(0, r'v08/scripts')
from lib_acoustics import load_pcm16_wav
from transformers import WhisperProcessor, WhisperForConditionalGeneration
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = 'kotoba-tech/kotoba-whisper-v2.0'
p = WhisperProcessor.from_pretrained(m); mod = WhisperForConditionalGeneration.from_pretrained(m).to(dev).eval()
out = []
for l in open(sys.argv[1], encoding='utf-8'):
    r = json.loads(l)
    for t in r['turns']:
        if not t.get('audio_path'): continue
        w = load_pcm16_wav(t['audio_path']).astype(np.float32)
        f = p(w, sampling_rate=16000, return_tensors='pt').input_features.to(dev).to(mod.dtype)
        with torch.no_grad(): ids = mod.generate(f, language='ja', task='transcribe')
        a = p.batch_decode(ids, skip_special_tokens=True)[0]
        out.append({'sid': r['session_id'], 'act': t['action'], 'pause': t['timing'].get('pause_ms'), 'asr': a,
                    'heard': t['user_text'], 'full': t.get('user_full_text_for_slice'), 'wav': t['audio_path']})
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(out), 'turns')
