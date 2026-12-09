#!/usr/bin/env bash
# gpu04 上のマージ済みBF16を、サーバーから直接 Hugging Face の「プライベート」リポジトリへ上げる。
# トークンは標準入力でサーバーのプロセス環境にだけ渡す（ファイル・コマンドラインには残さない）。
# 使い方: bash scripts/upload_merged_from_gpu04.sh   （Git Bash / WSL）
set -euo pipefail

read -rp "HF ユーザー名: " HF_USER
read -rsp "HF トークン（write 権限・入力は表示されません）: " HF_TOKEN_IN
echo
[[ "$HF_USER" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "ユーザー名が不正です"; exit 1; }

REPO="$HF_USER/duplex-gemma4-12b-v0.4-merged"
printf '%s\n' "$HF_TOKEN_IN" | ssh -o BatchMode=yes -J sol t2511162@gpu04.ced.cei.uec.ac.jp \
  "read -r HF_TOKEN; export HF_TOKEN; cd /data/t2511162/tofu-llm || exit 1; \
   nohup .venv/bin/hf upload '$REPO' outputs/merged-duplex-v0.4-ep3 . --private \
     --commit-message 'Duplex v0.4 (ep3) merged BF16' \
     > ~/hf_upload_merged.log 2>&1 < /dev/null & \
   sleep 20; tail -c 300 ~/hf_upload_merged.log | tr '\r' '\n' | tail -3"
unset HF_TOKEN_IN
echo "開始しました（プライベート）: https://huggingface.co/$REPO"
echo "進み具合: ssh -J sol t2511162@gpu04.ced.cei.uec.ac.jp 'tail -c 400 ~/hf_upload_merged.log'"
echo "終わったら、トークンを https://huggingface.co/settings/tokens で削除してください。"
