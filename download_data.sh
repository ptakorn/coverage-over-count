#!/usr/bin/env bash
# Downloads the public corpora and encoder checkpoints used in the paper. Run from the repository root.
set -euo pipefail
mkdir -p pubdata/massive pubdata/prachathai models emb_cache results
curl -L -o pubdata/data_full.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
curl -L -o pubdata/train.csv https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv
curl -L -o pubdata/test.csv  https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv
for s in train validation test; do
  curl -L -o pubdata/massive/th_$s.parquet "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/th-TH/$s/0000.parquet"
done
curl -L -o pubdata/train.txt https://raw.githubusercontent.com/PyThaiNLP/wisesight-sentiment/master/kaggle-competition/train.txt
curl -L -o pubdata/train_label.txt https://raw.githubusercontent.com/PyThaiNLP/wisesight-sentiment/master/kaggle-competition/train_label.txt
python - <<'PY'
from huggingface_hub import snapshot_download
pat = ["config.json", "model.safetensors", "tokenizer*", "sentencepiece*", "special_tokens_map.json", "*.model"]
for rid, d in [("FacebookAI/xlm-roberta-base", "xlm-roberta-base"), ("intfloat/multilingual-e5-base", "multilingual-e5-base"),
               ("intfloat/multilingual-e5-small", "multilingual-e5-small"), ("airesearch/wangchanberta-base-att-spm-uncased", "wangchanberta")]:
    snapshot_download(rid, local_dir=f"models/{d}", allow_patterns=pat)
PY
