# Public LLM training datasets and Kaggle benchmark candidates

Research date: 2026-11-29. Scope: research only; no code was changed and no dataset files were downloaded. External claims below are cited to official Hugging Face dataset cards/APIs/license files, official Kaggle benchmark pages/docs, or the local loader source.

## Loader contract used for this assessment

`src/dynamic_gpt2/data.py` reads only a local JSONL or CSV file; it makes no network calls, requires a string `text_field` (default `text`), maps non-numeric string `label_field` values (default `label`) to stable integer class indices in first-seen order, passes numeric labels through, treats missing labels as `None`, and uses token IDs as LM targets (`labels=input_ids`) (`src/dynamic_gpt2/data.py:33-69`, `:215-307`; config defaults in `src/dynamic_gpt2/config.py:50-56`). Therefore any source dataset must be converted to a local JSONL/CSV with at least `text`; `label` is optional but useful when a natural class field exists.

## Training dataset candidates

### 1. `databricks/databricks-dolly-15k` — strongest fit

- **License:** `cc-by-sa-3.0` in the official card and HF API; the card says the corpus may be used for academic or commercial purposes under CC BY-SA 3.0, with Wikipedia material needing attribution and share-alike obligations ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [API](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k)).
- **Size:** 15,011 rows; 13,085,339-byte source JSONL; 12,195,589 bytes in memory ([HF datasets-server info](https://datasets-server.huggingface.co/info?dataset=databricks/databricks-dolly-15k), [size](https://datasets-server.huggingface.co/size?dataset=databricks/databricks-dolly-15k), [repo tree](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k/tree/main)).
- **Schema/fields:** four string fields: `instruction`, `context`, `response`, `category` ([HF datasets-server info](https://datasets-server.huggingface.co/info?dataset=databricks/databricks-dolly-15k)). The card describes eight human-generated instruction categories and notes that `context` may contain Wikipedia passages with bracketed citation numbers that should be removed downstream ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md)).
- **`text` + `label`:** yes. Derive `text` from `instruction` + optional `context` + `response`; use `category` as `label`. The loader will map the category strings to stable integer class indices ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [loader](file:///Users/tink/Documents/DynamTransform/src/dynamic_gpt2/data.py)).
- **Download without auth:** HF API reports `gated:false` and `private:false`; the file is `databricks-dolly-15k.jsonl` ([API](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k), [repo tree](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k/tree/main)). The official CLI supports `hf download <repo_id> <filename> --repo-type dataset --local-dir <dir>` ([HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)).
- **M4/24GB suitability:** strong: 15k rows and ~13MB JSONL fit comfortably; caveats are Wikipedia bias/factual errors, annotator demographics, and CC BY-SA share-alike/attribution ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [size](https://datasets-server.huggingface.co/size?dataset=databricks/databricks-dolly-15k)).

### 2. `HuggingFaceH4/ultrachat_200k`

- **License:** `mit` in the official card and HF API ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md), [API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k)).
- **Size:** 515,311 examples total: `train_sft` 207,865, `test_sft` 23,110, `train_gen` 256,032, `test_gen` 28,304; download size 1,624,049,723 bytes and in-memory dataset size 3,047,427,114 bytes ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md), [API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k)).
- **Schema/fields:** `prompt` (string), `prompt_id` (string), and `messages`, a list of `{content, role}` objects ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md), [API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k)). The card says it is a filtered subset of 1.4M ChatGPT-generated dialogues used to train Zephyr-7B-β ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md)).
- **`text` + `label`:** `text` can be derived by flattening the `messages` turns into one string. No class-label field is present in the documented schema, so omit `label` for LM-only training or define a custom label; missing labels become `None` in the loader ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md), [API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k), [loader](file:///Users/tink/Documents/DynamTransform/src/dynamic_gpt2/data.py)).
- **Download without auth:** HF API reports `gated:false` and `private:false`; parquet files live under `data/`, e.g. `data/train_sft-00000-of-00003-a3ecf92756993583.parquet` ([API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k), [repo tree](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k/tree/main/data)). The official CLI supports dataset downloads and `--include` filters ([HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)).
- **M4/24GB suitability:** usable only with subsampling/truncation: the full download is ~1.62GB and multi-turn sequences are long; a small M4/24GB run should use a subset (for example `train_sft` only) ([card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/main/README.md), [API](https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k)).

### 3. `tatsu-lab/alpaca`

- **License:** `cc-by-nc-4.0`; the card explicitly says Creative Commons NonCommercial 4.0 ([card](https://huggingface.co/datasets/tatsu-lab/alpaca/raw/main/README.md), [API](https://huggingface.co/api/datasets/tatsu-lab/alpaca)).
- **Size:** 52,002 rows; 24,246,638-byte parquet download; 46,410,243 bytes in memory; the card summarizes it as 52,000 instructions/demonstrations generated by `text-davinci-003` ([HF datasets-server info](https://datasets-server.huggingface.co/info?dataset=tatsu-lab/alpaca), [size](https://datasets-server.huggingface.co/size?dataset=tatsu-lab/alpaca), [card](https://huggingface.co/datasets/tatsu-lab/alpaca/raw/main/README.md)).
- **Schema/fields:** `instruction`, `input`, `output`, `text`; `text` is already formatted with the authors' `### Instruction` / `### Input` / `### Response` template ([card](https://huggingface.co/datasets/tatsu-lab/alpaca/raw/main/README.md), [HF datasets-server info](https://datasets-server.huggingface.co/info?dataset=tatsu-lab/alpaca)).
- **`text` + `label`:** `text` is ready-made and can be passed through directly. No class-label field is present in the documented schema, so omit `label` for LM-only training; the loader permits missing labels ([card](https://huggingface.co/datasets/tatsu-lab/alpaca/raw/main/README.md), [loader](file:///Users/tink/Documents/DynamTransform/src/dynamic_gpt2/data.py)).
- **Download without auth:** HF API reports `gated:false` and `private:false`; the file is `data/train-00000-of-00001-a09b74b3ef9c3b56.parquet` ([API](https://huggingface.co/api/datasets/tatsu-lab/alpaca), [repo tree](https://huggingface.co/api/datasets/tatsu-lab/alpaca/tree/main/data)). The official CLI supports file-level dataset downloads ([HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)).
- **M4/24GB suitability:** good on size (~24MB), but the card warns that LLM-generated data inevitably contains errors or biases and the license bars commercial use ([card](https://huggingface.co/datasets/tatsu-lab/alpaca/raw/main/README.md), [size](https://datasets-server.huggingface.co/size?dataset=tatsu-lab/alpaca)).

### 4. `OpenAssistant/oasst1`

- **License:** `apache-2.0` in the card and API, with the full official Apache License 2.0 file in the repo ([card](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/README.md), [API](https://huggingface.co/api/datasets/OpenAssistant/oasst1), [LICENSE](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/LICENSE)).
- **Size:** the card reports 161,443 messages, 35 languages, 461,292 quality ratings, and over 10,000 fully annotated conversation trees; the HF parquet splits are 84,437 train + 4,401 validation rows, with 41,596,430-byte download size and 105,611,404-byte in-memory dataset size ([card](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/README.md), [API](https://huggingface.co/api/datasets/OpenAssistant/oasst1)).
- **Schema/fields:** `message_id`, `parent_id`, `user_id`, `created_date`, `text`, `role`, `lang`, `review_count`, `review_result`, `deleted`, `rank`, `synthetic`, `model_name`, `detoxify`, `message_tree_id`, `tree_state`, `emojis`, `labels` ([card](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/README.md), [API](https://huggingface.co/api/datasets/OpenAssistant/oasst1)).
- **`text` + `label`:** `text` already exists. `label` can be derived from `role` (`prompter`/`assistant`), `rank`, `review_result`, `deleted`, `tree_state`, or the `labels` quality/toxicity fields; the card recommends `ready_for_export` trees without spam/deleted messages for SFT/RM training and explains tree reconstruction via `parent_id`/`message_id` ([card](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/README.md), [loader](file:///Users/tink/Documents/DynamTransform/src/dynamic_gpt2/data.py)).
- **Download without auth:** HF API reports `gated:false` and `private:false`; files include `data/train-00000-of-00001-b42a775f407cee45.parquet`, `data/validation-00000-of-00001-134b8fd0c89408b6.parquet`, raw `.jsonl.gz` exports, and `LICENSE` ([API](https://huggingface.co/api/datasets/OpenAssistant/oasst1), [data tree](https://huggingface.co/api/datasets/OpenAssistant/oasst1/tree/main/data), [repo tree](https://huggingface.co/api/datasets/OpenAssistant/oasst1/tree/main)). The official CLI supports dataset file downloads ([HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)).
- **M4/24GB suitability:** good on size (~42MB download) with Apache-2.0 terms, but requires filtering to useful trees/languages and careful handling of `text` as individual messages rather than full conversations ([card](https://huggingface.co/datasets/OpenAssistant/oasst1/raw/main/README.md), [API](https://huggingface.co/api/datasets/OpenAssistant/oasst1)).

## Kaggle benchmark URL assessment

Kaggle's official docs say Kaggle Benchmarks are evals created by researchers or the community, that Kaggle does not develop benchmarks but reproduces and publicly releases results, and that benchmark leaderboard data can be downloaded; public benchmark leaderboards can be downloaded unauthenticated, while non-public benchmarks require Kaggle credentials. The docs also note that executing Kaggle benchmark tasks/notebooks has account verification and quota requirements, which is distinct from downloading public leaderboard data ([Kaggle Benchmarks docs](https://www.kaggle.com/docs/benchmarks.md)).

### A. `https://www.kaggle.com/benchmarks/matharena/arxiv-math-august`

- **Page status:** official Kaggle page is a `Public · v1` leaderboard titled “ArXivMath August 2026”; the page describes 57 research-level math problems, links the public HF dataset `MathArena/arxivmath-0826`, and states that scoring checks final answers against source-paper results ([Kaggle page](https://www.kaggle.com/benchmarks/matharena/arxiv-math-august)).
- **Credentials:** Kaggle leaderboard download requires no Kaggle credentials for a public benchmark ([Kaggle docs](https://www.kaggle.com/docs/benchmarks.md)); the underlying HF repo is reported `private:false`, `gated:false` with a 55,180-byte parquet file `data/train-00000-of-00001.parquet` ([HF API](https://huggingface.co/api/datasets/MathArena/arxivmath-0826), [data tree](https://huggingface.co/api/datasets/MathArena/arxivmath-0826/tree/main/data)). Caveat: the HF card contains a stale-sounding sentence saying the repository is private and requires an HF account with access, which conflicts with the current API and public resolve URL; verify access if a 401 appears ([card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md), [public file URL](https://huggingface.co/datasets/MathArena/arxivmath-0826/resolve/main/data/train-00000-of-00001.parquet)).
- **Training vs evaluation:** evaluation only. The HF card says the `train` split name follows MathArena distribution convention but the 57 questions are intended for evaluation, and instructs evaluators to provide only `problem` and keep `answer`/source metadata out of the solver prompt ([card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md)).

### B. `https://www.kaggle.com/benchmarks/spreadsheet-bench-team/spreadsheetbench-v2`

- **Page status:** official Kaggle page is a `Public · v1` leaderboard titled “SpreadsheetBench 2”; it describes 297 of 321 end-to-end spreadsheet-agent tasks and says inputs/reference workbooks can be downloaded from Hugging Face ([Kaggle page](https://www.kaggle.com/benchmarks/spreadsheet-bench-team/spreadsheetbench-v2)).
- **Credentials:** Kaggle leaderboard download requires no Kaggle credentials for a public benchmark ([Kaggle docs](https://www.kaggle.com/docs/benchmarks.md)); the linked HF dataset `KAKA22/SpreadsheetBench-v2` is reported `private:false`, `gated:false`, with MIT license and zip files including `spreadsheetbench-v2.zip` ([HF API](https://huggingface.co/api/datasets/KAKA22/SpreadsheetBench-v2), [repo tree](https://huggingface.co/api/datasets/KAKA22/SpreadsheetBench-v2/tree/main), [card](https://huggingface.co/datasets/KAKA22/SpreadsheetBench-v2/raw/main/README.md)).
- **Training vs evaluation:** evaluation only. The HF card defines it as a benchmark for evaluating agents on end-to-end business spreadsheet workflows, and the Kaggle page describes task inputs, reference workbooks, and pass/fail task scoring rather than a text/label training corpus ([card](https://huggingface.co/datasets/KAKA22/SpreadsheetBench-v2/raw/main/README.md), [Kaggle page](https://www.kaggle.com/benchmarks/spreadsheet-bench-team/spreadsheetbench-v2)). Kaggle warns there is no canary string and inputs/reference workbooks have been public on HF since June 2026 ([Kaggle page](https://www.kaggle.com/benchmarks/spreadsheet-bench-team/spreadsheetbench-v2)).

### C. `https://www.kaggle.com/benchmarks/mercor/apex-agents-1-1`

- **Page status:** official Kaggle page is a `Public · v1` leaderboard titled “APEX-Agents 1.1”; it describes 240 long-horizon tasks in investment banking, management consulting, and corporate law, set in 31 simulated worlds of files, email, and chat ([Kaggle page](https://www.kaggle.com/benchmarks/mercor/apex-agents-1-1)).
- **Credentials:** no Kaggle credentials are needed to download a public Kaggle leaderboard ([Kaggle docs](https://www.kaggle.com/docs/benchmarks.md)), but the linked HF dataset `mercor/apex-agents-v1.1` is reported `gated:"auto"` ([HF API](https://huggingface.co/api/datasets/mercor/apex-agents-v1.1)). HF's gated-dataset docs say users must submit an access request and are automatically granted access once they share their HF information unless the author opts out ([HF gated docs](https://huggingface.co/docs/hub/datasets-gated)). Thus HF credentials/access are needed for the task files even though Kaggle credentials are not.
- **Training vs evaluation:** evaluation only. The HF API describes a benchmark for evaluating whether agents can execute long-horizon cross-application professional-services tasks, and the Kaggle page describes rubric-graded agent outputs rather than a text/label training corpus ([HF API](https://huggingface.co/api/datasets/mercor/apex-agents-v1.1), [Kaggle page](https://www.kaggle.com/benchmarks/mercor/apex-agents-1-1)). Kaggle warns there is no canary string and tasks/rubrics/reference outputs have been public since September 2026 ([Kaggle page](https://www.kaggle.com/benchmarks/mercor/apex-agents-1-1)). Licensing is CC BY 4.0 per the Kaggle page and HF API ([Kaggle page](https://www.kaggle.com/benchmarks/mercor/apex-agents-1-1), [HF API](https://huggingface.co/api/datasets/mercor/apex-agents-v1.1)).

## Concrete recommendation

### Primary training dataset: `databricks/databricks-dolly-15k`

Recommend it because it is ungated, small (15,011 rows / ~13MB JSONL), human-generated, has a natural `category` field that can become the loader's `label`, and its card permits academic or commercial use under CC BY-SA 3.0 ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [API](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k), [size](https://datasets-server.huggingface.co/size?dataset=databricks/databricks-dolly-15k), [loader](file:///Users/tink/Documents/DynamTransform/src/dynamic_gpt2/data.py)).

Exact download command (run later; not run for this research; uses the official `hf` CLI grammar from the [HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)):

```bash
hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl \
  --repo-type dataset \
  --local-dir data/training/databricks-dolly-15k
```

Before loading, materialize the loader's `text` and `label` fields from the documented `instruction`/`context`/`response`/`category` schema ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [HF datasets-server info](https://datasets-server.huggingface.co/info?dataset=databricks/databricks-dolly-15k)); for example:

```bash
python3 - <<'PY'
import json
from pathlib import Path

src = Path("data/training/databricks-dolly-15k/databricks-dolly-15k.jsonl")
dst = Path("data/training/databricks-dolly-15k/dolly-text-label.jsonl")

with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for line in fin:
        row = json.loads(line)
        text = "### Instruction:\n" + row["instruction"]
        if row.get("context"):
            text += "\n\n### Context:\n" + row["context"]
        text += "\n\n### Response:\n" + row["response"]
        fout.write(json.dumps({"text": text, "label": row["category"]}) + "\n")
PY
```

Licensing caveats: CC BY-SA 3.0 requires attribution and share-alike for adapted material; the card identifies Wikipedia as a source for some `context` passages and recommends removing bracketed Wikipedia citation numbers; the card also notes possible Wikipedia bias/factual errors and annotator demographic effects ([card](https://huggingface.co/datasets/databricks/databricks-dolly-15k/raw/main/README.md), [API](https://huggingface.co/api/datasets/databricks/databricks-dolly-15k)).

### Evaluation benchmark: ArXivMath August 2026 on Kaggle / `MathArena/arxivmath-0826`

Recommend it over the other two Kaggle candidates because it is text-only, has 57 questions and a 55,180-byte parquet file, is reported ungated in HF metadata, and its card gives explicit evaluation instructions; by contrast, SpreadsheetBench 2 and APEX-Agents 1.1 require spreadsheet/agent workflows, and APEX is HF-gated ([HF API](https://huggingface.co/api/datasets/MathArena/arxivmath-0826), [card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md), [HF API](https://huggingface.co/api/datasets/KAKA22/SpreadsheetBench-v2), [HF API](https://huggingface.co/api/datasets/mercor/apex-agents-v1.1), [Kaggle page](https://www.kaggle.com/benchmarks/matharena/arxiv-math-august)).

Exact download command (run later; not run for this research; uses the official `hf` CLI grammar from the [HF CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli.md)):

```bash
hf download MathArena/arxivmath-0826 data/train-00000-of-00001.parquet \
  --repo-type dataset \
  --local-dir data/benchmarks/arxivmath-0826
```

Use it for evaluation only: the card says the `train` split is a naming convention and the questions are intended for evaluation; supply only `problem` to the solver and keep `answer`, `source`, `title`, and `authors` out of the solver prompt ([card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md), [HF API](https://huggingface.co/api/datasets/MathArena/arxivmath-0826)). Licensing caveat: CC BY-SA 4.0 requires attribution and share-alike; source papers are credited in `source`, `title`, and `authors` ([card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md), [HF API](https://huggingface.co/api/datasets/MathArena/arxivmath-0826)). Access caveat: the current API and public resolve URL are ungated, but the card contains a conflicting private/account sentence; if access fails, use `hf auth login` after any required approval, but no Kaggle credentials are needed ([HF API](https://huggingface.co/api/datasets/MathArena/arxivmath-0826), [public file URL](https://huggingface.co/datasets/MathArena/arxivmath-0826/resolve/main/data/train-00000-of-00001.parquet), [card](https://huggingface.co/datasets/MathArena/arxivmath-0826/raw/main/README.md), [Kaggle docs](https://www.kaggle.com/docs/benchmarks.md)).
