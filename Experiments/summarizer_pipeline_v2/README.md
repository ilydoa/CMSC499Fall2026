# This is v2 of the summarizer pipeline, incorporating multi-document summaries of random MFC subsets.

It 1) samples N articles from one MFC topic, 2) partitions them at random into subsets of K, and 3) summarizes each subset (~250 words) with an LLM and with extractive baselines.

```bash
python sample_subsets.py --issue immigration --n 32            # 1. sample + partition
python summarize_llm.py --run immigration_n32_k4_s0_p0 --dry-run   # check prompts
python summarize_llm.py --run immigration_n32_k4_s0_p0         # 2a. LLM (gpt-4o, temp 0)
python summarize_extractive.py --run immigration_n32_k4_s0_p0  # 2b. random, lexrank, frame_max
```

## Output: `output/<issue>_n<N>_k<K>_s<sample_seed>_p<partition_seed>/`

| file | contents |
|---|---|
| `config.json` | all settings, pool size, frame rules |
| `subsets.jsonl` | `subset_id`, `doc_ids` (prompt order) |
| `subset_frames.jsonl` | gold frames per subset and per article |
| `prompts.jsonl` | LLM prompt per subset |
| `summaries.jsonl` | one record per (subset, method), all methods |

`summaries.jsonl` record (the input for the LLM annotator pipeline):

```
run_id, subset_id, method ("llm" | "random" | "lexrank" | "frame_max"),
summary, n_words,
source_sentences   sentence ids "<doc_id>:s<i>" (extractive) | null (llm)
frames             {union, agreed, sentence_counts} (extractive) | null (llm)
uses_annotations   true only for frame_max (an oracle upper bound)
llm_meta           model snapshot, prompt_sha, usage, finish_reason (llm) | null
```


