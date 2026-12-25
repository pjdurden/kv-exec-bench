# kv-exec-bench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20805561.svg)](https://doi.org/10.5281/zenodo.20805561)

executable-correctness eval for text generation under KV-cache compression.

the eval suites people use to validate KV compression (RULER, LongBench, Loogle, InfiniteBench, NIAH,
the math sets) mostly score token/string overlap, retrieval hits, or an extracted answer. a few papers
do run generated code: [ZipCache](https://arxiv.org/abs/2405.14256) and
[KVFundaBench](https://arxiv.org/abs/2502.01941) both report HumanEval under KV compression. we have
not found one that validates tool calls against a schema.

the hypothesis: substring and boxed-answer metrics can sit flat while a compressed cache quietly
breaks structured generation, because one dropped token in a function body, or a malformed `arguments`
object, fails hard but barely moves `string_match`. the small run below supports that for a parse-only
check. it does **not** support it for the string anchor (see "what it catches").

this measures both. it runs on top of
[NVIDIA/kvpress](https://github.com/NVIDIA/kvpress) as a dependency (it doesn't patch it), so any
press in kvpress works.

## the two benchmarks

`tool_call` picks one tool from a long shared catalog (that catalog is the context the press
compresses) and emits a single JSON call. the call is parsed and validated against the tool's JSON
schema. no code runs. five nested metrics, lenient to strict: `json_valid`, `call_shape`, `name_match`, `schema_valid`,
`args_exact`.

`code_exec` completes a HumanEval function and scores unit-test pass@1. this one executes model
output, so it's off unless you set `KV_EXEC_BENCH_ALLOW_CODE_EXECUTION=1`. execution is in a subprocess
with a fresh temp cwd, a stripped env, a wall-clock timeout, and (on POSIX) CPU + address-space
rlimits. eval-grade isolation, not an adversarial sandbox. run it on throwaway/CI hardware, not a box
with secrets in the env.

## what it catches

the tool catalog is shared across requests, so a prefill press compresses it once and answers every
request from the compressed cache. that's where a dropped or garbled tool definition turns into an
invalid call. a single CPU box (AMD Ryzen 5 5500U, no GPU), Qwen2.5-0.5B-Instruct, the inline
`tool_call` set, `json_valid` (did it parse as a call?) vs `schema_valid` (is the call correct?):

| press             | json_valid (0.25→0.75) | schema_valid (0.25→0.75) |
|-------------------|:----------------------:|:------------------------:|
| no press (base)   | 1.00                   | 0.78                     |
| SnapKV            | 1.00 → 0.89            | 0.44 → 0.11              |
| Knorm             | 1.00 → 1.00            | 0.89 → 0.33              |
| ExpectedAttention | 1.00 → 1.00            | 0.56 → 0.33              |

for Knorm and ExpectedAttention the parse rate never drops below 1.00 while schema validity goes from
0.78 with no press to 0.33 at ratio 0.75. a parse-only metric never sees that. full grid + figures:
`scripts/make_figures.py results/results.csv`.

read it with these limits:

- **the string anchor does see it.** `name_substring` (does the gold tool name appear at all?) keeps
  0.22 of its baseline at ratio 0.75, averaged over the five presses; `schema_valid` keeps 0.20. it does lag at ratio 0.5 (0.60 vs 0.29).
- **n = 9 requests, one model, one run.** 0.78 → 0.33 is 7/9 → 3/9 (Fisher exact p = 0.15).
- **the numbers predate two scorer fixes.** the old scorer could take the inner `arguments` object of a
  broken call as "the call" (inflating `json_valid`), and could count `schema_valid` for a call to the
  wrong tool. `json_valid` also accepts any object, such as an echoed schema; `call_shape` is the new
  "is it a call at all" check. raw outputs were not kept, so the table is not rescored; the sweep now has `--raw-out`.
- **`code_exec` pass@1 = 0 says nothing about the model.** the old scorer pasted chat-style answers
  (prose + a fenced block) into the program verbatim, always a SyntaxError. Qwen reports
  [35.4 on HumanEval](https://qwenlm.github.io/blog/qwen2.5-llm/) for this model. fixed, not yet rerun.

## paper

a short writeup of this result lives in [`paper/`](paper/) (CPU-only study introducing the benchmark).
preprint (Zenodo): [10.5281/zenodo.20805561](https://doi.org/10.5281/zenodo.20805561).

## install

scorers and dataset builders are light (`pandas`, `jsonschema`). the runner pulls the model stack, and
kvpress pins `transformers<5.3`, so keep that in its own env:

```bash
pip install -e .            # scorers + tool_call dataset, enough for the tests
pip install -e ".[run]"     # adds kvpress + torch + transformers<5.3 for generation
```

## run

```bash
# tool_call, uncompressed baseline
kv-exec-bench tool_call --model Qwen/Qwen2.5-0.5B-Instruct

# tool_call under SnapKV at compression ratio 0.5
kv-exec-bench tool_call --model Qwen/Qwen2.5-0.5B-Instruct --press SnapKV --compression-ratio 0.5

# code_exec (executes model output; opt in, throwaway hardware)
KV_EXEC_BENCH_ALLOW_CODE_EXECUTION=1 \
  kv-exec-bench code_exec --model Qwen/Qwen2.5-0.5B-Instruct --limit 20
```

`--press` takes any kvpress press name (`SnapKV`, `StreamingLLM`, `Knorm`, `Random`, ...) or `none`.
`--device cuda:0` on GPU.

## from python

```python
from kv_exec_bench import build_tool_call_df, score_tool_call
from kv_exec_bench.runner import run

df = build_tool_call_df()
df = run(df, model="Qwen/Qwen2.5-0.5B-Instruct", press_name="SnapKV", compression_ratio=0.5)
print(score_tool_call(df))
```

the dataset is six columns (`context, question, answer_prefix, answer, task, max_new_tokens`); each
scorer takes the filled frame and returns a JSON-serializable dict keyed by task. swapping the inline
tools for BFCL/xLAM/ToolACE, or adding MBPP next to HumanEval, is a drop-in as long as you produce
those columns.

## tests

```bash
pip install -e ".[dev]"
pytest
```

scorer tests need no model or GPU; `predicted_answer` is supplied synthetically.

## license

Apache-2.0.
