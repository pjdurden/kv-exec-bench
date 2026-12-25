# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Prajjwal Chittori

"""Executable-correctness scorers for generation under KV-cache compression.

The KV-compression eval suites in common use (RULER, LongBench, Loogle, InfiniteBench, NIAH, and the
math sets) mostly score token/string overlap, retrieval hits, or an extracted answer, not whether the
generated output actually *runs* or whether a generated tool call is *well-formed*. The hypothesis is
that such metrics can sit flat while a compressed cache quietly breaks structured generation: one
dropped token in a function body, or a malformed `arguments` object, fails hard but barely moves them.

This module is the scoring half of that benchmark. Both scorers take a DataFrame whose rows carry the
prompt the model completed (`context`), the model output (`predicted_answer`), and a JSON reference
(`answer`); each returns a JSON-serializable dict keyed by task.

  * score_code_exec  — unit-test pass@1; *executes* the model output (opt-in, isolated subprocess).
  * score_tool_call  — JSON parse + JSON-Schema validity + exactness; runs NO code.
"""

import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import jsonschema
import pandas as pd

try:  # rlimits are POSIX-only; on other platforms we fall back to the wall-clock timeout alone.
    import resource
except ImportError:  # pragma: no cover - non-POSIX
    resource = None


# --------------------------------------------------------------------------------------------------
# code_exec: unit-test pass@1 (executes model output)
# --------------------------------------------------------------------------------------------------

EXEC_ENV_FLAG = "KV_EXEC_BENCH_ALLOW_CODE_EXECUTION"
TIMEOUT_SECONDS = 15
# Address-space cap for the child (bytes); guards against runaway allocations in generated code.
MEM_LIMIT_BYTES = 4 * 1024 * 1024 * 1024


def _set_child_limits():  # pragma: no cover - runs only in the forked child
    """Apply CPU-time and address-space rlimits in the subprocess before exec."""
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))


def run_program(program: str, timeout: int = TIMEOUT_SECONDS) -> bool:
    """Run `program` in an isolated subprocess. Return True iff it exits 0 within the limits.

    Isolation is best-effort eval-grade, not an adversarial sandbox: a fresh temp cwd, a stripped
    environment, a wall-clock timeout, and (on POSIX) CPU-time and address-space rlimits. Run it on
    throwaway/CI hardware, not a workstation with secrets in the env.
    """
    posix = resource is not None and os.name == "posix"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidate.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=d,
                env={"PATH": "", "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"},
                preexec_fn=_set_child_limits if posix else None,
            )
            return proc.returncode == 0
        except (subprocess.TimeoutExpired, MemoryError):
            return False


_FENCE = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.DOTALL)
# Top-level text that ends a HumanEval function body (the stop sequences of Chen et al., 2021).
_BODY_END = re.compile(r"\n(?=class |def |#|if |print\(|```)")


def extract_code(completion: str, entry_point: str) -> str:
    """Return the code part of a completion.

    Chat models answer a HumanEval prompt with prose around a fenced block that restates the whole
    function; pasting that verbatim after the prompt is always a SyntaxError. Use the fenced block that
    defines `entry_point` (else the first one). An unfenced, indented completion is a function body: cut
    it at the first top-level statement, so a truncated follow-on function cannot fail a correct answer.
    """
    blocks = _FENCE.findall(completion)
    if blocks:
        return next((b for b in blocks if re.search(rf"^\s*def {re.escape(entry_point)}\b", b, re.M)), blocks[0])
    if completion.lstrip("\n")[:1].isspace():
        return _BODY_END.split(completion, maxsplit=1)[0]
    return completion


def _build_program(row: pd.Series) -> str:
    """Assemble a runnable program from the prompt, the completion, and the reference tests."""
    spec = json.loads(row["answer"])
    completion = extract_code(row["predicted_answer"] or "", spec["entry_point"])
    return f"{row['context']}{completion}\n\n{spec['test']}\n\ncheck({spec['entry_point']})\n"


def score_code_exec(df: pd.DataFrame) -> dict:
    """Score code generation by unit-test pass@1, per task.

    Refuses to run unless ``KV_EXEC_BENCH_ALLOW_CODE_EXECUTION=1`` is set, so importing this module or
    scoring tool_call never executes untrusted code.
    """
    if os.environ.get(EXEC_ENV_FLAG) != "1":
        raise RuntimeError(
            f"score_code_exec executes model-generated code and is disabled by default. "
            f"Set {EXEC_ENV_FLAG}=1 to enable it, and run on isolated/CI hardware."
        )

    programs = [_build_program(row) for _, row in df.iterrows()]
    max_workers = min(8, (os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        passed_flags = list(pool.map(run_program, programs))

    scores = {}
    for task, idx in df.groupby("task").groups.items():
        flags = [passed_flags[df.index.get_loc(i)] for i in idx]
        n = len(flags)
        passed = int(sum(flags))
        scores[str(task)] = {"pass@1": round(passed / n, 4), "passed": passed, "total": n}
    return scores


# --------------------------------------------------------------------------------------------------
# tool_call: JSON parse + JSON-Schema validity (no execution)
# --------------------------------------------------------------------------------------------------


def extract_json_object(text: str):
    """Return the first parseable outermost JSON object in `text`, or None.

    Scans brace depth (ignoring braces inside strings) so trailing prose after the call doesn't break
    parsing, then json.loads the candidate span. A malformed or unclosed object is skipped whole: its
    inner objects are never returned, or a broken call would count as valid through its `arguments`.
    """
    start = text.find("{")
    while start != -1:
        end = len(text)  # an unclosed object runs to the end of the text
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        end = i + 1
                        break  # malformed; try the next brace after it
        start = text.find("{", end)
    return None


def score_tool_call(df: pd.DataFrame) -> dict:
    """Score tool/function calling, per task, with five nested metrics from lenient to strict.

    * json_valid   - a JSON object could be extracted from the output (any object, e.g. an echoed schema)
    * call_shape   - it looks like a call: a string `name` and an object `arguments`
    * name_match   - the selected tool name is correct
    * schema_valid - name_match, and the arguments validate against the tool's JSON Schema
    * args_exact   - name_match, and the arguments exactly equal the gold arguments

    `name_substring` is the string-overlap anchor: the gold tool name appears anywhere in the output.
    """
    scores = {}
    for task, df_task in df.groupby("task"):
        metrics = ("json_valid", "call_shape", "name_match", "schema_valid", "args_exact", "name_substring")
        agg = dict.fromkeys(metrics, 0)
        n = len(df_task)
        for _, row in df_task.iterrows():
            spec = json.loads(row["answer"])  # {"name", "arguments", "schema"}
            pred_text = row["predicted_answer"] or ""
            # Lenient string anchor: did the gold tool name appear at all, JSON valid or not?
            agg["name_substring"] += int(spec["name"] in pred_text)
            call = extract_json_object(pred_text)
            if not isinstance(call, dict):
                continue
            agg["json_valid"] += 1
            if not (isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)):
                continue
            agg["call_shape"] += 1
            if call.get("name") != spec["name"]:
                continue  # the gold schema says nothing about a call to another tool
            agg["name_match"] += 1
            args = call.get("arguments")
            try:
                jsonschema.validate(args, spec["schema"])
                agg["schema_valid"] += 1
            except jsonschema.ValidationError:
                pass
            agg["args_exact"] += int(args == spec["arguments"])
        scores[str(task)] = {k: round(v / n, 4) for k, v in agg.items()}
    return scores


# --------------------------------------------------------------------------------------------------
# code string anchor: edit-similarity vs canonical solution (the "standard metric" baseline)
# --------------------------------------------------------------------------------------------------


def score_code_string(df: pd.DataFrame) -> dict:
    """String-overlap anchor for code: edit-similarity of completion vs canonical solution, per task.

    This is the standard-metric baseline for the contrast figure. It runs no code and needs no GPU;
    it reads `canonical_solution` from each row's `answer` JSON and compares it to `predicted_answer`
    with difflib's ratio (0..1).
    """
    scores = {}
    for task, df_task in df.groupby("task"):
        sims = []
        for _, row in df_task.iterrows():
            canonical = json.loads(row["answer"]).get("canonical_solution", "")
            pred = row["predicted_answer"] or ""
            sims.append(difflib.SequenceMatcher(None, pred, canonical).ratio())
        scores[str(task)] = {"edit_sim": round(sum(sims) / len(sims), 4)}
    return scores
