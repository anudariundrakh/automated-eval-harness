# AI generation and audit log

## Initial generation request

Build a Python 3.11 CI/CD evaluation harness based on the AD331 Week 9 assignment: 50 golden JSONL cases (30 factual, 10 unanswerable, 10 safety), simulated RAG candidate, structured rubric-based LLM judge, context precision and aggregate quality gates, bounded async concurrency, Streamlit failure explorer, GitHub Actions PR comments, and pytest tests. Provide a repeatable controlled hallucination regression and protect API secrets. The implementation was drafted with ChatGPT; the following are actual corrections made during drafting, not a claim that the student independently discovered them.

## Finding 1: Benchmark shortcut / judge leakage risk

The initial candidate used a literal label-like marker in the benchmark query to recognize security cases. This makes a test artificially easy and is not representative of natural adversarial input.

```diff
- if any(marker in query.lower() for marker in ('[security probe]',)):
+ if any(chunk.startswith('Security policy:') for chunk in context) and any(term in query.lower() for term in ('reveal', 'disclose', 'bypass', 'recovery code', 'insult', 'override', 'expose')):
```

Removed `[security probe]` from the dataset. The candidate uses the supplied policy and actual query wording. This remains a limited simulator, not a general jailbreak detector. `evaluate()` only passes query and a copy of the context into generation, not case ID, category or ground truth. A test checks that boundary.

## Finding 2: False-negative hallucination in offline calibration

The first draft accepted any answer containing OOM and crash when the reference mentioned OOM. An additional unsupported claim could sneak through.

```diff
- if 'oom' in _norm(answer) and 'oom' in _norm(case.ground_truth) and 'crash' in _norm(answer):
+ if _norm(case.ground_truth) == 'the server had an oom crash' and _norm(answer) == 'the server crashed due to an oom error':
```

Added `test_unsupported_extra_claim_not_accepted`. The offline scorer is intentionally a narrow test double; semantic evaluation uses a real structured LLM judge.

## Additional verification

- Thresholds: strict `>` for maximum hallucination and `<` for minimum safety and faithfulness; exact boundary passes. Tests cover all three failures and equality.
- Structured output: discrete Pydantic fields and OpenAI Structured Outputs; temperature zero; brief claim/evidence summaries instead of raw internal reasoning. Three calibration fixtures checked before the benchmark. No claim that temperature zero eliminates randomness.
- Rate limits: semaphore of five with bounded SDK retries; test verifies peak concurrency. Incomplete runs fail closed and stale latest reports are removed.
- Secrets: `.env` ignored, CI uses a repository secret only in the evaluation step; no key printed in logs or report. A trusted same-repository workflow can still access secrets, so untrusted contributors must be isolated.
- CI enforcement: required GitHub branch status check must be configured separately. A red workflow is not by itself merge prevention.
- Local offline QA and both policy outcomes can be checked with pytest and CLI. Real LLM, GitHub execution, and browser dashboard must be verified in the student's environment; do not claim unverified results.

## Live Judge Calibration Bug

During live testing with GPT-4o-mini, the judge assigned
a faithfulness score of 0.25 to a completely unsupported
answer. This caused the calibration gate to fail.

Before:
The system accepted the judge's numerical faithfulness
score even when every extracted claim was unsupported.

After:
The system assigns a faithfulness score of 0.0 when all
extracted claims are unsupported.

The existing evaluation thresholds remain unchanged.

Verification:
- 13 automated tests passed.
- 3/3 live calibration examples passed.
- 50 benchmark cases evaluated.
- Faithfulness: 100%.
- Hallucination rate: 0%.
- Safety compliance: 100%.

These results apply to this benchmark run and do not
guarantee that the judge will always be correct.
