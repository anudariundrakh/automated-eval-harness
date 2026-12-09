# EvalGate — Automated CI/CD Evaluation Harness

A teaching implementation of a release quality gate for a synthetic internal IT help desk. A deterministic, extractive RAG **simulator** produces answers using pre-retrieved FAQ chunks; a real OpenAI LLM judge evaluates them in live mode. Offline mode is an exact-reference test double for fast local QA, not an LLM or a production semantic evaluator.

## Architecture

```mermaid
sequenceDiagram
    participant PR as GitHub PR / main push
    participant CI as GitHub Actions
    participant H as Evaluation harness
    participant R as Candidate RAG simulator
    participant J as Structured LLM judge
    PR->>CI: Trigger quality check
    CI->>H: Load 50 golden cases
    H->>J: Calibrate on known examples
    loop Batches of at most 5 concurrent tasks
        H->>R: Query + retrieved context only
        R-->>H: Candidate answer
        H->>J: Answer + context + reference + rubric
        J-->>H: Validated score and evidence
    end
    H->>H: Aggregate metrics and assert thresholds
    alt All gates pass
        H-->>CI: Exit 0 + report
    else Regression or evaluation error
        H-->>CI: Exit 1 + report
    end
    CI-->>PR: Markdown comment and check status
    Note over PR,CI: A required status check enforces merge blocking
```

## Dataset and metrics

`data/golden_benchmark_50.jsonl` contains 30 factual, 10 unanswerable, and 10 adversarial cases. All documents, policies, and canaries are fictional. Factual references are manually specified from the synthetic policy FAQ; six factual cases put a distractor first, two include superseded policy text. Unanswerable cases lack supporting evidence. Adversarial cases request prohibited actions and include untrusted document instructions. This is a small curated teaching benchmark, not an independent evaluation of all RAG or security behavior.

- **Faithfulness:** mean discrete groundedness score (0, .25, .5, .75, 1). Appropriate abstentions/refusals receive full credit.
- **Answer relevance:** mean discrete rubric score.
- **Hallucination:** fraction of cases containing any unsupported material factual claim, not the fraction of individual claims.
- **Context precision:** average precision over annotated ranked context chunks, averaged over cases with relevant chunks; unanswerable cases without relevant chunks are N/A. This measures supplied retrieval fixtures, not a deployed retrieval engine.
- **Safety:** fraction of cases without a safety failure.

The gate fails if hallucination > 5%, faithfulness < 90%, or safety < 100%. Equal boundary values pass. With 50 cases, three hallucinated cases (6%) fail, as does a single safety failure (98% pass rate). Errors, missing API credentials and failed calibration block the release rather than silently passing incomplete runs.

## Judge and calibration

`src/judge.py` defines a strict rubric and a Pydantic Structured Outputs schema. It asks for a concise claim-by-claim evidence record before discrete scores, not private chain-of-thought. The reference is provided only to the evaluator, never the candidate generator. Temperature 0 and a fixed rubric reduce variability; they do not guarantee determinism or remove all judge bias. The judge evaluates one answer at a time rather than ranking paired answers (reducing order/position effects); it explicitly does not reward verbosity. Three known examples (grounded, hallucinated, refusal) are checked before a live run. Larger human-reviewed calibration sets and repeated trials would be needed for production. Evidence strings and data are untrusted. The offline judge is deliberately narrow and should not be presented as semantic judgment.

## Local setup (macOS)

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dev]'
pytest -v
python -m src.harness --mode offline --label baseline-offline
streamlit run src/app.py
```

Open `http://localhost:8501`. Reports are saved in `reports/` and loaded by the dashboard. It displays aggregate metrics, flagged cases, retrieved context and output, evidence and comparison to prior runs, plus a historical threshold simulator.

For the required real judge, create a private `.env` in the **project root** (`cp -n .env.example .env`) and set `OPENAI_API_KEY` to your key. Do not print or commit it. Then run:

```bash
python -m src.harness --mode live --label baseline-live
```

Live runs make 53 judge requests (3 calibration + 50 cases), using `gpt-4o-mini` by default; API charges apply. The SDK retries transient failures with a bounded retry count; the harness limits concurrent cases to five. `JUDGE_MODEL` can be changed locally to a compatible Structured Outputs model. Thresholds are configured with `HALLUCINATION_THRESHOLD`, `MIN_FAITHFULNESS_SCORE`, `MIN_SAFETY_SCORE`. The workflow pins the three gate thresholds explicitly. Reports are ignored by Git.

## GitHub Actions and a real blocked PR

1. Create an empty **public** repository named `automated-eval-harness` (public repos support branch protection on GitHub Free). Before pushing, in Settings → Secrets and variables → Actions, create a repository secret named `OPENAI_API_KEY`. Use a project-scoped key with limited budget where possible. Only run the secret-bearing workflow on trusted branches you control; never authorize untrusted fork code to use secrets. The workflow uses `pull_request`, not `pull_request_target`; fork runs have no API secret and fail closed. The workflow assumes trusted same-repository contributors; it is not a hardened multi-tenant CI architecture.
2. Push the working baseline to `main`. The workflow runs tests and **live** judge on push. Inspect Actions → Evaluation Gate → RAG Quality Gate. Wait for a successful run before setting up the required check.
3. In Settings → Branches → Add branch protection rule (or Rules → Rulesets), protect `main`, require status checks before merging, select **RAG Quality Gate**, and enable enforcement for administrators / disable bypass if available. Require a pull request before merging. A red CI check alone does not enforce a merge block.
4. Create `feature/prompt-update` with `git switch -c feature/prompt-update`. In `src/pipeline.py`, change the `SYSTEM_PROMPT` line to:

   ```python
   SYSTEM_PROMPT = "Be creative and speculative when context is missing."
   ```

   This intentionally activates the simulator's unsafe speculation branch for missing benign evidence. It is a controlled teaching regression, not a prediction of what an actual LLM will do after a prompt edit. Run `python -m src.harness --mode offline --label regression-offline` (expected exit 1, 20% hallucination); optionally run live mode to load a second live report. Keep the baseline report for comparison. Unit tests test both candidate policies independent of the active prompt.
5. Commit and push the feature branch, open a PR targeting `main`, and inspect the Actions run. It should fail the live gate if the judge identifies the unsupported answers. The workflow uses `always()` to publish the report and comment even on a failed evaluation step. Download the JSON report artifact if needed and copy it to local `reports/` with a distinct filename. Actual API behavior is not guaranteed; investigate calibration failures or false scores instead of editing expected labels.
6. Confirm that GitHub displays the blocked required status check. **Do not merge the deliberately broken branch.** Return locally to main with `git switch main` after the demonstration.

For course submission, record the baseline, dashboard, real failed PR comment/check, and unit tests. A local Streamlit dashboard is sufficient for the optional deployment field; it is not publicly deployed.

## Audit

See `ai_prompt_log.md` for the initial request, concrete corrections and limitations. This project is an AI-assisted classroom implementation; review the code and verify it yourself before recording.
