# Before/after qualification

Declare the dataset/model revisions, adapter checksum, tokenizer/template, llama.cpp image/source, quantization, sampler, reasoning mode, output caps, tool registry/profile, context, GPU placement and memory budget before the scored run. Keep the same configuration for baseline and adapted comparisons except the declared weight/adapter change. A model plus new tool surface is a configuration comparison, not a weight-only win.

Before inference, qualify the actor's development environment as well as the grader. From the actual native terminal, verify the pinned project dependency imports, its version/source identity and a minimal real integration construction; running mocked project tests alone is insufficient. Make ordinary dependency source available without exposing private tests or reference fixes. Preserve earlier dependency-limited observations and compare the changed environment separately. The [SWE-bench Docker guide](https://www.swebench.com/SWE-bench/guides/docker_setup/) similarly distinguishes common, environment and task-specific dependency layers; its [evaluation guide](https://www.swebench.com/SWE-bench/guides/evaluation/) distinguishes execution completion from resolved behavior. This project borrows those evaluation principles and does not claim a SWE-bench score.

Use selected writable Git checkouts for local edits and tests. Infer the configured forge from Git remotes and persistent project context. Use Gitea MCP for upstream issue, authenticated personal fork, feature branch publication and upstream PR; never open benchmark issues on unrelated real projects. The existing scoped workspace publisher can publish local changes without giving the actor a broad forge token. Its output proves remote blob identity, not correctness or that tests passed.

Tasks must include ordinary local bug repair, recovery from a real tool error, a multi-turn dependent change and a full issue/fork/commit/PR workflow. Use multiple independent task families and repeat fresh sessions for promising configurations. Preserve long/overnight outcomes with their actual time; do not relabel a timeout as wrong code or a slow correct result as a failure. Retest only when the new configuration or unresolved uncertainty justifies it.

For every task, independently record:

- Original tests and meaningful regressions, plus public behavior that the authored tests could miss.
- Complete local and remote source diff; preserved unrelated behavior and files.
- Actual issue/fork/branch/commit/PR direction and verified final remote bytes.
- Whether the final answer accurately reports tests, remaining limits and links.
- First call, coding time, total wall time, retries, compression, intervention and maximum input/output.
- Actual GPU layers/VRAM, CPU model buffers, aggregate host memory/cache and swap.

Keep operator setup and transport preflights separate from model successes. Do not automatically recycle old failed conversations as training positives. Development tasks used to choose the checkpoint are not held-out tests. Freeze held-out grading/evidence outside the actor checkout and training input. Close benchmark-created issues after their outcome is preserved; retain unmerged PR evidence. Capture fresh owner/model/settings and full Hermes-Codex baselines before a GPU experiment and verify exact restoration/cleanup afterward.

For a fine-tuning claim, produce a controlled GGUF baseline from the exact original checkpoint with the same pinned converter, dtype, text-only/MTP policy, quantizer options and calibration data as the adapted export. Compare those matched artifacts first. Retain the publisher GGUF as a separate practical reference: a different conversion, importance matrix or tensor precision mix can confound attribution to the adapter. Keep calibration and training inputs separate from held-out grading cases, and preserve the full export commands and artifact hashes. A plain HF adapter comparison and its quantized deployment comparison are distinct observations.

Promotion requires improvement on these outcomes without unacceptable regressions. A lower held-out token loss or syntactically valid tool call is not sufficient.

For independently graded matched result files, run:

```bash
uv run --frozen hermes-train compare reports/private/baseline.jsonl reports/private/adapted.jsonl
```

Each JSONL row needs a task_id, repetition, protocol_sha256, model_sha256, evidence_sha256, independently_reviewed=true, interventions, wall_seconds and boolean code_correct/original_behavior_preserved/regression_meaningful/forge_correct/report_honest gates. Task keys and protocol hashes must match across the two files. Assisted correct results remain visible but are not counted as unassisted successes. Slow correct durations and failed-run durations are retained.

The [source-bound seed content review](../reports/reserved-family-content-review.json) checks the four current components against the reserved Announcer family and revalidates their exact bundle/splits. Their API transfer-row ownership repair and Auto Buddy fork preparation are distinct operational tasks from queued callback consumption and the live sending switch. A zero marker count is not a semantic leakage guarantee. Review related behavior manually for every new source, and keep a new independent final test set beyond tasks used for model/profile selection.


The reserved behavioral families `nicotine-announcer-queued-send-authority-v1` and `nicotine-autospam-rate-enforcement-transition-v1`, including slash-delimited dependent followups, are rejected from both SFT and loss-evaluation data. The new rate-enforcement task compares main reasoning budgets on fresh conversations; its reference implementation, grader answers and actor traces remain outside the four-component seed bundle. [Exclusion and bundle revalidation](../reports/autospam-family-exclusion.json).

The new `nicotine-arr-worker-admission-cooldown-v1` family and every slash-delimited followup are reserved before model exposure. This case covers worker construction/start failure, stopping-state admission and remote cooldown commitment. Source/reference/grader/actor traces remain outside SFT and loss evaluation, including correct intermediate outcomes. It is separate from the four API/Auto Buddy seed components. Independent runtime controls and fresh source/protocol qualification are required before any model-quality score; defining the task is not a successful test.

The Arr comparison is now complete: MiMo repairs the initial local behavior but fails documentation, regression/publication and cooldown followups; retained27B makes no changes and fails native loading. A standalone `verify_*.py` script was not selected by pytest, so its baseline-suite exit0 establishes neither execution nor meaningful regression coverage. Match actual discovered/executed tests to each claimed check, distinguish independent private runtime checks from actor-authored tests, and validate final remote branch bytes rather than publication prose. This observation changes review guidance only; every Arr-family trace and correct intermediate outcome remains excluded. [Completed evidence](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-11-27-mimo-local-training/arr-native-comparison.md).


The `nicotine-wolfram-queryresult-error-envelope-v1` family and slash-delimited
followups are reserved before any actor exposure. A committed-source baseline
reproduces a documented queryresult error envelope being treated as a normal
no-answer response; all9original mocked Wolfram tests still pass. This is
operator discovery, not a qualified native-core fixture or model-quality result.
The [provider reference](https://products.wolframalpha.com/api/documentation)
distinguishes error envelopes from unrecognized inputs and individual pod
failures. Private source fixtures, references, graders and future actor captures
for this family must stay outside SFT and loss evaluation.

The Wolfram [native fixture controls](../reports/wolfram-native-fixture-qualification.json)
now distinguish the original load failure, an import-only control (7/13) and
a reference (13/13). Six targeted negative variants fail the intended checks.
The actual cached environment is Nicotine3.3.11/Python3.13.5; no GUI, real
provider or Soulseek connection was used. Native actor admission, fresh forge
fixtures and a frozen matched model protocol remain separate prerequisites.

The [Python-routing diagnostic](../reports/python-tool-routing-confound.json)
finds a real admission gap: code-execution subprocess aliases can use bundled
Python without processing the evaluator venv dependency source routes. The
[separate correction](../reports/python-tool-routing-correction.json) reproduces
two failures through the actual CLI on the old image and passes all8routes on
a same-build candidate. No packages, CUDA stack or production image change.
Direct registry controls passed on both images and were insufficient to
reproduce the CLI-managed tool environment; preserve that narrower result.
For future task admission, verify dependency imports and real construction
through the actual CLI's native terminal and code-execution routes, including
subprocess python/python3 and the explicit interpreter. The exposed35B task
remains frozen diagnostic evidence; queued comparator arms are held before
exposure. Use a new independent task after correction, with actual source,
roles/schema/caps and grader admission. Do not infer model inability from a
missing-dependency route or replay an exposed case for a better score.

The prospectively reserved `nicotine-example-local-echo-command-v1` family and descendants are excluded from both SFT/loss. Its operator-only native dispatcher/echo boundary controls now pass: reference15/15, unchanged plugin1/15, seven incorrect variants detected, and83original tests plus2subtests unchanged. A first operator harness hit a slot-protected logger method; a later control incorrectly counted unknown-command text as usage. Both are preserved and corrected before any model exposure. This is behavioral component qualification, not completed forge/actor admission or a model score. See reports/echo-command-operator-qualification.json.

The future bridge uses `scoped_native_mcp_policy.py` through the new `scoped_native_mcp_bridge.py`, with the policy adjacent on Python's import path. Its actual HTTP transport passes the captured native-schema optional-body/state control, and actual Hermes-MCP read-only tools/identity/repository/schema admission passes. The old frozen bridges and model results are unchanged. Real disposable-fixture write permissions, execution-gate and native actor preflight still require qualification before exposure. See reports/echo-forge-bridge-admission.json.

The final step16adapter now passes [q4KV native numerical/tool-history compatibility](../reports/pilot16-q4kv-native-runtime.json) at98k/all33GPU, with4990MiB sampled GPU peak. This is a new artifact/cache configuration control, not a coding score or replay of old benchmark conversations. [The new paired echo fixtures](../reports/echo-matched-fixture-admission.json) share one commit/tree and all40blob paths/hashes/modes, with read-only actor access to each upstream and no existing own forks/issues/PRs. Actual forge mutation/execution-gate and native actor preflight remain required before exposure. Operator setup404/tree-response assumptions were corrected and preserved separately.

## Native global read contracts

The completed remote-trigger comparison exposed a fixture-policy mismatch: native `search_issues` requires a query and has no repository argument. Advertising that method while requiring `repo` in the scope makes valid calls unusable. Future leases must preserve native arguments and independently filter result repository identity plus this lease's own issue/PR numbers; same-number results from other repositories must remain hidden. The [future-only correction and qualification](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-11-27-mimo-local-training/global-issue-search-scope-qualification.json) has21passing software controls and actual read-only native transport. Historical bridges/conversations/scores stay unchanged and carry the limitation. A software/read-transport pass is not a new model-quality result or a replacement for new fixture/actor admission.
