# Public coding-trajectory source audit

At the time of this historical audit, the approved private corpus had seven components across three training
families, all from one repository. Public trajectories can broaden the source
pool, but none of the sources below has been admitted to training. This audit
measures actual files and tokenizer lengths rather than treating a publisher's
success label or dataset size as reproduced quality.

## Sources and bounded downloads

| Source | Pinned revision | Local audit data | Initial disposition |
| --- | --- | --- | --- |
| [SWE-Gym OpenHands SFT](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories) | `4aaa5a4a4b5861f4799d2336908760c190ac3b17` | Entire 491-row release, 10,379,409-byte parquet; LFS SHA-256 checked | Useful reference; XML actions and missing per-task metadata prevent direct native import |
| [NVIDIA Nemotron SWE v1](https://huggingface.co/datasets/nvidia/Nemotron-SWE-v1) | `0fe17a965b297a9c943a59050a14c42d5f0083ce` | Exactly 2,097,152 initial bytes; 9 complete rows, final partial line excluded | Prioritize a reviewed structured-call pilot; sampled histories too long and outcomes unqualified |
| [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | `08e109b4a59eaeebf80e4675cd125d42e7ac99a4` | Metadata/card only | Retain as alternate; do not download every tool/XML/ticks variant |

All source files, metadata, licenses/cards and raw audit evidence are under
ignored `data/private/public-source-audit-20261129` in the separate training
repository. They are datasets, not new model weights. No full NVIDIA11GB file,
new model, task image or production service was downloaded/changed. The
[SWE-smith asset documentation](https://swesmith.com/getting_started/assets/)
describes repository environments and expert trajectories; reproducing those
environments is separate work, not established by inspecting the dataset card.

The OpenHands and SWE-smith HF metadata declare MIT. NVIDIA declares CC-BY-4.0
with subset licenses and supplies per-row license fields. Preserve attribution
and review the original repository content and teacher/source terms before
admission. These are publisher declarations, not a complete rights or outcome
review. Counts in dataset-card prose, card split metadata and current file
inventory can differ; the pinned receipts distinguish them.

## Measured OpenHands limits

All491histories were tokenized without truncation using both pinned local
MiMo and Qwen tokenizers and selected templates. No weights were loaded.

| Training context | Histories fitting, MiMo | Histories fitting, Qwen |
| --- | ---: | ---: |
| 4,096 | 8 | 8 |
| 8,192 | 45 | 45 |
| 16,384 | 243 | 243 |
| 32,768 | 442 | 442 |
| 65,536 | 485 | 485 |
| 98,304 | 491 | 491 |

Median lengths are16,425/16,426tokens; the maxima are85,489/85,492.
The current4096-token training configuration cannot consume most of these
complete histories. A98k inference context does not establish training fit.
Do not silently truncate them or increase training context before actual
hardware memory/kernel qualification.

The artifact contains only a `messages` column: actions are function/parameter
XML inside assistant content, results are user messages and tool instructions
are embedded in the system text. It has no separate instance-ID, tool-schema
or test-receipt columns. It is not an unchanged Hermes JSON-tool trajectory.
There are198duplicate first-user messages among491rows: at least those repeated
requests must remain in the same family. This is a leakage warning, not a
complete semantic deduplication method. Never randomly split these rows and
call the result unseen task evaluation.

[Full file audit](../reports/public-openhands-admission-audit.json).

## Structured NVIDIA preview

The9complete prefix histories have original JSON tool calls and schema entries
for `execute_bash`, `str_replace_editor`, `think` and `finish`. They are an
initial prefix, not a random or representative sample of the full dataset.
The original HTTP206 range and exact prefix hash are retained locally.

The source uses JSON strings for arguments and `id` on tool results rather
than `tool_call_id`. Raw Qwen rendering rejects the string arguments. A
separately disclosed length preview decodes argument strings to objects;
pairing inspection reads the existing result-ID alias without inventing IDs.
The histories end in an unreturned `finish` action: this is an explicit source
terminal convention, while our validator requires paired calls. Do not add a
fake tool result just to make a row pass. Initial strict-format failures remain
preserved privately alongside the corrected interpretation.

With decoded arguments, the preview spans roughly29k–65kMiMo tokens and
30k–66kQwen tokens. None fits4096; only one fits32768. The preview has thought-tool
content requiring review under the no-hidden-reasoning rule. Its top-level
fields have no resolved/test-result receipt; `used_in` is not proof of a
correct final patch. No original task environment or tests were executed here.

[Prefix structural/length audit](../reports/public-nemotron-prefix-audit.json).

## Direction for the training pilot

Keep the seven approved native components as Gitea/workspace anchors. Public
local-coding trajectories do not establish correct upstream issue, personal
fork, commit or PR behavior in the owner's configured forge.

For broader source data, review a bounded NVIDIA subset first because it
already preserves structured calls, schemas and source identifiers. Resolve
original task/base/family identity, inspect actual tests/final files, preserve
source attribution and exclude hidden reasoning before approval. Any source
representation conversion needs explicit provenance and validation; source
OpenHands calls must never be relabeled as executed Hermes calls.

Choose between independently reviewed, self-contained short components and a
qualified longer-context training configuration from actual receiving-PC
measurements. Neither route is yet qualified. Avoid a bulk import, a blind
context increase or more tiny-model mechanics runs as substitutes for better
data and real hardware qualification. Use fresh independent behavioral tasks
for any resulting adapter/GGUF comparison.

## Reproduce the audits

No download occurs in the audit scripts. Work from the exact local files and
metadata at the revisions above, with tokenizer snapshots already available.
Use fresh output filenames; existing reports are preserved.

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/audit_openhands_source.py \
  data/private/public-source-audit-20261129/SWE-Gym--OpenHands-SFT-Trajectories \
  /path/to/new-openhands-audit.json
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/audit_nemotron_source_prefix.py \
  data/private/public-source-audit-20261129/nvidia--Nemotron-SWE-v1 \
  /path/to/new-nemotron-prefix-audit.json
```

Obtain OpenHands `data/train.success.oss-00000-of-00001.parquet` from the pinned
HF revision, save it as `sample.parquet` and verify SHA-256
`ea4bf37de020e165c5210bedddeef523d8834a89a35a8c65fec24f76f0eae4f1`.
For NVIDIA, request only `bytes=0-2097151` of pinned `data/r2e_gym.jsonl`, require
HTTP206 and preserve the range receipt plus `prefix.jsonl.partial`.
The prefix SHA-256 is
`2ebe838af735bb844443170eac1043569b423c5362a73a7a186af7e5b489437f`.
The companion `prefix-receipt.json` records revision, bytes, SHA-256,
`complete_prefix_rows: 9` and the actual content-range. These source checks
are admission evidence only and do not bypass the normal reviewed-data gates.


The [first structured candidate review](public-pyramid-candidate.md) now
reconstructs a Pyramid parser patch from actual source replacements and
executes the exact original13parser tests in a minimal offline fixture. It
fixes the stated example, but the source's broader configuration failure and
full-framework semantics remain unqualified. The whole trajectory stays out
of training. This confirms why publisher labeling and narrower green tests
cannot replace independent source/outcome review.


The subsequent [original-task join and upstream regression](../reports/public-pyramid-task-join.json)
resolves the first candidate's provenance by exact base/fix parent identity.
Its targeted changed test is a genuine before/after regression, while the
source's broader failure also appears in the original publisher's expected
status map. Review against known task/environment baselines rather than
assuming any red test was caused by the actor. Full native environment
qualification and the observed empty-value behavior difference remain
unresolved; no public source row was admitted.

A later [Hydra errors-module expert record](../reports/curated-hydra-pickle-component.json) uses only public first-user task metadata as a lead, then independently reproduces the pinned upstream bug/fix and captures new native actions. It does not import any OpenHands assistant output, XML trajectory or publisher success claim. The current reviewed corpus has12components across5training families; the audit counts above remain historical.
