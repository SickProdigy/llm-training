# Importing real tool conversations

`stage-trajectory` creates one **pending**, unapproved JSONL record from an actual OpenAI-compatible request history and a separately captured final assistant answer. It reads local files; it does not call a model, access a forge or approve an outcome.

```bash
uv run --frozen hermes-train stage-trajectory \
  /private/capture/request.json /private/capture/final.txt \
  data/private/candidates/task-001.jsonl \
  --id task-001 --task-group independent-task-family \
  --permission 'Owner-authorized private training; check applicable model and source terms'
```

Use the request immediately preceding that final answer, with its actual tool definitions and complete message history. The input is not an SSE response or a console log. Establish the request/final pairing from the session or recorder before importing it. Source checksums make later changes detectable; they do not prove that the files belong together.

The importer decodes stringified function arguments, checks tool schemas and call/result pairing, excludes separate hidden-reasoning fields and rejects reasoning tags embedded in assistant text. It rejects detected credentials and refuses an existing output. Unknown message metadata is omitted. It does not rewrite executable arguments, anonymize repositories, repair truncated histories or promise comprehensive secret detection.

Before approval, independently inspect:

- Source permission and model/teacher terms, including any code quoted in results.
- Complete history and final-answer provenance. Compaction can omit earlier requirements even when the remaining call IDs are consistent.
- Actual code, preserved original behavior, meaningful regressions and target-runtime integration results. Passing mocks or an agent's own success claim are insufficient.
- Actual upstream issue, personal fork, branch/commit and upstream PR where requested, using forge readback and source correspondence.
- Accuracy of the final answer, absence of hidden reasoning/credentials and absence of private held-out grader answers.
- Task-family membership. Every follow-up and correction from the same development problem stays in the same family; it cannot become an independent held-out task.

A failed workflow remains unapproved. A later assisted correction must be labeled as assisted development data and independently rechecked; it does not change the earlier autonomous score. Do not approve a whole history merely because its final documentation turn succeeded while the underlying patch remains wrong.

Approved records require a named reviewer, passing independent checks with evidence SHA-256 values, and `review.content_sha256` equal to `hermes_training.data.digest(payload(record))`. The normal `validate`/`prepare` commands reject pending candidates. Store raw captures, candidates and review evidence in ignored private directories; only sanitized aggregate reports belong in Git. Review records separately before using `prepare` to split whole task families.

## Match completion claims to actual receipts

Review each completed-action claim against the matched tool call and its actual result, not the assistant's narration or a file read showing the desired code. Keep these states distinct:

- **Proposed:** a call or plan without a matching result does not establish execution.
- **Staged:** an approval-pending memory/skill operation is not saved or applied.
- **No change:** an explicit `no_change: true` or “No write performed” result is not a mutation, even when the same receipt says `success: true` or lists `files_modified`.
- **Written:** a patch/file-write receipt reports a mutation; independently inspect the actual diff/source and requested scope before calling it a correct implementation.
- **Verified:** a test result or forge readback establishes only the behavior/object/revision it actually checked. A later edit needs corresponding verification; an earlier green run does not prove the new state passes.

Preserve the latest observed failure or incomplete result for each relevant test command. A proposed assertion change is not a fixed test until an appropriate rerun establishes it. Distinguish a failed clone/push from successful fork creation and from changing the existing checkout's remote. Treat unknown command effects as unknown; absence of a recognized patch is not proof that no writes occurred.

Keep user intent separate from the actor's implementation hypothesis. A summary must not turn “prevent stale queued sends” into a user requirement to track unrelated file-transfer status. Keep original local versus forge tool provenance, and do not assign a traceback/error cause to a different test when its details are missing or elided. Approval hashes bind the reviewed content; they do not make these claims true automatically.

The separate [checkpoint study](https://gitea.rcs1.top/sickprodigy/llama.cpp/src/branch/main/evaluations/2026-11-27-mimo-local-training/checkpoint-evidence-pair.md) found both model hallucinations and an initial mechanical no-op classification bug. Its corrected ledger is an evaluation probe with explicit source boundaries and a qualified producer/schema, not a general factual validator or prerequisite for importing data here. Both study families and their children remain excluded from SFT/loss. No failed study output is approved by this guidance, and the four existing reviewed seeds are unchanged.

## Token admission is a separate gate

Structural validity does not mean a conversation fits training. The actual pinned MiMo tokenizer measures60,486 tokens for the imported documentation-stage history after removing hidden reasoning. Its first two messages plus32 tool schemas already consume13,131 tokens. The older API coding candidate consumes39,622 tokens. All exceed the proposed4,096-token starting training window. See the [length audit](../reports/real-trajectory-length.json).

The corrected runner explicitly counts flat `input_ids` with truncation disabled, including actual tool definitions, and rejects oversized examples before loading model weights. An earlier guard incorrectly counted the two fields of the returned `BatchEncoding`; no real model training occurred with that guard. Tiny optimizer smokes remain scoped to their recorded trainer hashes; the changed runner now passes fresh tiny masked-Qwen and completion-mode GPT-2 optimizer/resume checks.

Collect short, complete task-focused demonstrations with a faithfully recorded necessary tool set and enough real input/result context. If a different tool set or context is used, label that configuration rather than presenting it as the unchanged32-tool Hermes workflow. Alternatively, qualify a longer training window on the actual training GPU, accounting for activation/attention memory as well as weights. Do not cut away requirements, tool results or final answers to make a record fit. A98k inference allocation does not establish98k training fit.

## Explicitly curated components

`source.kind: curated_demonstration` distinguishes an expert-authored short task from an unchanged recorded conversation. The reviewed seed examples use authored system/user context and a short authored final summary around unchanged actual tool calls and results. Only the necessary original tool definitions are retained. These transformations are disclosed and bound by the review checksum.

Each derivation records the source capture SHA-256, selected call IDs in order, original task family, authored-context/final flags, unchanged-call/result assertion and explicit component scope. The validator requires that metadata and retains the source family. Independent review still needs to compare actual source calls, results, schemas and forge outcomes; flags and checksums alone do not prove correctness.

The two [seed components](../reports/curated-forge-components.json) are upstream issue creation and personal-fork preparation. They measure1,269 and860 tokens with the actual MiMo tokenizer. Their complete component conversations fit4,096 tokens without truncation, and their original task families remain separate in the prepared train/evaluation split. No new forge mutations were made to curate them. Their scope excludes code changes and successful full-workflow claims; a correct fork action does not make its source trial's failed plugin patch a positive example.

An expanded seed adds a3,488-token local coding component: exact actual ownership-guard patch, regression-test patch and terminal result running23 API tests successfully. Its authored input supplies the relevant pre-edit excerpts and fixture interfaces. Earlier investigation and a failed red-test attempt are explicitly omitted; its final summary claims only the targeted suite and intended changed files. All actual selected calls/results are unchanged. The expanded split keeps both API components in training and the original Auto Buddy family in loss evaluation; the first two-component prepared snapshot is preserved. Actual-tokenizer rendering and assistant masks pass for all three, including supervised assistant end markers and excluded role-opening/reasoning delimiters.

A fourth component preserves the source-approved initial API branch, workspace commit and upstream PR calls/results. It assumes the reviewed local fix, existing issue and personal fork; its context/final are explicitly authored. The successful PR creation points to initial correct code head `a087e03e780c761f0588d673622e22b942c29d21`; the later faulty README followup is excluded. Actual final canonical training encoding is2,842 tokens with808 supervised targets. The split now contains three API training components and one Auto Buddy loss-evaluation component; earlier source/prepared/bundle snapshots remain intact. [Publication review and encoding](../reports/curated-publication-component.json).

These four examples are a small data-pipeline seed, not enough evidence for useful fine-tuning. The split is a task-family loss-validation split of development data; neither source family becomes an unseen behavioral benchmark. Prepared data and raw evidence remain ignored/private and must be transferred separately for a training PC. Broader complete coding demonstrations, independent held-out behavior tasks and actual training-hardware qualification remain required.

## Preserve arbitrary tool JSON through dataset preparation

An actual two-tool capture exposed another failure: Arrow inferred one nested struct schema for different tool definitions and calls, adding absent fields as null. The identity call changed from `{}` to an object with issue-related keys, and its example grew from1,269 to1,314 tokens. A mechanical optimizer pass did not detect that mutation.

The runner now renders/tokenizes the original reviewed Python JSON before constructing a Dataset. Only flat numeric input IDs, attention masks and explicit loss labels enter Arrow. Assistant-mask mode uses the pinned template's generation mask; completion mode uses the shared prompt/full-conversation token prefix. SFT receives already-tokenized examples and their labels, with automatic loss rebuilding disabled. Exact IDs/labels are checked again after trainer preparation and in the actual first collated batch before updates. The faithful real-tokenizer smoke preserves1,269/860-token source examples through optimizer/save/resume. [Failure and fix receipt](../reports/structured-dataset-audit.json).


## Keep captured tool response formats truthful

The four existing component seeds retain their original captured focused-tool responses. The optional newer inference format adds explicit public issue/PR number labels and omits a top-level database ID; it has not been retroactively applied to these examples. For new captures, record the tool/plugin version and relevant response-format settings in source/review metadata. Do not rewrite approved actual results to resemble a newer interface or relabel a pure response replay as a new autonomous model trajectory. Changing a conversation or tool definition requires fresh provenance, approval binding, token/mask admission, split preparation and bundle checks. Keep old snapshots intact for reproducibility.

The separate optional workspace-publisher0.1.4 response can return `verified_commit_sha`, `commit_url` and per-file `blob_sha`. These distinguish commit objects from file blobs; they are not interchangeable. The current matched Announcer profiles retain publisher0.1.3, and the four approved seed components retain their captured older responses. Pin workspace-publisher versions/settings too, and require new actual captures and review rather than rewriting approved results to display new fields. Source/unit qualification of an optional response is not an autonomous model success.

## Source-bound error recovery diagnostic

The fifth [curated seed](../reports/curated-recovery-component.json) retains the actual denied scratch write, successful permitted-checkout retry and terminal execution of an API transfer-key reproduction. Both the initial tool error and the actual recovery are retained; no guard setting is relaxed. The authored task/final explicitly limit the outcome to diagnosis: the original bug is reproduced, not repaired, and no regression suite or forge publication is claimed. Source calls/results and necessary tool schemas remain unchanged; earlier assistant prose and hidden reasoning are omitted. Final canonical encoding is3,588tokens with2,181supervised targets, without truncation; the earlier in-memory review count was3,590before canonical JSON ordering.

The original API family is retained in training. The Auto Buddy loss-evaluation record is unchanged; this is not a new independent training family or a full-workflow win. The five-component bundle passes exact source/split validation. Existing two/three/four-component snapshots remain preserved. More independent correct tasks, compatible hardware and unseen behavioral evaluation are still needed before any useful fine-tuning claim.

## Operator-expert native coding demonstration

The sixth [curated seed](../reports/curated-localai-component.json) is explicitly operator-expert authored rather than generated by an autonomous teacher model. Its fresh40-blob fixture and five real native `terminal`/`patch` dispatches preserve actual schemas, arguments and results. Independent controls establish that the new boundary regression fails on the original Local AI chunker and that the one-line repair passes84tests +6subtests. Source hashes after native calls match the separately qualified control; only the intended code/test files changed.

The complete local coding task is approved at3,423tokens/507supervised targets under the actual cached MiMo tokenizer and qualified reference-equivalent template. It makes no native GUI, Gitea publication or full32-tool CLI claim. Task/actions/final authorship is disclosed, no teacher model is attributed, and no hidden reasoning or private reserved grader answers are included. The new family joins training; Auto Buddy loss evaluation stays unchanged. Two training families remain a small development corpus, not unseen model-quality evidence. A different target tokenizer still requires its own source/label admission.


## Independent provider-parsing demonstration

The seventh [approved component](../reports/curated-booksearch-component.json)
adds the Book Search provider-envelope family. The complete expert-authored
local repair retains five actual native calls/results and unchanged selected
schemas, with source hashes matching the pinned base and independent fixed
control. Invalid envelope shapes produce five actual assertion failures on
the original code; the repaired full suite passes85tests +6subtests. Mocked
HTTP and no-network execution do not establish live provider/GUI integration.

The final canonical seven-record source is encoded separately with both
actual MiMo and Qwen tokenizers. Every record stays below4096tokens, preserves
reference rendering and excludes user/tool content, role headers and reasoning
from assistant targets. The new record is3,506MiMo/3,811Qwen tokens. Earlier
six records are a byte-identical prefix; their original task families and
the Auto Buddy loss split remain unchanged. The portable bundle verifies
exactly. Three training families from one repository remain insufficient
evidence of useful specialization; no actual pretrained/GPU training started.


## New native expert capture from verified public source code

The eighth [approved component](../reports/curated-pyramid-parser-component.json)
is a fresh four-call Hermes terminal/patch demonstration on an exact extracted
Pyramid parser fixture. It is not a relabeled NVIDIA/OpenHands trajectory. The
actual native red/patch/green/empty-value-probe results match independent
controls and the verified upstream fix. No source thought-tool content or
whole-framework completion claim enters this record. Authored context/final
explicitly disclose the extraction, minimal test import binding and local-only
scope. Upstream source notices are preserved in metadata and the private bundle.

Original seven records remain an exact byte prefix; the new eighth source
retains the entire new native capture with unchanged tools/calls/results. All
eight pass actual MiMo/Qwen reference rendering,4096-token admission and offset
exclusions. The unchanged Auto Buddy loss split remains a development split,
not an unseen benchmark. Related upstream parsing commits remain one family.

The Local AI redirect-refusal benchmark family `nicotine-localai-request-redirect-refusal-v1` and slash-delimited descendants are also excluded from SFT and loss evaluation. Its private HTTP oracle/reference/negative controls are evaluation material, not training components. Existing approved Local AI chunk-budget records cover a different task and remain unchanged.

The independent LocalAI lifecycle benchmark `nicotine-localai-generation-lifecycle-v1` and slash-delimited descendants are excluded from SFT and loss evaluation. Private worker-generation controls/reference patches and model outcomes must not be relabeled as the unrelated approved chunk-budget training component.

The [read-only discovery component](../reports/current-mcp-discovery-component.json) records the actual local-Git/account/repository calls and preserves their results. It discloses operator fixture setup and the description-only terminal owner-profile overlay: actual parameter schemas stay unchanged, while the owner description is bound to the captured registry. Do not silently equate stock-native tool descriptions with owner-profile definitions. Its additional coverage remains in the existing Local AI family; it does not add independent coding breadth or establish model quality.
