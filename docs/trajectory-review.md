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
