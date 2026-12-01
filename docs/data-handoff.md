# Moving reviewed data to another training PC

The current reviewed handoff is `data/private/handoffs/curated-components-hydra-20261201`:12components,11train across5families and1Auto-Buddy development-loss record. [Hydra module review](../reports/curated-hydra-pickle-component.json). Earlier handoffs below are preserved historical snapshots.

`bundle-data` creates a local, private directory containing only the approved source JSONL, exact prepared train/evaluation files, their original manifest, and a checksum receipt. It revalidates review attestations and reconstructs both splits from the source before accepting them. No raw captures, hidden reasoning, credentials, weights, checkpoints, tokenizer downloads, or other files from the private-data directory are copied.

Use an existing synchronized environment with `--no-sync` so a data-only command does not remove its selected CPU/training extras. On a new checkout, install the base environment with `uv sync --frozen` first; choose hardware-specific extras separately.

```bash
uv run --frozen --no-sync hermes-train bundle-data \
  data/private/reviewed.jsonl data/prepared/run-001 data/private/handoffs/run-001
uv run --frozen --no-sync hermes-train verify-bundle data/private/handoffs/run-001
```

The output directory must not already exist. Keep it outside Git. Transfer that directory separately when moving PCs, then run `verify-bundle` again on the receiving machine. It rejects extra files, symlinks, changed checksums, unapproved source changes and split changes. Hashes detect changes; they are not signatures proving who approved data. The source's evidence hashes and reviewer attestations are preserved, but the underlying raw review evidence is not included and still requires independent review when needed. Packaging does not grant permission to share private data.

Use the receiving bundle's `prepared/` directory as the training data path. Keep the original pinned model/tokenizer revisions and selected training configuration. Hardware inventory, CUDA/dtype/kernel compatibility, model memory admission and a bounded optimizer qualification remain required before real training. A verified bundle does not qualify a GPU or establish model quality. Synthetic bundles require `--allow-synthetic` both when created and verified, and remain smoke fixtures.

The original private three-example handoff is preserved. A new four-example handoff has three API components in training and one Auto Buddy component in loss evaluation, adding actual branch/commit/PR publication from the approved initial API fix. These are reviewed component seeds with disclosed authored context/finals, not complete successful agent workflows, a broad training corpus or an untouched behavioral benchmark. No training benefit has been measured.

The Announcer queued-send task family (`nicotine-announcer-queued-send-authority-v1`, including slash-delimited followups) is reserved for fresh behavioral evaluation. The source validator and prepared-manifest verifier reject it in both training and loss-evaluation splits. This guard relies on truthful family attribution; it cannot detect disguised or renamed benchmark content, so source review is still required. No Announcer answers, captures or reference patches belong in a training handoff.

The publication component is2,842 tokens with808 supervised tokens using the actual MiMo tokenizer and qualified assistant mask. It assumes the reviewed workspace, existing issue and personal fork; it does not establish autonomous discovery or end-to-end reliability. The later faulty README followup is excluded. All four complete examples fit4,096 without truncation. See [validation receipt](../reports/curated-publication-component.json). No actual model training has run.

## Latest five-component private bundle

The current local bundle is `data/private/handoffs/curated-components-with-recovery-20261129`. It contains the reviewed source plus exact prepared4API-train /1Auto-Buddy-eval split, and excludes raw captures/evidence/weights/credentials. Transfer it separately from Git using the same verified handoff procedure above. On the receiving PC:

```bash
uv run --frozen hermes-train verify-bundle data/private/handoffs/curated-components-with-recovery-20261129
```

[Source review and exact encoding](../reports/curated-recovery-component.json). No transfer to another PC has been performed for this new bundle. Earlier bundles stay intact; the additional record covers scope-error recovery and diagnosis, adding no independent task family or model-quality result.

## Latest six-component private bundle

`data/private/handoffs/curated-components-with-localai-20261129` adds the approved expert-authored native Local AI coding demonstration. It verifies as5training records across2task families and1unchangedAuto-Buddy loss-evaluation record. Earlier snapshots remain intact. Transfer separately from Git and run:

```bash
uv run --frozen hermes-train verify-bundle data/private/handoffs/curated-components-with-localai-20261129
```

[Review, exact final encoding and split hashes](../reports/curated-localai-component.json). The new bundle has not been transferred to another PC. It contains curated source and exact prepared splits, not raw evidence, credentials or model weights. No training starts as part of handoff verification.


Previous seven-record private bundle (2026-11-29):
`data/private/handoffs/curated-components-with-booksearch-20261129`, built from
`data/private/curated-booksearch-envelope-20261129/components-with-booksearch.jsonl`
and `data/prepared/curated-components-with-booksearch-20261129`. It contains
seven reviewed records: six train across three families, one unchanged
development-loss record. All seven pass actual MiMo and Qwen token/mask
admission without truncation; receiving-PC validation remains required.
Earlier bundle snapshots are preserved. See the
[Book Search review receipt](../reports/curated-booksearch-component.json).
This expands seed breadth; it is not a qualified real training run or an
untouched behavioral evaluation set.


Latest reviewed private bundle (2026-11-29):
`data/private/handoffs/curated-components-with-pyramid-20261129`, from
`data/private/curated-pyramid-parser-20261129/components-with-pyramid.jsonl`
and `data/prepared/curated-components-with-pyramid-20261129`. It contains
eight reviewed records: seven train across four families, one unchanged
development-loss record. The new Pyramid source is an exact extracted parser
fixture, not full-framework integration. All eight fit4096tokens with actual
MiMo and Qwen tokenizers and pass masks/reference rendering and bundle checks.
The new record embeds upstream license/copyright notices in source metadata;
retain that metadata when transferring source. All previous bundles remain
preserved. [Source-bound review](../reports/curated-pyramid-parser-component.json).
Actual receiving-PC hardware qualification remains required before training.


## Current-tool-interface bundle — November30

`data/private/handoffs/curated-components-current-mcp-20261130` supersedes the eight-record bundle for current-owner interface experiments. It contains10reviewed records:9train across4families and1separate Auto Buddy development-loss record. Five original local-code records are byte-for-byte unchanged; five new actual raw-MCP expert components replace the three incompatible legacy-wrapper records. Older source/prepared/bundle snapshots remain intact.

```bash
uv run --frozen --no-sync hermes-train verify-bundle data/private/handoffs/curated-components-current-mcp-20261130
uv run --frozen --no-sync python scripts/audit_tool_interface.py \
  data/private/handoffs/curated-components-current-mcp-20261130/prepared \
  artifacts/current-deployment-request.json artifacts/receiving-interface-audit.json --require-compatible
```

The receiving request must contain the actual deployment tool schemas. Local validation passes all10records against the current39tools. All10fit4096tokens with actual MiMo/Qwen tokenizers and reference-equal rendering; role-opening/reasoning delimiters are not supervised. The forge components preserve actual raw call arguments and result payload bytes, use exact native bridge names/schemas, and disclose the deterministic owner presentation envelope. They are expert-authored components, not a full native CLI or autonomous model workflow. The new private bundle has not been transferred to another PC. Hardware qualification and broader useful data remain required before a new training pilot. [Source, encoding, compatibility and handoff receipt](../reports/current-mcp-curated-components.json).

## Owner-profile discovery handoff, December1

The new record combines one actual native `terminal` Git-remote read and two actual Hermes Gitea MCP identity/search calls. The user context supplies neither forge-account names nor upstream/fork owners. Fixture preparation cloned the existing private development fork and configured `upstream` from its independently verified real parent; it is excluded from the positive calls. No code/issue/fork/PR mutation or GPU use occurred. Context and final answer are explicitly expert-authored; this is one discovery component, not an autonomous workflow.

The terminal parameter schema matches the owner profile. Its longer owner description is supplied explicitly from the captured deployment registry; the raw stock terminal capture and earlier untrained variant remain preserved. MCP server text is unchanged under the previously qualified owner presentation envelope. MiMo/Qwen lengths are2235/2483tokens, with240/286supervised targets; exact reference rendering and masks pass. All earlier ten records remain unchanged. The family stays with Local AI development in training, and the existing Auto Buddy loss family stays separate. All twelve reserved benchmark families remain excluded. No training has used this new bundle yet.

```sh
uv run --frozen --no-sync hermes-train verify-bundle data/private/handoffs/curated-components-discovery-owner-profile-20261201
```

## Hydra errors-module handoff, December1

`data/private/handoffs/curated-components-hydra-20261201` adds one independent expert coding family while preserving the previous11records. The exact pinned Hydra errors module and unchanged upstream regression run inside a disclosed minimal package binding. Native Hermes observes the regression, changes one constructor default, and runs28passing module-level tests. Independent wrong-default and lost-metadata controls fail. This is not full Hydra/Ray integration or a complete coding-to-PR trajectory.

The source carries the complete original MIT license and copyright notice. Only public user-task metadata suggested the case; no public assistant outputs or hidden reasoning entered review/training. Actual native calls/results are unchanged. Parameter schemas match the retained owner profile, and description-only overlays are explicit. MiMo/Qwen lengths are1672/1945tokens; exact rendering and offset masks pass. All prior records, the Auto Buddy development-loss split and twelve reserved benchmark-family exclusions remain unchanged. No training has used this bundle.

```sh
uv run --frozen --no-sync hermes-train verify-bundle data/private/handoffs/curated-components-hydra-20261201
```
