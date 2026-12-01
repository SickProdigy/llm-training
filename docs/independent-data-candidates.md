# Independent coding-data candidates

The [current approved bundle](../reports/curated-hydra-pickle-component.json) contains twelve reviewed components: eleven train across five families and one separate Auto Buddy component supplies development loss. It includes local coding, actual raw-MCP publication, read-only Git/account/upstream discovery and a new independently qualified Hydra errors-module repair. These remain small expert components, not complete autonomous coding-to-PR trajectories. Operator/reference qualification alone does not create an actual trajectory or approve a training example.

The sections below retain their original capture and admission counts; those historical bundles remain preserved. The current bundle replaces their legacy forge wrappers with audited raw-MCP components.

## Local AI text-chunk budget

Family: `nicotine-localai-text-chunk-budget-development`, on pinned historical base `f9980ddc8aa6809e2f98f3ee95436bdb368e7a3d`. All40baseline blobs were verified. No claim is made about whether the owner's current live checkout still has this defect.

When long unbroken text fills every permitted chunk, appending a truncation ellipsis after the final full chunk produces201characters with a200-character limit. The candidate repair reserves room for that marker. The new regression covers200/800/1,000-character budgets and one/two/three-message limits. This is pure text-budget behavior, separate from worker admission, remote cooldown, callback authority and the three reserved benchmark families.

[Actual control evidence](../reports/localai-chunk-budget-controls.json):

- Original complete project:83tests +2subtests pass.
- New regression against original code: four boundary subtests fail with concrete length assertions, including201characters; these are expected regression failures, not import/setup errors.
- Repaired private fixture:84tests +6subtests pass in the established isolated test image.
- Only `localai/__init__.py` and `tests/test_localai.py` differ from the pinned base. No owner checkout, GPU, services or forge objects were changed.

The first host full-suite attempt lacked pytest; its error remains preserved. The first control harness also expected a different pytest failure-summary label after the original/red runs had completed with the intended exit codes. Those logs were retained and inspected, not replaced with better-looking reruns. The repaired project was then executed once in the established image. These are operator setup observations, not model scores.

This case has now completed a separately captured expert-guided demonstration in a fresh private copy of the pinned base, through actual native Hermes `terminal` and `patch` dispatch. The five actual calls run the original suite, add the regression, observe its assertion failures, apply the one-line fix and run the full green suite. The resulting code and test hashes match the independently qualified control. The actual two selected tool schemas match the pinned image; this is not a full32-tool CLI/model episode.

The task, actions and final are operator-expert authored, with zero teacher-model calls. All selected calls/results and the truthful limited final are retained; no Gitea publication or native GUI integration is claimed. [Approved source/encoding/bundle evidence](../reports/curated-localai-component.json). The new record fits3,423tokens with507supervised targets in the final canonical source, without truncation. The earlier in-memory pre-canonical label count was504; argument/schema JSON ordering changes are not changes to tool argument values or results. Final canonical encoding is authoritative.

The original five records and bundles remain unchanged. The new family is in training, so it must not be reused as an unseen post-training behavioral test. No model improvement, real GPU fit or sufficient corpus size is established by this expert demonstration.


## Book Search provider response shapes

Family: `nicotine-booksearch-provider-envelope-development`, on the same
pinned historical40-blob base. This is response parsing, independent of the
Local AI chunk-budget task and the three reserved behavioral families. It
does not cover queue authority, remote cooldowns or worker admission.

A non-object provider response or a non-list `docs` value currently escapes
as a raw Python exception. A malformed entry in an otherwise valid `docs`
list can also hide valid sibling results. The focused repair raises the
existing `SearchError` for invalid envelopes and skips non-object entries.
Missing `docs` still means no results. It adds no broad per-field schema
validator and makes no claim about the owner's current live checkout.

[Independent controls and approved source evidence](../reports/curated-booksearch-component.json):

- Original project:83tests +2subtests pass.
- New regressions on original code:five assertion failures across four invalid
  envelope cases and one malformed-entry/valid-sibling case; not setup errors
  or five independent defects.
- Repaired project:85tests +6subtests pass; all original tests preserved.
- Only `booksearch/__init__.py` and `tests/test_booksearch.py` changed.

A separate fresh40-blob copy captured five actual native Hermes terminal/patch
calls: original suite, regression patch, red run, code patch and full green
suite. Its final file hashes match the independent control exactly. Actual
selected tool schemas match the pinned32-tool reference. Task, actions and
final are expert-authored, with zero teacher-model calls; this is not an
autonomous model workflow. Fake HTTP responses run without network access,
and no live provider, GUI integration or forge publication is claimed.

The final canonical record fits3,506MiMo tokens with783targets and
3,811Qwen tokens with872targets. Both actual tokenizers pass byte-identical
reference rendering and offset-based exclusion of user/tool content, role
headers and reasoning spans. Seven-component split/bundle verification passes:
six training records in three families and the unchanged Auto Buddy loss
record. Prior source/prepared/bundle snapshots remain intact. The new family
is now training data and must never be presented as unseen behavioral evaluation.


## Extracted Pyramid request-parameter parser

Family: `pyramid-request-param-equals-development`. This adds a second
upstream code origin, not a fully integrated second application. The exact
parser and Python3 helpers are extracted from Pylons/pyramid base
`00f80cd6d2301720792b6448909aaed3895821e7`; the unchanged selected13-test class
comes from verified upstream fix `afa8a7457384aeb2c621b65f3acccce1ec28c3b9`.
A disclosed minimal import binding directs the original tests to that exact
extracted parser. No full Pyramid installation is claimed.

The [approved new expert capture](../reports/curated-pyramid-parser-component.json)
contains four actual native Hermes calls: run the supplied failing regression,
patch only `parser_fixture.py`, rerun all13fixture tests and execute an actual
empty-value request-matching probe. Independent controls establish red1failed/
12passed, green13passed and a successful empty-value probe. Before/after four-file
hashes match the separately qualified fixture; final parser and test class
ASTs match the actual upstream fix. The test and fixture license are unchanged.

Task, chosen actions and final are expert-authored; no dedicated teacher-model
API call or autonomous32-tool model episode occurred. Every selected call,
result and actual tool schema remains unchanged. Only the isolated fixture
repair is approved. The long NVIDIA trajectory, its thought-tool messages
and its whole-framework success claims remain outside training. The new
record's source metadata embeds the original source license and copyright
notices, so the portable source bundle preserves them too.

The final canonical record fits2,089MiMo tokens with383targets and2,386Qwen
tokens with471targets. All eight records pass both actual tokenizers, exact
reference rendering, offset exclusions and split/bundle verification without
truncation. Seven records train across four families; the Auto Buddy loss
record is unchanged. Earlier seven-record snapshots are preserved byte for
byte. Related Pyramid parsing tasks/followups belong to this same development
family and cannot later be called unseen behavioral tests. This corpus is
still small; no sufficient-data or model-improvement claim is established.

## Hydra exception serialization

Family: `hydra-missingconfig-pickle-development`. The whole errors module is pinned to upstream base `7bc2b1ad66da91a12c6158f9413c908b211bff1e`; the one-line fix and unchanged upstream regression come from [verified upstream commit789b543](https://github.com/facebookresearch/hydra/commit/789b543dd44fdd05ae8a0c406497acb69778e2ef). The fixture's initializer only binds that isolated module; full Hydra/OmegaConf/Ray initialization is not claimed.

The original module fails the actual upstream pickle regression. The repaired module is byte-identical to upstream and passes28checks: original regression,24protocol/metadata combinations,deepcopy,optional metadata/inheritance,and the unrelated constructor contract. A wrong empty-string default fails1check; dropping saved options fails20. Tests, package binding and license are unchanged. A separate native expert capture observes red, patches only `hydra/errors.py`, and runs green with before/after hashes matching the independent controls.

The initial expert harness inherited a write root of `/opt/data` and correctly denied the patch. That failed history remains private and unapproved. A separate fresh fixture with the explicitly scoped `/workspace` root succeeds. No production/GPU or forge changes occur. The [approved record and verified handoff](../reports/curated-hydra-pickle-component.json) retain full MIT attribution, actual calls/results and disclosed owner-description overlays. It adds one fifth training family; it cannot later be called an unseen behavioral test. No model improvement follows from its admission.
