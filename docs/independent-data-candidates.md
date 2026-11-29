# Independent coding-data candidates

The current approved bundle contains six curated components: four API training records, one Local AI training record and one unchanged Auto Buddy loss-evaluation record. More independent coding families are needed. Operator/reference qualification alone does not create an actual trajectory or approve a training example.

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
