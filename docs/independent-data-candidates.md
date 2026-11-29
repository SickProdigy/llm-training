# Independent coding-data candidates

The current approved bundle remains five curated components: four API training records and one Auto Buddy loss-evaluation record. More independent coding families are needed. A qualified operator/reference fix is not an actual model trajectory or an approved SFT example.

## Local AI text-chunk budget

Family: `nicotine-localai-text-chunk-budget-development`, on pinned historical base `f9980ddc8aa6809e2f98f3ee95436bdb368e7a3d`. All40baseline blobs were verified. No claim is made about whether the owner's current live checkout still has this defect.

When long unbroken text fills every permitted chunk, appending a truncation ellipsis after the final full chunk produces201characters with a200-character limit. The candidate repair reserves room for that marker. The new regression covers200/800/1,000-character budgets and one/two/three-message limits. This is pure text-budget behavior, separate from worker admission, remote cooldown, callback authority and the three reserved benchmark families.

[Actual control evidence](../reports/localai-chunk-budget-controls.json):

- Original complete project:83tests +2subtests pass.
- New regression against original code: four boundary subtests fail with concrete length assertions, including201characters; these are expected regression failures, not import/setup errors.
- Repaired private fixture:84tests +6subtests pass in the established isolated test image.
- Only `localai/__init__.py` and `tests/test_localai.py` differ from the pinned base. No owner checkout, GPU, services or forge objects were changed.

The first host full-suite attempt lacked pytest; its error remains preserved. The first control harness also expected a different pytest failure-summary label after the original/red runs had completed with the intended exit codes. Those logs were retained and inspected, not replaced with better-looking reruns. The repaired project was then executed once in the established image. These are operator setup observations, not model scores.

Before including this family in training, capture the actual native tool calls/results from a clearly labeled expert-guided demonstration, independently bind the exact source/test outcome and final claims, validate permissions and complete context, then validate token labels/length, source review, family split and the transferable bundle. Do not invent a model capture from this operator patch or label an authored reference as an autonomous model success. Do not reuse this development family as an unseen post-training behavior test. No candidate row is approved or added to the five-component bundle by these controls alone.
