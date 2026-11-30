# Fresh API pagination comparison at4096 output tokens

This prospective task adds opt-in `offset`/`limit` pagination to the Nicotine API search response. No paging retains the original body. Opt-in requests return a bounded responses slice and `{offset, limit, total}` metadata; invalid/repeated parameters must return400. Authentication, saved results, transfer routes and main-thread core/SQLite ownership remain intact.

The new `nicotine-api-search-response-pagination-v1` family and slash descendants are reserved from SFT and loss before actor exposure; all90 training-repository tests pass. It is distinct from old provider-envelope parsing, API batch ownership and debounce cancellation, but remains within the same application/project domain. No scored conversation is replayed.

[Qualification](../reports/api-pagination-budget-prospective.json): baseline8/28 controls, operator reference28/28, seven broken variants detected, original83 tests +2 subtests preserved, and the documented actual Nicotine offline HTTP helper passes. Negative variants cover slicing, totals, upper bounds, duplicate parameters, stored-state corruption, auth bypass and HTTP-thread SQLite access. Controls are correlated and persistent-corruption failures can cascade; no independent solve-rate claim follows.

Both private upstreams are seeded with the same40 blobs at `b23dd4b6ba565e124bb4ed12bcfcba70c06b9342`, tree `60e59671ae0973188ae90ac46f7cfec1c06bfd8f`. Both identities read every blob and native configured-MCP branch readbacks match. There are no actor forks/issues/PRs. Repository names/descriptions reflect the real Nicotine plugin collection for normal discovery; this plus a new task means the comparison is not a causal cap-only retest of prior episodes.

Both profiles retain normal tool/plugin/guidance/auxiliary policy and add only the previously qualified explicit custom-provider `extra_body.max_tokens4096` route. The backend must also use `--n-predict4096`. Actual first requests, GPU placement and runtime preservation remain required. No production configuration, service, model or training data is changed by this preparation. The independent grader binding, controller freeze and real model calls remain pending. Private references/checkers will never be shown to actors.

## Exact grader qualified and first model episode admitted

[Live admission receipt](../reports/api-pagination-budget-live-admission.json) binds the exact independent grader function to this checker and executes it on both original/reference sources. Both complete project/original suites pass; native results match8/28 and28/28. The two postflights share that qualified function. Both model protocols are frozen before exposure.

Vibe's first actual request passes39-schema/full-guide admission with `max_tokens4096`, and its temporary backend has `--n-predict4096` at98k/all41GPU layers. No private checker/reference is mounted in the actor. This is run admission, not a model score. MiMo remains serially held until Vibe terminates, exact helpers are removed, original services restore and postflight/preservation pass.
