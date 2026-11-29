# First structured public candidate: Pyramid parameter parsing

Disposition: **reviewed candidate, not approved training data**. The earlier seven
approved components and reserved behavioral families are unchanged.

The [NVIDIA source](https://huggingface.co/datasets/nvidia/Nemotron-SWE-v1)
preview includes UUID `d9b25ae1-d81a-ca4d-903a-b0f01b0e1c2b` for
`Pylons/pyramid`. Its user task supplies exact base commit
[`00f80cd6d2301720792b6448909aaed3895821e7`](https://github.com/Pylons/pyramid/commit/00f80cd6d2301720792b6448909aaed3895821e7).
The public commit exists, has parent
`8668dba51714a6e96d27fcd05338e0124036ef3f`, and changes only the original
predicate test file. The prompt's base hash, downloaded source/test/helper
files, repository license and API metadata are retained privately with hashes.
The initial source R2E-Gym row lookup returned HTTP503. A subsequent
[bounded Parquet join](../reports/public-pyramid-task-join.json) now verifies
the original task: fix commit `afa8a7457384aeb2c621b65f3acccce1ec28c3b9` has
the exact prompt base as its single parent. The task environment is identified,
but its image has not been pulled or qualified.

## Source correspondence

The source actor makes five successive replacements to
`pyramid/config/predicates.py`. Replaying their recorded textual replacements
against the exact upstream file matches each old context once, in order.
This reconstructs the final parser source; it does not execute the original
agent commands or imply an autonomous Hermes reproduction. The final file's
SHA-256 is
`70e83a8f15fb4eb54cc7073c788e8c765454d6539ba98f52bf5ff899ab948e78`.

The final parser handles the stated `=def= 2` example as key `=def`, value `2`.
It chooses the rightmost equals for a leading-equals input containing further
equals, and treats an all-whitespace suffix as an existence predicate. The rightmost-equals rule agrees with the verified upstream fix. The empty
value behavior differs: an independent request-matching probe returns false
for the published parser and true for upstream. These are public source
review observations, not unseen benchmark answers. The source's final success message is not a substitute for
resolving the intended grammar and preserving other behavior.

## Independent execution and its limits

An isolated, CPU-only, no-network C11 container ran the exact selected parser
class, the original Python3 `is_nonstr_iter` and `as_sorted_tuple` helpers, and
the13original `TestRequestParamPredicate` tests plus their original `Dummy`.
Only audited AST nodes were extracted; the rest of the downloaded repository
was not imported or executed. A minimal module binding lets the unchanged
test class import that exact parser. This is a focused parser fixture, not a
full Pyramid installation, framework integration or native Hermes trajectory.

- Original parser:13original tests pass; the issue example remains an
  existence predicate with no parsed value.
- Reconstructed final parser:13original tests pass; the exact issue example
  produces the requested key and stripped value.
- Both named helper containers exited and were removed. No GPU, network,
  owner checkout or production service was used.

No extra observation was silently turned into a passing regression or a claim
of complete grammar correctness. Test/helper/source hashes, actual outputs
and container image identity are in the
[review receipt](../reports/public-pyramid-candidate-review.json).

## Recorded test claims still need review

After the final source patch, the published trajectory records:

| Selected source command | Actual recorded outcome |
| --- | --- |
| Original parameter predicate class | 13passed |
| Broader `test_config/` with `-x` | 1failed,177passed |
| Full predicate test module | 74passed |
| View tests selected with `-k param` | 4passed,263deselected |

An earlier full-suite command was piped into `head -20`; its shell exit0 and
initial passing lines do not prove completion of the suite. The broader
configuration failure has not been independently reproduced or attributed
here. The original task's published expected-output map already lists that
exact test as FAILED, among47listed failures and805passes. That weakens an
interpretation of this failure as a new actor regression, but it is not a
matched independent rerun or proof of failure causality. Later narrower green runs do not
resolve that failed broader command.

Do not approve this entire history as a successful coding workflow. A future
component needs an explicit limited task scope, correct source/family/terms
review, meaningful independently executed regression and a truthful final.
Any new native demonstration must capture its own actual calls/results;
OpenHands calls must not be relabeled as executed Hermes calls. The full
framework and source task environment remain pending, and no training record
was added from this review.

Private evidence and reproduction scripts reside in
`data/private/public-pyramid-task-20261129` in the training repository. Raw
source licenses remain alongside the downloaded files. No large task image
or full external dataset was fetched.


## Original-task join and upstream regression

Pinned original dataset revision:
`R2E-Gym/R2E-Gym-Subset@2e8108ff942f24fcb5686badfaf7f9a8808566d5`.
All4,578commit hashes and189Pyramid task summaries were scanned using HTTP206
ranges, with exact content-range checks and byte budgets. Looking for the
prompt's base directly in the dataset fix-hash column correctly finds zero
rows; that does not establish missing task provenance. The immutable
parent/fix relationship identifies task
[`afa8a7457384aeb2c621b65f3acccce1ec28c3b9`](https://github.com/Pylons/pyramid/commit/afa8a7457384aeb2c621b65f3acccce1ec28c3b9),
row436of `data/train-00002-of-00008.parquet`. It names the unpulled
`namanjain12/pyramid_final:afa8a7457384aeb2c621b65f3acccce1ec28c3b9` image.

Completed range passes transferred3,979,368bytes total. An initial attempt
to read the large execution-result column stopped at its size guard before
fetching that33MBcompressed column. Smaller task fields and the1.8MBcompressed
expected-output column provided the necessary identity/status evidence. No
full shard, dataset or task image was downloaded. Initial failed lookups and
projection receipts remain preserved privately.

The upstream commit changes one existing parser test to exercise the exact
`=def= 2` regression. The isolated original parser fails that updated13-test
suite in one assertion; both the published final parser and upstream fix pass
all13. This establishes a meaningful target regression rather than merely
re-running legacy tests. The harness explicitly expects the baseline suite
to fail, so its exit0 is not a baseline-green claim; the actual unittest
`passed=false` and `failures=1` remain in the receipt.

A separate exact-class request probe for `=name=   ` with request parameter
`{'=name': ''}` returns false for the published parser and true for upstream.
That boundary difference and the unqualified full environment keep the whole
source trajectory unapproved. A future short expert demonstration could use
the verified upstream repair and its actual regression, with honest isolated
parser scope and its own real native calls; no such training record has been
added yet. Related parsing commits must remain in one development family,
not be split across training and an allegedly unseen evaluation.


A [new separately captured expert component](../reports/curated-pyramid-parser-component.json)
now uses the verified upstream repair in an exact isolated parser fixture.
Four new real Hermes calls demonstrate red, patch, green13tests and an actual
empty-value request probe. Its truthful limited final, source notices and
actual capture are approved separately. This does not approve the original
public trajectory, qualify full Pyramid integration or turn its related
parsing family into unseen evaluation data.
