# First structured public candidate: Pyramid parameter parsing

Disposition: **reviewed candidate, not approved training data**. The seven
existing approved components and reserved behavioral families are unchanged.

The [NVIDIA source](https://huggingface.co/datasets/nvidia/Nemotron-SWE-v1)
preview includes UUID `d9b25ae1-d81a-ca4d-903a-b0f01b0e1c2b` for
`Pylons/pyramid`. Its user task supplies exact base commit
[`00f80cd6d2301720792b6448909aaed3895821e7`](https://github.com/Pylons/pyramid/commit/00f80cd6d2301720792b6448909aaed3895821e7).
The public commit exists, has parent
`8668dba51714a6e96d27fcd05338e0124036ef3f`, and changes only the original
predicate test file. The prompt's base hash, downloaded source/test/helper
files, repository license and API metadata are retained privately with hashes.
The source R2E-Gym row lookup returned HTTP503, so exact original dataset-row
membership and its full test environment have not been independently joined.
Do not infer those from the model's prompt alone.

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
equals, and treats an all-whitespace suffix as an existence predicate. Those
are observed boundaries requiring semantic review, not declared unseen
benchmark answers. The source's final success message is not a substitute for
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
configuration failure has not been reproduced or attributed here. It may be
pre-existing or environment-dependent; do not blame the parser patch without
a matched original-versus-final environment. Later narrower green runs do not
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
