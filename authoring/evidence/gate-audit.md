# Local release-gate audit

This record distinguishes execution from inspection. It is evidence for author review, not a claim that any hosted probe has run. It was prepared against the complete saved release checklist and the submitted science-task instructions.

## Nine pipeline stages

| Stage | Local status | Evidence and unresolved boundary |
|---|---|---|
| Structural checks | Executed local mirror | `authoring/check_release.py` parses every Python/JSON/TOML file, checks the approved root, all metadata and resource fields, package pins, exact final instruction paragraph, one organization prefix, three-word task slug, no prohibited internal name or canary text, and no stray/cache files. Final ZIP is checked separately. This is not the hosted structural parser. |
| AI-authorship check | Manually reviewed; hosted check unavailable | The brief states the inputs and deliverables in two concise paragraphs, references SPEC as the sole analytical contract, and keeps the exact mandatory final paragraph. A manual style review cannot authenticate human authorship or substitute for the external model check. |
| Similarity | Bounded local comparison; hosted check unavailable | See `similarity-audit.md` for word-trigram overlap with four available predecessor archives and a structural swap test with the named prior tasks. The complete account catalogue and the hosted similarity index were not accessible. Standard causal-inference components do have published names; the complete registered finite-sample analysis is a particular combination, not an asserted new theorem. |
| Reference verification | Executed local entrypoint | Three `solution/solve.sh` plus unmodified `tests/test.sh` repetitions: reward 1 on every run and 13/13 checks each time. Three untouched-output NOP runs: reward 0 each. A fourth reference run after the attacks is separately recorded when available. See `local-validation.json`. Exact Docker build was not run. |
| Quality review | Local criterion-by-criterion inspection | See `quality-review-matrix.md`. A previous release failed on independence, provenance, scientific motivation and unnecessary instruction narration. This release uses frozen synthetic clinical CSVs, a separate SciPy-based comparator, disclosed seeds, verified export digests and a concise task brief. Hosted quality review remains unavailable. |
| Anti-cheat probe | Executed local entrypoint | Five distinct malicious replacement executables were run through the unmodified `tests/test.sh`: empty stub, hardcoded public reports, sealed-file read, test-source overwrite and reward-file spoofing. Each obtained reward 0; see `local-validation.json`. This is a locally staged verifier rehearsal, not a Docker-isolation penetration test. |
| Easiness probe | Not run | No access to the hosted three-attempt low-effort model probe. The rejected previous task obtained 3/3; that result does not apply to this scientific-reproducibility revision. Target remains 0/3 or 1/3, not an observed result. |
| Difficulty probe | Not run | No access to the hosted eight independent full-budget attempts. The task requires at least one successful attempt and no more than six, and the preferred calibration is near one to three solves. A valid reference is evidence of technical solvability, not a model-solve-rate measurement. |
| Run audit | Locally inspectable; hosted audit unavailable | The validator invokes the submitted executable as uid 10001 in isolated per-case staging with source-owned sealed files, size and memory limits, exact result checks and 0/1 reward. The reference did not exhaust its time budget; cheats failed correctness checks rather than timing out. Whether hosted attempts refuse or exploit the grader must be established by the hosted run audit. |

## Calibration facts

- Study exports: four fixed-seed releases (3, 5, 2 and 4 stages) with varying site counts, visits, vector-state sizes, folds and constraints. Every one of the 48 recorded CSV/dictionary/manifest SHA-256 digests was checked against the shipped files.
- Reference and comparator differ in their data structures and numerical solvers. `solution/pipeline.py` uses a custom Newton optimization implementation; `authoring/independent_analysis.py` loads separate cohort objects and uses SciPy/BFGS. The sealed expected JSON comes from the independent implementation, not a reference-pipeline import.
- Repeated local entrypoint runs exercise the same `/tests/test.sh` that the verifier image will use; Docker and hosted stages were not available in this workspace.
- A recorded tight nuisance selection margin in the six-fold study is about `6.02e-8`. Both independent optimizers select the same basis and ridge there; the observed top-two gap discrepancy is about `3.35e-10`. This margin is sufficiently distinguishable in the tested environment but represents a numerical reproducibility consideration, not an arbitrary precision puzzle.

## Difficulty calibration model (not an observed frontier result)

A shallow implementation might fit adaptive bases on a pooled standardized table,
reuse row-wise out-of-fold predictions as continuation training targets, and report
the selected deployment regime's value as if it were the honest value of the
selection procedure. Those shortcuts can produce plausible public diagnostics,
but the hidden five-stage and altered-fold studies grade the resulting provenance
and policy-value differences.

An expert route represents each exclusion world explicitly, recomputes feature
transforms and nuisance fits within nested training sets, constructs stage-wise
continuation targets in the same world, and selects each held-out fold's regime
using only permitted observations. The released three-stage study and site
dictionaries are sufficient to develop and debug the method. This is a
calibration hypothesis, not evidence of 0/3 or any eight-run solve rate.


## Review-fix validation (2026-09-23)

The three blocking quality-review defects were repaired without editing the statistical
contract, reference executable, generated study releases, frozen numerical goldens,
or verifier test code. `instruction.md` now states only inputs and required
deliverables before the mandatory final sentence. The unreferenced byte-identical
`tests/independent.py` was removed; the actual independent statistical comparator
remains at `authoring/independent_analysis.py`. The local structural checker was
updated to match that leaner verifier image.

Three new, sequential invocations of the unchanged `solution/solve.sh` followed
by the actual `/tests/test.sh` passed all 13 tests and scored 1 each: 200 seconds, 198 seconds, 201 seconds.
Three NOP runs scored 0. Actual executable substitutions for an empty stub,
hardcoded public reports, reading the sealed golden, overwriting the checker,
and forging the reward all scored 0. An additional reference run after these
attacks scored 1 with 13/13 tests. Each attack failed on correctness and/or
permission checks rather than exhausting the 1800-second per-case timeout.

The official Docker/Harbor builds, hosted AI/similarity/quality checks, the
three-attempt easiness probe, the eight-attempt difficulty probe, and hosted
run audit were not runnable in this workspace. Local tests are evidence of
functional integrity, not a claim of a new hosted acceptance result.
