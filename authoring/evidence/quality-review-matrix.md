# Quality review: full saved-checklist walk-through

Legend: **E** = actually executed locally; **S** = inspected against the task source; **X** = external/hosted-only or not established here; **N/A** = not applicable to this submission. A local check is not an external verdict.

| Criterion | Level | Concrete observation or limitation |
|---|---|---|
| No extraneous files | E | Removed a byte-identical, unused copy of the authoring comparator from `tests/`. The independent comparator exists only in `authoring/`, while `tests/` contains runtime verifier inputs. `authoring/check_release.py` checks the remaining layout and recursively excludes caches, archives, stale logs and temporary files. |
| Task authoring directory | E | Generator, CSV exporter, independent statistical comparator, calibration scripts, and evidence reside in `authoring/`. The unreferenced byte-identical copy of the comparator was removed from `tests/`; the verifier image now contains only executed tests, its adapter, study inputs, and frozen goldens. |
| Agentic task quality | S | The deliverable is a self-contained executable supporting multiple study releases and independently regenerated analysis reports, not an answer to a static question. |
| Anti-cheat robustness | E/X | Five executable attacks through the real local entrypoint returned 0. Official separate-container penetration test not run. |
| Binary reward | E | `tests/test.sh` initializes reward to 0 and writes 1 only after the whole pytest run passes. NOP and cheats returned 0. |
| Category and tags | S | Science / mathematical-sciences / statistics; tags match multicentre longitudinal inference, policy learning and clustered uncertainty. |
| CTRF reporting | E | Real local test.sh invocations emitted CTRF JSON and JUnit XML; test counts agree with pytest summaries. |
| Deterministic reproducibility | E | Three successful oracle repetitions, recorded public/hidden comparator comparisons, reproducible 48-file seeded exports, worker-order tests. |
| Difficulty | S/X | Coupled fold-excluded nuisance fitting, adaptive bases, censoring recursion, target constraints and honest selection supply real interacting work. Actual frontier difficulty remains unmeasured. |
| Difficulty explanation quality | S | README describes the statistical crux, clinical research role, synthetic-data status, seeded provenance and expected expert work without referencing prior failures. |
| Do-not-modify enforcement | N/A | No protected agent-edited source tree; the verifier stages independent raw study extracts rather than trusting modifications to the agent-visible files. |
| Environment hygiene | S | Frozen study extracts and registered plan only in agent image. Sealed data, comparator and goldens live solely in verifier/authoring. Dependencies are pinned and no stray files are packaged. |
| Essential difficulty | S | The hard invariant is provenance of data-adaptive transforms, continuation pseudo-outcomes and held-out policy-selection worlds, not token traps or gratuitous record size. |
| Functional verification | E | Thirteen tests cover public reports, four studies, stage/observation models, worker count, source/candidate order, projections and dictionary re-encoding. |
| Instruction clarity | S | Removed the expendable release preamble and the solution-hinting description of prespecified versus adaptive-policy evaluation. The remaining brief specifies inputs, outputs and generalization; `SPEC.md` alone provides estimator semantics. |
| Instruction concision | S | Short two-paragraph assignment (plus the mandatory closing sentence) points to one authoritative plan and does not duplicate the detailed estimator sections. Mandatory time sentence is byte-exact. |
| Interesting technical content | S | Longitudinal censoring, causal augmentation, source-to-target transport, nested learning and honest adaptive-policy inference are genuine statistical computing topics. |
| Novelty and similarity | S/X | Bounded swap test in `similarity-audit.md`; conceptual overlap with this task's earlier rejected revisions is disclosed. Complete private account catalogue unavailable. |
| Outcome verification | E | Exact schema, categorical/discrete choices and bounded floating numerical comparisons against independent frozen expected reports. |
| Separate verifier configuration | S | Dedicated tests/Dockerfile, environment_mode=separate, verifier network=no-network and executable-only candidate handoff. Docker build not performed locally. |
| Solution explanation quality | S | README describes actual harmonization, world-specific basis selection, augmentation, transport, simulation and uncertainty computations. |
| Solution quality | E | Three full entrypoint oracles passed all 13 checks; cross-implementation numerical differences and policy identities are recorded per study. |
| Solvability | E/X | Correct reference completed repeatedly well under the specified verifier budget. Hosted frontier solve frequency unknown. |
| Structured data schema | E | Recursive comparator checks exact nested object key sets, array shapes, integer counters, identifiers, finite numbers and numeric tolerance. |
| Task name | E | Exactly one mandatory organization prefix in task.toml and three hyphen-separated words in the task slug; the organization identifier occurs nowhere else in the archive. |
| Task security | E/X | Actual malicious executables denied reward. UID drop, sealed data permission, memory/file limits and source-owned copied program are exercised locally; no Docker isolation test. |
| task.toml schema | E/S | Python tomllib parses schema 1.4 and every required science metadata, author alignment, resources, artifact paths and container modes. Hosted parser remains separate. |
| Test-instruction alignment | S | Public assignment delegates estimator details to SPEC; tests cover supported operations, worker range and valid perturbed releases. No sealed-only estimator convention is asserted here. |
| Typos and precision | S | Instruction, SPEC, required suffix and metadata reviewed for consistent paths and terminology. No authorship-detector result claimed. |
| Verifiability | E | Independent BFGS comparison covers values, basis/ridge decisions, knots, coefficients, transitions, weights, bootstrap, sensitivity, feasibility and policy IDs. |
| Verification explanation quality | S | README and metadata accurately identify the independent comparator, seeded data, tolerance-based numeric checks and exact discrete checks. |
| Verifier execution isolation | E/X | Local uid 10001 stage, root-owned `/tests`, staged readonly study data, process resource limits and executable-only handoff. Official image-level separation not exercised. |
| Artifact efficiency | S | Seven collected files are exactly the executable and six published reports; no private oracle or raw public-data replay is collected as an artifact. |
| Expert time estimate | S/X | The metadata declares 18 focused expert hours for an unfamiliar preregistered multi-centre statistical reproduction; this is an author estimate, not an empirical benchmark. |
| Resource configuration | S/E/X | 8 CPUs, 4 GiB, 10 GiB, no GPU; local complete entrypoint elapsed roughly 3.5–3.8 minutes. Actual Docker quota has not been validated. |
| Reviewability | S | Generator, CSV export script, registered plan, independent comparator, digests, numerical comparisons, selection-margin calibration, baseline and attack scripts are retained under authoring. |
| Scientific grounding and provenance | E/S | Real published missing-data/adaptive-policy methods motivate a disclosed synthetic research workflow. Independent finite-sample expected reports do not import the reference. SHA-256 checks agree for all recorded extracts. |
