Reproduce the registered analysis in `/app/SPEC.md` using the released site CSVs, their data dictionaries, the target cohort, and `/app/config.json`. The public manifest `/app/cohort-manifest.json` identifies the extracts.

Build `/app/output/pipeline.py` as a self-contained Python program that accepts the request protocol in the analysis plan. It must work on other valid study releases, not just the files visible here. Regenerate these public reports alongside it: `model.json`, `value.json`, `bootstrap.json`, `sensitivity.json`, `policy.json` and `audit.json` in `/app/output/`. Only `pipeline.py` is executed on the unseen releases.

You have 10800 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
