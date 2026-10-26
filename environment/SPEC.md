# Registered analysis plan: adaptive intervention-regime replication

The statistical analysis in this task is a reproduction of a fixed, predeclared multi-centre longitudinal cohort analysis. The provided data are seeded synthetic study extracts, not patient records. Source sites contain treatment, follow-up and outcome histories. An external target cohort contains baseline covariates and audit groups. The estimand is the target-population mean under a constrained adaptive intervention, with a separate held-out estimate of the *procedure that selects* that intervention.

The component methods belong to established work on longitudinal inverse-probability estimation, doubly robust regression, transported inference and sample-split policy learning. The finite-sample choices below are the synthetic study's registered analysis plan, not a claim that the entire workflow or bootstrap convention is itself a named published estimator.

## 1. Executable contract

The sole executable deliverable is `/app/output/pipeline.py`, one Python 3.13 file. It may use the installed NumPy 2.3.2 and SciPy 1.16.1. Every valid request is one JSON object read from standard input:

```json
{"op":"run","cohorts":{"data_release":200,"sources":[{"site_id":"site_0","schema_id":"dictionary-id","csv":"/study/site_0.csv","dictionary":"/study/site_0.dictionary.json","rows":200}],"target":{"site_id":"target","schema_id":"dictionary-id","csv":"/study/target.csv","dictionary":"/study/target.dictionary.json","rows":300}},"config":{},"workers":1}
```

`op` is `run`, `value`, `sensitivity`, or `policy`. `workers` is 1 through 4. A `run` response contains exactly `model`, `value`, `bootstrap`, `sensitivity`, `policy` and `audit`. Other operations return only the corresponding subreport. The executable must respect supplied paths and configurations, not assume the public cohort's sites, covariates, fold assignments, visits, policy list or groups. The only data-release choice is `cohorts.data_release`; it must equal `config.data_release`. A row-count or dictionary-id discrepancy is an error, not a reason to silently discard a row.

Only the submitted Python file survives into hidden request grading. Worker count must not change scientific results, policy ids, JSON key sets or ordering. Source-site arrays retain input source order; model folds are ascending by fold. All other results are invariant to ordering of sources and policy candidates. The verifier runs the submitted file unprivileged, with a 1 GiB address-space limit, 16 MiB output limit and 1800 seconds per request.

## 2. Released study extracts and dictionaries

The public release is described by `/app/cohort-manifest.json`; read the accompanying `/app/config.json`. The manifest's CSV and dictionary paths are relative to `/app` for this public release; the request itself uses absolute paths. Hidden requests provide separate extracted releases and explicit absolute paths.

Each cohort has an ordinary UTF-8 CSV with a header and a JSON data dictionary. Its JSON dictionary contains `schema_id` and `fields`. Every field record has `role`, `stage`, `canonical`, `wire`, `scale`, `offset`, `value_map`, `missing_sentinel` and `ordinal` properties. `schema_id` must match the manifest descriptor. Extra CSV columns are site annotations and are not part of the registered analysis.

Canonical numeric values are `float(wire) * scale + offset`; the numeric missing sentinel is recognized **before** transforming. Empty CSV entries are missing. Binary action/response values are decoded through the field's `value_map` object, accepting ordinary case-insensitive string, numeric and boolean equivalents. Do not infer a site's binary polarity from another site's codebook.

The source roles are `feature`, `id`, `cluster` and `fold` at stage `-1`; actions at stage `t`; states at `1 <= s < T`; response indicators at `1 <= s <= T`; and terminal `outcome` at stage `T`. The target dictionary contains only baseline features, id and group. Feature order comes from `config.feature_order`; state-variable order comes from each stage's `states_after`, not CSV or dictionary column order. The canonical cluster key is `site_id + "|" + cluster_id`. The response path is monotone with `R_0=1`; after a missed visit no later action, state or outcome becomes eligible merely because its CSV cell contains a placeholder. Observed responses require observed corresponding states or terminal outcome.

These are standard released research extracts rather than live service calls. Nothing in the executable should query the internet or assume a local HTTP service exists.

## 4. Variable longitudinal topology

Let `T = len(config.stages)`. Valid requests use different `T` and different numbers of state variables at each nonterminal stage.

Each stage object is:

```json
{"action":"a0","states_after":["l1_0","l1_1"]}
```

The last stage has an empty `states_after` list.

The pre-action canonical history is cumulative and ordered:

- `H_0 = [X]`.
- For `t>0`, append, for every earlier stage `j=0,...,t-1`, canonical `A_j` followed by all names in `config.stages[j].states_after` in list order.

Thus a two-state visit contributes both state columns before the next action. Do not assume one scalar state per visit.

The config also contains:

- `folds`
- `ridge_grid`
- `ridge_continuation`, length `T-1`
- `ridge_transition`, where entry `t` is a list with one ridge per state in `stages[t].states_after`
- `clip`
- `nuisance_standardize`
- `nuisance_basis_grid`, an ordered list of basis candidates, each `{"id":...,"hinge_quantiles":[...]}`
- `nuisance_hinge_variables`, canonical baseline/state variables eligible for hinge expansion
- `terminal_interactions`
- balance, bootstrap, sensitivity, target-scenario, selection, policy, candidate, and tolerance objects described below.

## 5. Nuisance designs with monotone observation

For each source site:

### Treatment propensities

For stage `t`, fit logistic ridge

`e_t: A_t ~ [1,H_t]`

using only rows with `R_t=1`.

### Observation models

For response stage `s=1,...,T`, let `t=s-1`. Fit logistic ridge

`c_s: R_s ~ [1,H_t,A_t]`

using only rows with `R_{s-1}=1`.

### Terminal outcome

Fit linear ridge among `R_T=1` rows:

`q: Y ~ [1,H_{T-1},A_{T-1}, A_{T-1}*V_1, ..., A_{T-1}*V_k]`,

where `V_1...V_k` are the canonical names in `terminal_interactions`. A name may be a baseline feature or any state available in `H_{T-1}`.

Logistic objectives are mean Bernoulli negative log likelihood plus `0.5*lambda*||beta_nonintercept||^2`; linear objectives are `0.5*mean squared error` plus the same ridge penalty. Intercepts are unpenalized.

### Training-world adaptive nuisance basis

Nuisance-model complexity is selected jointly with ridge strength. Each entry of `nuisance_basis_grid` has a unique string `id` and a list `hinge_quantiles`. The empty list is the raw linear basis. For a non-empty list, begin with the nuisance's ordinary raw design above, then append positive-part hinge columns for every raw design column whose canonical name occurs in `nuisance_hinge_variables`.

For one eligible canonical variable `V` and quantile `q`, the appended column is

`max(0, V-k_q)`,

where `k_q` is the ordinary linear empirical quantile of `V` computed **only on the rows used to train that particular fit**. Append hinges in raw-design column order and, within a variable, in the listed `hinge_quantiles` order. Interaction columns such as `A_{T-1}*V` are not hinge-expanded unless their exact interaction name is explicitly present in `nuisance_hinge_variables`.

The hinge knots are part of the training dependency graph. Inner-CV training splits learn knots from their inner training rows and reuse those knots on the corresponding validation rows. An outer or pair-excluded world learns fresh knots from all eligible training rows in that world. Global quantiles, fold-agnostic transformed-row caches, and knots learned in another outer world are invalid.

After basis expansion, apply the training-world standardization described below. Ridge is therefore applied to the expanded, standardized coordinates.

### Training-world standardization

When `nuisance_standardize=true`, every nuisance fit standardizes each non-intercept design column using the mean and population standard deviation computed on that fit's training rows only. A standard deviation below `1e-10` is replaced by 1. Ridge is applied in this standardized coordinate system. Predictions are mathematically equivalent to back-transforming the fitted coefficient vector to the raw canonical design. Report coefficients on the expanded unstandardized basis.

This preprocessing belongs to the model training dependency graph. Inner-validation standardizers must be computed on the inner training rows, not the validation rows. Outer-world refit standardizers use that outer world's eligible training rows. Global means/variances are invalid.

## 6. Nested ridge selection for any training world

A training world is identified by a set `E` of excluded fold ids. The ordinary outer models use `E={f}`. Honest policy selection additionally requires worlds `E={f,h}`.

For a nuisance kind and a fixed excluded set `E`:

1. eligible world rows satisfy their nuisance-specific observation condition and `fold not in E`;
2. for every basis candidate and every lambda, and for every validation fold `k not in E`, learn that basis's hinge knots on eligible rows with `fold not in E union {k}`, expand and standardize that inner-training design, fit the nuisance, then transform the validation design using those same inner-training knots and standardizer;
3. skip an inner split with fewer than `max(8, expanded_number_of_design_columns+2)` training rows or zero validation rows;
4. accumulate Bernoulli negative log likelihood for `e_t`/`c_s`, squared error for `q`, and divide by total validation-row count;
5. choose every `(basis,lambda)` pair whose average loss is within `1e-12` of the minimum, then break a tie by the earliest basis in `nuisance_basis_grid`, then smallest numeric lambda;
6. refit on all eligible rows in the training world, learning fresh world-specific hinge knots and standardization statistics.

If `nuisance_standardize=true`, each inner fit and the final refit computes its own training-only standardizer as Section 5 states.

When scores are formed, probabilities are clipped to `[clip,1-clip]`.

The `model` report exposes only ordinary outer worlds `E={f}`. Pair-excluded worlds used by honest selection are internal and must not be reported.

## 7. Source-to-target transport

Pool harmonized source rows. A row at source site `s` with `n_s` rows has base mass `1/(S*n_s)`.

The balance basis is, in this exact order:

1. all baseline features in `feature_order`;
2. squares from `balance.square_features` in list order;
3. products from `balance.cross_pairs` in list order.

Let `mu_T` be the target basis mean, `C=B-mu_T`, and

`w_i(lambda) = base_i exp(C_i lambda) / sum_j base_j exp(C_j lambda)`.

Solve

`sum_i w_i C_i + balance.ridge*lambda = 0`.

Final weights sum to one. `model.balance_residual` is the infinity norm of that equation. The same final baseline-only transport weights may be used by honest policy selection; they do not contain treatment, response, state, or outcome information.

## 8. Dynamic candidate rules

Each candidate has exactly `T` stage rules.

At stage 0:

`b_x = I(X[feature] > threshold)`

`d_0 = (mask >> b_x) & 1`.

At stage `t>0`:

- `b_x = I(X[feature] > threshold)`;
- `b_l = I(state_feature > state_threshold)` where `state_feature` is a named canonical state available immediately before action `t`;
- `k = 4*A_{t-1} + 2*b_x + b_l`;
- `d_t = (mask >> k) & 1`.

For observed source trajectories use observed prior action and observed state. For target simulation use the previously simulated policy action and simulated named state.

## 9. Outer-world provenance and censored backward recursion

For a world with excluded folds `E`, every object used to score a held-out fold outside the training world must have a complete training dependency graph contained in rows whose fold is not in `E`.

This includes nuisance coefficients, training-only standardizers, candidate-specific pseudo-outcomes, and continuation regressions. A cached row-wise cross-fitted prediction from another world is invalid even if it was out-of-fold for its own row.

Fix a candidate, source site, training world `E`, and an evaluation fold `h` that is in `E`. Evaluate the world's nuisance coefficients on all required rows.

For a row at risk at action stage `t`, let `g_t` be the clipped probability that `e_t` assigns to its observed action. Let `c_s` be the clipped `c_s` prediction.

At the terminal stage:

- `Qobs` is `q` with observed terminal action;
- `Qpol` replaces only the terminal action with `d_{T-1}`.

Set

`U_{T-1} = Qpol + I(A_{T-1}=d_{T-1})/g_{T-1} * R_T/c_T * (Y-Qobs)`

for rows with `R_{T-1}=1`; values outside that risk set are irrelevant and may be zeroed.

Then for `t=T-2,...,0`, and each action `a in {0,1}`:

1. continuation training rows are in the training world, have `R_t=1`, observed `A_t=a`, and `R_{t+1}=1`;
2. fit ridge-linear regression of already-constructed `U_{t+1}` on `[1,H_t]` using `ridge_continuation[t]`;
3. call its prediction `C_t^a(H_t)`.

At least one eligible row is required; positive ridge makes the fit defined even if rows are fewer than columns.

Then

`U_t = C_t^{d_t}(H_t) + I(A_t=d_t)/g_t * R_{t+1}/c_{t+1} * (U_{t+1}-C_t^{A_t}(H_t))`.

Only evaluation-fold `U_0` values enter that world's held-out score.

## 10. Cluster uncertainty for any stitched score vector

Given a score vector `phi`, normalized weights `w` on the rows being summarized, and value `v=sum_i w_i phi_i`, form site-qualified centered cluster sums

`S_g = sum_{i in g} w_i (phi_i-v)`.

For `G>1` clusters,

`se = sqrt(G/(G-1) * sum_g S_g^2)`.

The pessimistic objective is `v - lcb_z*se`.

When scoring a candidate only inside outer-training world `W_f`, restrict the final transport weights to rows with `fold != f` and renormalize those restricted weights to sum one before applying this formula.

## 11. Target transitions with vector states

For each nonterminal action stage `t` and every named state `L` in `config.stages[t].states_after`, fit a separate weighted ridge-linear transition

`L ~ [1,H_t,A_t]`

using only rows with `R_{t+1}=1`, with ridge `ridge_transition[t][j]` for state index `j`. Use final transport weights renormalized over the eligible fit rows. Its `sd` is weighted RMS residual.

The deployment transition system uses all source rows. Honest fold-`f` policy selection additionally uses a transition system fit after excluding fold `f` from every source site.

For each target row and target scenario, simulate chronologically. Scenario `shocks[t]` is a vector matching the ordered state list after stage `t`. Each simulated state equals transition mean plus its shock component times that state's transition residual `sd`. Later policy rules access simulated states by canonical name.

Scenario weights sum to one.

Report scenario-weighted target quantities:

- `stage_rates[t]`: mean expected action at stage `t`;
- `switch_rate`: mean fraction of adjacent stage pairs whose actions differ;
- `expected_cost = sum_t costs[t]*stage_rates[t]`;
- every group-stage rate requested by `group_stage_bounds`, under key `"s"+stage+":"+group`;
- every named state mean requested by `state_bounds`.

A candidate is feasible iff all inclusive lower/upper stage-rate, group-stage, state-mean, expected-cost, and switch-rate constraints hold. Use `1e-12` numerical slack on inclusive comparisons.

## 12. Deployment policy versus honest selection value

This distinction is central.

### Deployment policy

For every candidate:

1. test feasibility using the full-source transition system;
2. obtain a cross-fitted score by scoring fold `f` with nuisance/continuation world `E={f}` for every fold and source;
3. combine all held-out rows with final transport weights and Section 10 cluster uncertainty.

Among feasible candidates, maximize pessimistic objective. Objective differences at most `policy.tie_tolerance` tie; lexicographically smaller id wins. `policy.json` reports this deployment candidate and its deployment value/se/objective and target feasibility summaries.

### Honest value of the policy-selection procedure

If `selection.honest=false`, `value`, `bootstrap`, and `sensitivity` use the deployment candidate and every `selection_ids` entry is the deployment id.

If `selection.honest=true`, the value report must estimate the complete policy-selection procedure without letting evaluation fold `f` participate in choosing the policy that is scored on `f`.

For each outer evaluation fold `f`:

1. fit the fold-excluded target transition system (Section 11) and determine candidate feasibility without fold `f` source rows;
2. for each feasible candidate, construct a selection score inside `W_f={fold != f}` by iterating every `h != f`:
   - use nuisance world `E={f,h}`;
   - run the full censored backward recursion with continuation fits trained only outside `f` and `h`;
   - score fold `h`;
3. stitch the `h != f` scores, restrict the final transport weights to `W_f`, renormalize them, and compute candidate value/se/objective by Section 10;
4. choose the fold-`f` candidate by `selection.tie_tolerance` and lexicographic id tie-breaking;
5. score only fold `f` with that chosen candidate using ordinary outer world `E={f}`.

After all folds, stitch those held-out fold contributions over all sites in original row order. Using the original final transport weights, compute the honest `value.estimate`, `value.se`, and `value.lcb`.

Therefore `value.estimate` is generally **not** the same quantity as `policy.value`. `audit.selection_ids` records the chosen id for every fold in ascending fold order.

## 13. Bootstrap and terminal-missingness sensitivity

Bootstrap is based on the honest stitched score vector from Section 12 (or the deployment candidate when honest selection is disabled). With its value `v`, use its centered cluster sums. For replicate `b` and exact cluster string `c`, hash UTF-8 text

`str(bootstrap_seed) + "|" + str(b) + "|" + c`.

Sign is +1 iff the low bit of the first SHA-256 digest byte is one, else -1. Replicate value is `v + sum_g sign(b,g) S_g`. Report sample SD (`ddof=1`) and linear quantiles 0.025, 0.5, 0.975.

For terminal-missingness sensitivity, compute held-out terminal `q` residual RMS values `sigma0` and `sigma1` among `R_T=1`, split by observed terminal action.

For a held-out row, use the fold-specific selected policy when honest selection is enabled. Let `M` indicate that all observed treatment actions match that policy, `G` be the product of observed-action propensity probabilities over all treatment stages, `Cprev` the product of `c_s` for `s=1,...,T-1`, and `c_T` terminal observation probability. Rows with `R_{T-1}=0` contribute zero. Otherwise leverage contribution is

`M/(G*Cprev) * (1-c_T) * (sigma1 if d_{T-1}=1 else -sigma0)`.

Transport-weighted mean is `leverage`. For delta, `value(delta)=honest_value+delta*leverage`. Use exactly `[-Gamma,-Gamma/2,0,Gamma/2,Gamma]` where `Gamma=sensitivity_gamma`; lower and upper are the extrema.

## 14. Exact output schemas

### model

```json
{
  "feature_order":["x0"],
  "stages":3,
  "state_dimensions":[2,1],
  "balance_lambda":[0.0],
  "balance_residual":0.0,
  "transitions":[
    {"stage":0,"states":[{"name":"l1_0","coef":[0.0],"sd":0.0}]}
  ],
  "sites":[{
    "site_id":"site_0",
    "schema_id":"schema",
    "fold_models":[{
      "fold":0,
      "selected":{"e0":{"basis":"raw","lambda":0.0},"e1":{"basis":"hinge","lambda":0.0},"e2":{"basis":"raw","lambda":0.0},"c1":{"basis":"raw","lambda":0.0},"c2":{"basis":"raw","lambda":0.0},"c3":{"basis":"hinge","lambda":0.0},"q":{"basis":"hinge","lambda":0.0}},
      "e0":{"basis":"raw","knots":[],"coef":[0.0]},
      "e1":{"basis":"hinge","knots":[{"variable":"x0","quantile":0.35,"value":-0.3},{"variable":"x0","quantile":0.65,"value":0.4}],"coef":[0.0]},
      "e2":{"basis":"raw","knots":[],"coef":[0.0]},
      "c1":{"basis":"raw","knots":[],"coef":[0.0]},
      "c2":{"basis":"raw","knots":[],"coef":[0.0]},
      "c3":{"basis":"hinge","knots":[{"variable":"l2_0","quantile":0.35,"value":-0.2},{"variable":"l2_0","quantile":0.65,"value":0.5}],"coef":[0.0]},
      "q":{"basis":"hinge","knots":[{"variable":"x0","quantile":0.35,"value":-0.3},{"variable":"x0","quantile":0.65,"value":0.4}],"coef":[0.0]}
    }]
  }]
}
```

`state_dimensions[t]` is the number of states after nonterminal stage `t`. Fold model kinds are exactly `e0...e{T-1}`, `c1...cT`, and `q`. Each nuisance object contains exactly `basis`, `knots`, and `coef`. `knots` is a list of `{variable,quantile,value}` objects in raw-design-column order and then configured quantile order. Raw-basis fits therefore report `[]`. `coef` is the coefficient vector on the expanded raw (unstandardized) design. The `selected` object repeats the chosen basis id and lambda for every nuisance kind.

### value

```json
{"estimate":0.0,"se":0.0,"lcb":0.0,"clusters":0}
```

### bootstrap

```json
{"reps":0,"mean":0.0,"sd":0.0,"quantiles":{"0.025":0.0,"0.5":0.0,"0.975":0.0}}
```

### sensitivity

```json
{"gamma":0.0,"sigma0":0.0,"sigma1":0.0,"lower":0.0,"upper":0.0,
 "curve":[{"delta":0.0,"value":0.0}],"leverage":0.0}
```

`curve` has exactly five rows in ascending delta order.

### policy

```json
{
  "id":"p0000",
  "candidate":{},
  "value":0.0,
  "se":0.0,
  "objective":0.0,
  "stage_rates":[0.0],
  "expected_cost":0.0,
  "switch_rate":0.0,
  "group_stage_rates":{"s2:g_high":0.0},
  "state_means":{"l2_0":0.0},
  "evaluated_candidates":0,
  "feasible_candidates":0
}
```

`candidate` must equal the selected object from `config.policy_candidates` exactly.

### audit

```json
{
  "data_release":0,
  "source_sites":["site_0"],
  "source_schemas":["schema"],
  "target_schema":"target-schema",
  "source_rows":0,
  "target_rows":0,
  "features":0,
  "folds":0,
  "stages":0,
  "state_dimensions":[2,1],
  "clusters":0,
  "candidates":0,
  "honest_selection":true,
  "selection_ids":[{"fold":0,"id":"p0000"}],
  "selected_ridge_counts":{"e0":{},"c1":{},"q":{}},
  "selected_basis_counts":{"e0":{},"c1":{},"q":{}}
}
```

Ridge-count keys use normal JSON string conversion of selected numeric ridge values. Basis-count keys are selected basis ids. Only values actually selected need appear.

## 15. Numerical grading

The request tolerance object is informational; the verifier uses the same scales.

- coefficient arrays: `atol=7e-4`, `rtol=7e-5`;
- ordinary scalar reports: `atol=6e-5`, `rtol=6e-6`;
- policy values/rates/means: `atol=1.2e-4`, `rtol=7e-6`.

Data-release identifier, schema ids, selected basis ids, selected ridge values, nuisance knot key sets/order, candidate id/object, selection ids, state dimensions/names, counts, key sets, stage/fold count, source-order arrays, and required ordering are exact. Learned knot values and coefficient arrays use the coefficient tolerance.
