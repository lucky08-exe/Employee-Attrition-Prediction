# Project instructions

This repository is for the Kaggle Employee Attrition prediction project. Preserve
existing application behavior and competition data unless the user requests changes.

## Sthira decisions

- Consult the connected Sthira MCP server when project decisions or preferences are relevant.
- Before implementing a change that could conflict with a settled decision, call `check` with the proposed plan.
- When the user makes a new explicit decision, call `propose` to record it for review. Proposed entries are not settled until the user confirms them in Sthira.
- If Sthira reports a contradiction, explain the conflict and ask the user whether to keep the settled decision or supersede it before proceeding.
- Refresh the managed context with `sthira sync AGENTS.md` when settled decisions change. Edit instructions outside the managed block by hand.

<!-- sthira:start -->
## Settled context (managed by Sthira; do not edit by hand)
Respect these. If your work would contradict one, stop and ask the user first.

### Decisions
- Predict employee attrition probabilities. Because: README states the competition objective is predicting the probability of attrition = Yes. _(source: via MCP, 2026-12-28)_
- Use ROC AUC for validation. Because: README identifies ROC AUC as the competition scoring metric. _(source: via MCP, 2026-12-28)_
- Keep competition data and generated predictions out of Git. Because: README explicitly instructs this; .gitignore currently excludes the training and test CSVs. _(source: via MCP, 2026-12-28)_

<!-- sthira:end -->
