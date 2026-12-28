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

<!-- sthira:end -->
