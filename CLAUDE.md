## Agent skills

### Issue tracker

Issues live as local markdown files under `.scratch/<feature>/` (no remote tracker). See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

### Plan before a context reset

A plan that is to be carried out after the context is cleared (`/clear`, compaction, handoff to a fresh session) is first written to a file in the repository. Chat history is never the only copy.

- Feature work: `.scratch/<feature-slug>/plan.md`, beside `spec.md`. A plan for one ticket goes into that ticket under a `## Plan` heading.
- Experiment or run: the preregistration `docs/PREREG_<NAME>.md`, written before the run starts.
- An architecture decision made while planning: an ADR in `docs/adr/`.

The plan names the files to touch, the steps in order, the checks that show each step is done, and the open questions. The new session starts by reading that file and works only from the recorded plan. If the work departs from an editable plan, the file is updated first. Frozen preregistrations remain unchanged: record handoff updates in a separate file, read it alongside the preregistration when resuming, and follow the preregistration's deviation and new-experiment rules.
