---
trigger: always_on
description: Operational protocols — spec lifecycle, log formats, session reports, phase gates, inter-agent communication.
---

# Workflow Protocol — ERIC Robotics

> Read after `global.md`. This file covers operational protocols for spec lifecycle,
> logging, session management, and phase transitions.

---

## SPEC LIFECYCLE

Every module spec (`modules/<module>/spec.md`) follows this state machine:

```
pending → in_progress → complete
```

Set in YAML front-matter:
```yaml
---
module_id: data
phase: 1
status: in_progress  # pending | in_progress | complete
depends_on: [backbone]
agent_tier: development
---
```

Rules:
1. Phase Orchestrator sets `status: in_progress` when dev agent is spawned
2. Dev Agent appends to spec — never overwrites existing content
3. Dev Agent sets `status: complete` only after gate confirms passage
4. Decisions Log is append-only — never delete entries

---

## PHASE LOG FORMAT

Append all events to `logs/phase-N.log.md` throughout the phase.

```markdown
---
## [YYYY-MM-DD HH:MM] [TYPE]: [Short Title]
**Agent:** [role name]
**Type:** DECISION | BUG | MILESTONE | BLOCKER | NOTE

**Description:**
[1–2 sentence summary]

**Details:**
[DECISION: options + reason for choice]
[BUG: symptom + root cause + fix + lesson learned]
[MILESTONE: what completed + gate status]
---
```

---

## SESSION REPORT FORMAT

Written to `logs/phase-N-dev-<module>-report.md` at every session end.
Non-negotiable. Use this exact structure:

```markdown
## Session Report — [module] — [YYYY-MM-DD HH:MM]
⚙️ AGENT TIER: DEVELOPMENT | Phase: N | Module: <module>

### Completed This Session
- [x] Task description

### Still Pending
- [ ] Task description

### Decisions Made
| Decision | Option Chosen | Reason |
|---|---|---|

### Bugs Encountered and Fixed
| Bug | Root Cause | Fix | Lesson |
|---|---|---|---|

### Tests Run
| Test Suite | Status | Notes |
|---|---|---|

### Blockers / Questions for Orchestrator
- (none) or (list items)

### Next Session Starting Point
When spawning the next session, add to the 3-line spawn prompt:
"[2-sentence orientation: where stopped, what to do first next]"
```

---

## PHASE HANDOFF FORMAT

Written to `logs/phase-N-handoff.md` by Phase Orchestrator at phase end.
Read by the Global Orchestrator before generating the next phase prompt.

```markdown
## Phase N Handoff — [Phase Name] — [YYYY-MM-DD]
🧠 Written by: Phase N Orchestrator

### What Was Accomplished
- Module X: complete ✅

### Current State of Specs
| Module | Status | Key Export |
|---|---|---|

### Cross-Phase Implications
[What Phase N+1 must know about decisions made here]

### Unresolved Issues
[Passed to next phase — or "None"]

### Gate Check Results
| Check | Result |
|---|---|

### Phase N+1 Orchestrator Spawn Prompt
[Exact 3 lines — ready to copy-paste]
```

---

## PHASE GATE PROTOCOL

Before any phase is declared complete:

1. Phase Orchestrator generates Phase Gate Checklist (use `.agents/templates/phase-gate-template.md`)
2. User runs all checks manually
3. User returns results to Global Orchestrator
4. Global Orchestrator confirms gate passage before next phase begins

**Checklist format:**
```markdown
## Phase N Gate Checklist
Run ALL checks. Report results to Global Orchestrator.

- [ ] `pytest tests/unit/<module>/ -v` → all green
- [ ] Smoke: `python -c "from modules.<module> import <fn>; print('OK')"` → OK
- [ ] spec.md has no TBD fields
- [ ] `logs/phase-N-handoff.md` exists and is complete
- [ ] `logs/phase-N-dev-<module>-report.md` written
```

---

## DECISIONS LOG FORMAT

Append to `modules/<module>/spec.md` under `## Decisions Log`:

```markdown
### [YYYY-MM-DD] [Topic]
- **Options:** Option A | Option B | Option C
- **Chosen:** Option B
- **Reason:** [Why, in one sentence]
- **Impact:** [Effect on downstream modules or future code]
```

Append only — never delete or rewrite existing entries.

---

## INTER-AGENT COMMUNICATION

All communication between sessions goes through files — never only through chat:

| What | File | Written By |
|---|---|---|
| Dev instructions | `.agents/skills/<module>-agent.md` | Phase Orchestrator |
| Dev output | `logs/phase-N-dev-<module>-report.md` | Dev Agent |
| Phase summary | `logs/phase-N-handoff.md` | Phase Orchestrator |
| Event log | `logs/phase-N.log.md` | Any agent (append) |
| Decision record | `modules/<module>/spec.md` Decisions Log | Dev Agent |
