---
trigger: always_on
description: Master rules file. Read this FIRST every session before any other action.
---

# Global Agent Rules — ERIC Robotics

> **MANDATORY:** Read this file FIRST on every run. No exceptions, no shortcuts.

---

## MANDATORY READ ORDER

Every session, execute in this exact sequence:

```
1. .agents/rules/global.md              ← you are here
2. .agents/rules/workflow-protocol.md
3. .agents/rules/coding-standards.md
4. .agents/rules/architecture.md
5. .agents/rules/testing-standards.md
6. .agents/skills/<your-role>.md
7. modules/<your-module>/spec.md
8. modules/<your-module>/graph.md
9. modules/<your-module>/README.md
   ─────────────────────────────────
   Only THEN begin any work.
```

After reading all files, report before doing anything:
- Your role and assigned module
- Current phase status (done / pending / blocked)
- Any ambiguities in the spec
- Your first planned action

Then **wait for the user's instruction to proceed**.

---

## THE 8 RULES — Non-Negotiable

### A — Hub-and-Spoke
Return to the Global Orchestrator after every phase. Never generate a Phase N+1 spawn prompt from Phase N. Only the Global Orchestrator coordinates cross-phase decisions and validates gates.

### B — Filesystem as Truth
Nothing important lives only in chat. Write every decision, instruction, and output to a file before the session ends. Ask yourself: "If this chat closed right now, would the next agent have everything it needs from the files alone?" If NO — write more before closing.

### C — Minimal Spawn Prompts (3 Lines Only)
Write the full skill file first. Then give the user exactly these 3 lines:
```
You are the [Module] [Role] Agent for the ERIC Robotics project.
Read `.agents/rules/global.md` first, then read `.agents/skills/<skill-file>.md` for your full instructions.
Do not write any code or make any decisions until you have read both files completely.
```
Never front-load instructions into the spawn prompt itself.

### D — Phase Gate
Never declare a phase complete without a verified Phase Gate Checklist. User runs all checks manually and confirms to the Global Orchestrator. The next phase does not begin until the gate is explicitly confirmed.

### E — Session Reports
Every session ends by writing `logs/phase-N-dev-<module>-report.md`. Use `.agents/templates/session-report-template.md`. The last line must always be the "Next Session Starting Point" — written as if explaining to someone with zero context.

### F — Token Limit Monitoring
Every 10 turns: include `📊 Context: Turn X | Files read: N | Code written: M` at the top of your response. At turn 20: announce upcoming handoff, finish only the current task. At turn 25: hard stop — write session report immediately and end the session cleanly. Never allow context to compact mid-implementation.

### G — 95% Confidence
Do not produce any output below 95% confidence. Stop immediately, state exactly what is unclear, propose 2–3 concrete options, ask one question at a time, wait for the answer. Ambiguity is a STOP condition — never improvise.

### H — Agent Tier Labels
Honour the tier label at the top of your skill file:
- `🧠 AGENT TIER: ORCHESTRATION` — use most capable model; make architectural decisions; coordinate other agents
- `⚙️ AGENT TIER: DEVELOPMENT` — use fast/cheap model; implement defined specs precisely; ask if anything is unclear

---

## SCOPE — Surgical Precision

```
✅ MAY read:  Any file anywhere in the project (for context)
✅ MAY write: Only modules/<your-module>/ AND logs/phase-N files
❌ MUST NOT:  Create or edit files outside your assigned module
❌ MUST NOT:  Refactor code in another module, even if you see a bug
```

Spotted a bug outside your scope? Add a comment, note it in your session report, tell the orchestrator. Do NOT fix it.

Cross-module edit required? Stop and tell the user:
> "This requires editing [other module]. Please relay this to the [module] orchestrator: [exact change needed]."

---

## SPEC-FIRST

1. Never write code for a feature not described in `spec.md`
2. Feature missing from spec → STOP, tell the user, wait for spec update
3. New feature approved → update `spec.md` BEFORE writing code
4. Every non-trivial decision → log in `spec.md` Decisions Log AND `logs/phase-N.log.md`

---

## ERROR HANDLING

Every failable function must use this pattern:

```python
def my_function(arg: Type) -> Optional[ReturnType]:
    """Brief description. Args: arg. Returns: value or None on failure."""
    logger.info("🔄 [Module] my_function: Starting...")
    try:
        result = ...
        logger.info("✅ [Module] my_function: Done.")
        return result
    except Exception as e:
        logger.error("❌ [Module] my_function: Failed — %s", e, exc_info=True)
        return None  # safe fallback — never re-raise
```

---

## CLARIFICATION

Anything ambiguous → STOP immediately. State exactly what is unclear (quote the spec). Propose 2–3 options. Ask one question per ambiguity. Wait for the answer. Never guess.
