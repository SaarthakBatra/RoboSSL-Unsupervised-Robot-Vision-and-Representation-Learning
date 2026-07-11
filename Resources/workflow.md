# Modular AI-Driven Development Workflow
### A Reusable Framework for Spec-Driven, Multi-Agent Project Development

> **Purpose:** This document captures the complete workflow for building software projects
> using a team of specialised AI agents coordinated through a spec-driven, modular system.
> It is intentionally written to be **project-agnostic** — copy it to any future project
> and adapt the phase names and module names to your domain.
>
> **Author:** Generated during ERIC Robotics project planning, 2026-07-06
> **Version:** 1.1
> **Changelog:** v1.1 — Added Section 4b: Antigravity 2.0 Platform Specifics (12,000-char limit, activation triggers, YAML front-matter, split rules strategy)

---

## Table of Contents

1. [Philosophy](#1-philosophy)
2. [Agent Hierarchy](#2-agent-hierarchy)
3. [The 8 Golden Rules](#3-the-8-golden-rules)
4. [The `.agents/` Directory Structure](#4-the-agent-directory-structure)
5. [Antigravity 2.0 Platform Specifics](#5-antigravity-20-platform-specifics)
6. [The Three Document Types](#6-the-three-document-types-per-module)
7. [Session Management](#7-session-management)
8. [Phase Management](#8-phase-management)
9. [Log Structure](#9-log-structure)
10. [How to Adapt for Future Projects](#10-how-to-adapt-for-future-projects)
11. [Quick Reference Card](#11-quick-reference-card)

---

## 1. Philosophy

### The Core Problem This Solves

AI coding agents are powerful but have three critical weaknesses:
1. **Context limits** — they forget earlier decisions as conversations grow
2. **Scope creep** — without boundaries, they touch files they shouldn't
3. **Context loss** — if a chat session closes, all reasoning is gone

This workflow solves all three by treating the **filesystem as the single source of truth** and the **agent as a stateless worker** that can always reconstruct full context from files alone.

### The Three Pillars

| Pillar | Principle |
|---|---|
| **Spec-First** | No code is written without a spec entry. The spec is the contract. |
| **Modular Isolation** | Each agent owns exactly one module. It can read anything, write only its module. |
| **Filesystem as Truth** | Every decision, instruction, and output lives in a file — never only in chat. |

### The Confidence Mandate

**Every agent in this system — orchestrator or developer — must reach ≥95% confidence before providing any output.**
- Below 95%: ask targeted follow-up questions, wait for answers, reassess
- Never guess, never assume — ambiguity is a STOP condition
- This applies to: plans, code, spec updates, architectural decisions, everything

---

## 2. Agent Hierarchy

The system uses four tiers of agents, each with a distinct role and scope.

```
┌──────────────────────────────────────────────────────────┐
│  TIER 0: PLANNING CONVERSATION                           │
│  Role: One-time setup. Creates all .agents/ files,        │
│        templates, module skeletons, and this document.   │
│        Provides spawn prompt for the Global Orchestrator.│
│        This conversation's role ENDS after file setup.   │
│  Model: Most capable (Orchestration tier)                │
│  Lifespan: Single session                                │
└──────────────────────────┬───────────────────────────────┘
                           │ Provides spawn prompt for ↓
┌──────────────────────────▼───────────────────────────────┐
│  TIER 1: GLOBAL ORCHESTRATOR                             │
│  🧠 AGENT TIER: ORCHESTRATION                            │
│  Role: Permanent hub. User ALWAYS returns here between   │
│        phases. Holds the full project picture.           │
│        Reads implementation_plan.md + all phase logs.    │
│        Validates phase gates. Generates phase orch       │
│        spawn prompts. Never directly implements code.    │
│  Model: Most capable (Orchestration tier)                │
│  Lifespan: Entire project (return to this chat always)   │
└──────┬────────────────────────────────────────────┬──────┘
       │ Gives 3-line spawn prompt for ↓            │ Returns here after each phase ↑
┌──────▼──────────┐                       ┌─────────▼──────┐
│ TIER 2:         │                       │ TIER 2:        │
│ PHASE N         │                       │ PHASE N+1      │
│ ORCHESTRATOR    │                       │ ORCHESTRATOR   │
│ 🧠 ORCHESTRATION│                       │ 🧠 ORCHESTRATION│
│                 │                       │                │
│ Fills module    │                       │ Fills next     │
│ spec.md.        │                       │ module spec.md │
│ Writes dev      │                       │ etc.           │
│ agent skill     │                       │                │
│ file. Produces  │                       │                │
│ phase gate      │                       │                │
│ checklist.      │                       │                │
└──────┬──────────┘                       └────────────────┘
       │ Gives 3-line spawn prompt for ↓
┌──────▼──────────────────────────────────────────────────┐
│  TIER 3: DEVELOPMENT AGENT                              │
│  ⚙️ AGENT TIER: DEVELOPMENT                             │
│  Role: Implements exactly one module. Reads spec, codes, │
│        writes session reports. Can span multiple        │
│        sessions for large modules.                      │
│  Model: Fast, cheap (Flash / Haiku tier)                │
│  Lifespan: One session per module (or sub-session)      │
└─────────────────────────────────────────────────────────┘
```

### Key Principle: Hub-and-Spoke, Never Chain

```
❌ WRONG — Chain model (context bleeds and gets lost):
Phase 0 Orch → Phase 1 Orch → Phase 2 Orch → Phase 3 Orch

✅ CORRECT — Hub-and-spoke (Global Orchestrator always knows everything):
           Global Orchestrator (hub)
          /        |        |        \
    Phase 0    Phase 1   Phase 2   Phase 3
    Orch       Orch      Orch      Orch
```

---

## 3. The 8 Golden Rules

These rules are **hardcoded in `.agents/rules/global.md`** and apply to every agent in the system without exception.

---

### Rule A — Hub-and-Spoke (Never Chain Orchestrators)

**What it means:** After every phase, the user returns to the Global Orchestrator. Phase orchestrators NEVER directly give the spawn prompt for the next phase orchestrator — only the Global Orchestrator does.

**Why:** Each new phase orchestrator starts fresh. Only the Global Orchestrator has read all phase logs and can catch cross-phase implications.

**In practice:**
```
Phase N completes → User goes back to Global Orchestrator
→ Global Orchestrator reads phase-N-handoff.md + all previous logs
→ Validates gate → Generates Phase N+1 Orchestrator spawn prompt
→ User spawns Phase N+1 Orchestrator
```

---

### Rule B — Filesystem as the Single Source of Truth

**What it means:** Nothing important lives only in chat. Every decision, plan, instruction, and output must be written to a file before the conversation ends.

**Why:** Chat history can be compacted, lost, or closed. Files in the repository persist forever.

**Three mandatory file types for inter-agent communication:**

| File | Written by | When |
|---|---|---|
| `.agents/skills/<module>-agent.md` | Phase Orchestrator | Before spawning dev agent |
| `logs/phase-N-dev-<module>-report.md` | Dev Agent | At end of every session |
| `logs/phase-N-handoff.md` | Phase Orchestrator | At end of phase |

---

### Rule C — Minimal Spawn Prompts (3 Lines Only)

**What it means:** The prompt you paste into a new chat to spawn any agent is always exactly 3 lines. The full instructions are in a file the agent reads itself.

**Why:** Long prompts are error-prone to copy-paste and create inconsistency. 3 lines are reproducible.

**Template:**
```
You are the [Module Name] [Role] Agent for the [Project Name] project.
Read `.agents/rules/global.md` first, then read `.agents/skills/<skill-file>.md` for your full instructions.
Do not write any code or make any decisions until you have read both files completely.
```

**What the skill file contains:** Role identity, scope, phase deliverables, forbidden zones, exit criteria, and agent tier label.

---

### Rule D — Phase Gate Before Advancing

**What it means:** Before any phase is declared complete and the next begins, a Phase Gate Checklist must be passed. The user runs the checks manually and confirms to the Global Orchestrator.

**Why:** Prevents optimistic phase completion. Ensures real, verifiable progress.

**Gate checklist format** (generated by Phase Orchestrator, defined in `.agents/templates/phase-gate-template.md`):
```markdown
## Phase N Gate Checklist

Run these checks and confirm ALL pass before returning to Global Orchestrator:

- [ ] Command 1: `pytest tests/unit/<module>/ -v` → all green
- [ ] Command 2: [specific import/smoke test]
- [ ] Spec check: `modules/<module>/spec.md` has no TBD fields
- [ ] Log check: `logs/phase-N-handoff.md` exists and is complete
```

---

### Rule E — Mandatory Session Reports

**What it means:** Every dev agent session — whether it finishes a module completely or stops mid-way — ends by writing a structured report to `logs/phase-N-dev-<module>-report.md`.

**Why:** The next session of the same agent (or a fresh agent) must be able to continue without you explaining anything. The report IS the context transfer.

**The most important line in every report:**
```markdown
### Next Session Starting Point
When you spawn the next session for this module, include this addition to the spawn prompt:
"[Exact 2-sentence orientation — where we left off, what to do first]"
```

**Format:** Defined in `.agents/templates/session-report-template.md`

---

### Rule F — Token Limit Self-Monitoring

**What it means:** Every agent monitors its own context consumption and proactively triggers a session handoff before limits are hit.

**Why:** Context compaction mid-implementation causes partial outputs, lost reasoning, and broken state.

**The monitoring protocol:**
```
Every 10 conversation turns:
→ Agent includes a context status line at the top of its response:
  "📊 Context Status: Turn 12/~25 | Files read: 4 | Code sections written: 2"

At Turn 20 (or earlier if many large files read):
→ Agent says: "⚠️ CONTEXT APPROACHING LIMIT — I will prepare a session handoff after this task."

At Turn 25 (hard limit):
→ Agent STOPS all code writing
→ Writes complete session report to logs/
→ Provides Next Session Starting Point
→ Ends session cleanly
```

**Rule of thumb:** 20 turns = plan a handoff. 25 turns = mandatory handoff. Earlier if many large files have been read.

---

### Rule G — 95% Confidence Threshold

**What it means:** Every agent must reach ≥95% confidence in its understanding before providing any output, plan, code, or decision.

**Why:** Guessing in a spec-driven system contaminates the spec, which contaminates every agent that reads it.

**In practice:**
- If the spec has an ambiguous requirement → STOP, ask the phase orchestrator
- If the interface contract from another module is unclear → STOP, re-read that module's spec.md
- If a design decision has multiple valid options → STOP, present options, wait for guidance

---

### Rule H — Agent Tier Labels

**What it means:** Every skill file and every spawn prompt explicitly states which model tier should be used.

**Why:** Using an expensive orchestration model for repetitive dev work wastes money. Using a cheap dev model for complex orchestration causes quality failures.

**Labels:**
```
🧠 AGENT TIER: ORCHESTRATION
Use your most capable model (e.g., Claude Sonnet, Gemini Pro, GPT-4o).
This agent makes architectural decisions and coordinates other agents.

⚙️ AGENT TIER: DEVELOPMENT
Use a fast, cost-effective model (e.g., Gemini Flash, Claude Haiku).
This agent implements well-defined specs. Decisions are already made.
```

---

## 4. The `.agents/` Directory Structure

```
.agents/
│
├── rules/                          ← Injected by platform activation triggers
│   ├── global.md                   ← trigger: always_on | ≤4,000 chars | FIRST file read
│   ├── workflow-protocol.md        ← trigger: always_on | ≤5,000 chars
│   ├── coding-standards.md         ← trigger: model_decision | ≤5,000 chars
│   ├── architecture.md             ← trigger: model_decision | ≤5,000 chars
│   └── testing-standards.md        ← trigger: model_decision | ≤5,000 chars
│
├── skills/                         ← Agent spawn prompts (full instructions)
│   │                                 No documented character limit for skill files.
│   ├── global-orchestrator.md      ← The Global Orchestrator's full brief
│   ├── phase-N-orchestrator.md     ← Skeleton; filled by Global Orch when needed
│   └── <module>-agent.md           ← Skeleton; filled by Phase Orch before spawning
│
└── templates/                      ← Reusable document skeletons
    ├── spec-template.md            ← Module spec (agent-readable, machine-dense)
    ├── graph-template.md           ← Data flow + dependency + decision graphs
    ├── readme-template.md          ← User-facing narrative
    ├── session-report-template.md  ← Dev agent end-of-session report
    ├── handoff-template.md         ← Phase orchestrator end-of-phase handoff
    └── phase-gate-template.md      ← Phase gate verification checklist
```

> **⚠️ Character Limit:** Each file in `.agents/rules/` is limited to **12,000 characters** by the Antigravity 2.0 platform. Files exceeding this limit are truncated silently. Keep all rules files well under this limit. Use the split strategy above (≤5,000 chars each) for safety margin.

---

## 5. Antigravity 2.0 Platform Specifics

> This section applies when running agents in the **Antigravity 2.0** chat environment.
> For other platforms, adapt accordingly.

### 5.1 Rules File Limits

| Constraint | Value |
|---|---|
| **Max characters per rules file** | 12,000 (hard limit — enforced by platform) |
| **Folder location** | `.agents/rules/` (legacy, confirmed working) or `.agents/rules/` (new standard) |
| **File format** | Markdown only |
| **Cross-file references** | Supported via `@filename` syntax inside rule files |
| **Skills files** | No documented character limit |

### 5.2 Activation Triggers

Each rules file must declare its activation trigger using YAML front-matter:

```yaml
---
trigger: always_on
description: Brief description of what this rule file covers.
---
```

| Trigger | Behaviour | Use For |
|---|---|---|
| `always_on` | Injected into every agent prompt automatically | `global.md`, `workflow-protocol.md` — non-negotiable rules |
| `model_decision` | Agent decides whether to load based on task relevance | `coding-standards.md`, `architecture.md`, `testing-standards.md` |
| `manual` | Only loaded when explicitly `@mentioned` by user | Long reference docs rarely needed |
| `glob` | Loads when files matching a pattern are in context | Language-specific rules (e.g., `*.py` triggers Python standards) |

### 5.3 The Split Rules Strategy

Because `global.md` is `always_on` and injected into every prompt, it must be **short and directive** — not explanatory. Full explanations belong in `workflow.md` (this file) and in skill files.

| File | Trigger | Target Size | Content |
|---|---|---|---|
| `global.md` | `always_on` | ≤4,000 chars | 8 rules (directive only), read order, scope, spec-first, error template |
| `workflow-protocol.md` | `always_on` | ≤5,000 chars | Log formats, spec lifecycle, phase gate detail, session report format |
| `coding-standards.md` | `model_decision` | ≤5,000 chars | Python/ML code quality, type hints, docstrings, testing patterns |
| `architecture.md` | `model_decision` | ≤5,000 chars | Module DAG, import contracts, forbidden zones |
| `testing-standards.md` | `model_decision` | ≤5,000 chars | Gate conditions, pytest structure, smoke test spec |

### 5.4 Rules vs Skills — Key Distinction

| | Rules | Skills |
|---|---|---|
| **Purpose** | Passive guardrails — always or conditionally applied | Active capabilities — loaded when the task matches |
| **Character limit** | 12,000 chars per file | No documented limit |
| **Location** | `.agents/rules/` | `.agents/skills/` |
| **Best for** | Coding standards, safety policies, scope rules | Agent-specific briefs, complex procedures, spawn prompts |
| **When to use** | Non-negotiable constraints across all tasks | Module-specific instructions, role-specific knowledge |

**Practical rule:** If it must apply to every agent → Rules file. If it applies to one specific agent → Skill file.

### 5.5 Registration

Rules files are registered through the Antigravity 2.0 **Customizations** panel:
1. Click `...` dropdown → Navigate to **Rules** panel
2. Click **+ Workspace** to add a new workspace rule
3. Point to the file and set the activation trigger

Skill files in `.agents/skills/` are loaded by agents that read them directly via `view_file` — no platform registration needed.

---

### Mandatory Read Order for Every Agent

```
1. .agents/rules/global.md              ← non-negotiable FIRST
2. .agents/rules/workflow-protocol.md
3. .agents/rules/coding-standards.md
4. .agents/rules/architecture.md
5. .agents/rules/testing-standards.md
6. .agents/skills/<your-role>.md        ← your specific instructions
7. modules/<your-module>/spec.md       ← what you must build
8. modules/<your-module>/graph.md      ← how data flows
9. modules/<your-module>/README.md     ← current state + decisions
   Only THEN begin any work.
```

---

## 6. The Three Document Types Per Module

Every module has exactly three documents. They serve different audiences and purposes.

### `spec.md` — For Agents (Machine-Dense)

**Audience:** AI agents — must be unambiguous, structured, complete.
**Format:** YAML front-matter + structured markdown sections.
**Written by:** Orchestrator fills skeleton → dev agent appends as it works.

Key sections:
```yaml
---
module_id: data
phase: 1
status: in_progress  # pending | in_progress | complete
depends_on: [backbone]
agent_tier: development
---
```
Then markdown sections:
- `## Inputs` — exact types, shapes, sources
- `## Outputs` — exact types, shapes, destinations
- `## Interface Contract` — what this module exports (function signatures)
- `## Configuration` — all hyperparameters as a Config dataclass
- `## Error Registry` — known errors + solutions (appended by dev agent)
- `## Decisions Log` — append-only; every non-trivial decision logged
- `## Usage Examples` — copy-paste code showing how to use this module

### `graph.md` — For Both Agents and Humans

Three sections in one file:

**Section 1 — Data Flow DAG:**
```
Raw frames (PNG)
     ↓ [frame_extractor.py: uniform stride]
Sampled frames (≤500)
     ↓ [transforms.py: SimCLR augmentation]
Augmented pairs (Tensor[B, 2, 3, 224, 224])
     ↓ [dataloader.py: get_dataloaders()]
DataLoader (unlabeled) + DataLoader (labeled)
```

**Section 2 — Dependency Graph:**
```
backbone ←─── data ←─── ssl ←─── finetune ←─── visualization
                                              └─── metrics
```

**Section 3 — Decision Graph (ADR-style log):**
```markdown
### [2026-07-06] Decision: Augmentation library choice
**Options:** torchvision.transforms vs. albumentations vs. kornia
**Chosen:** torchvision.transforms
**Reason:** Zero extra dependency; sufficient for SimCLR standard augmentations.
**Impact:** No GPU-accelerated augmentation (acceptable at this dataset scale).
```

### `README.md` — For Humans (Narrative)

**Audience:** You, reviewers, future developers.
**Format:** Prose + tables. Tell a story.
**Written by:** Dev agent updates after each session.

Key sections:
- **What this module does** (one paragraph)
- **How to run it** (copy-paste commands)
- **Configuration** (key parameters and what they do)
- **Example outputs** (with screenshots/plots where relevant)
- **Known issues and workarounds**
- **Decision narrative** — WHY choices were made, not just what

---

## 7. Session Management

### Starting a New Agent Session

1. **Orchestrator writes skill file first:** The phase orchestrator fills `.agents/skills/<module>-agent.md` completely.
2. **You spawn with 3 lines:**
   ```
   You are the [Module] Development Agent for the [Project] project.
   Read `.agents/rules/global.md` first, then read `.agents/skills/<module>-agent.md` for your full instructions.
   Do not write any code or make any decisions until you have read both files completely.
   ```
3. **Agent auto-orients:** Agent reads all rules + skill file + module spec + graph + README. Reports current status. Waits for your instruction to begin.

### During a Session

- Agent includes context status every 10 turns
- Agent asks for clarification immediately if anything is ambiguous (Rule G)
- Agent appends to `modules/<module>/spec.md` decisions log as it makes choices
- Agent appends to `logs/phase-N.log.md` at each milestone

### Ending a Session (Normally or Due to Token Limit)

Agent writes `logs/phase-N-dev-<module>-report.md` using the session report template:

```markdown
## Session Report — [module] — [YYYY-MM-DD HH:MM]
🧠 AGENT TIER: DEVELOPMENT | Phase: N | Module: <module>

### Completed This Session
- [x] Task 1
- [x] Task 2

### Still Pending
- [ ] Task 3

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
- (none) or (list)

### Next Session Starting Point
When spawning the next session, add to spawn prompt:
"Continue from [exact file/function]. [What to do first]. [Any context needed]."
```

### Continuing a Stopped Session

Add to the 3-line spawn prompt:
```
Additional context: [paste the "Next Session Starting Point" line from previous report]
```

---

## 8. Phase Management

### Phase Lifecycle

```
ORCHESTRATOR PREPARES
─────────────────────
1. Global Orchestrator instructs Phase N Orchestrator to begin
2. Phase N Orchestrator reads: implementation_plan.md + all previous phase logs
3. Phase N Orchestrator fills: modules/<module>/spec.md completely
4. Phase N Orchestrator writes: .agents/skills/<module>-agent.md
5. Phase N Orchestrator writes: opening entry in logs/phase-N.log.md
6. Phase N Orchestrator gives you: 3-line dev agent spawn prompt

DEV AGENT IMPLEMENTS
─────────────────────
7. You spawn Dev Agent (new chat) with 3-line prompt
8. Dev Agent implements, writes session reports
9. Multiple sessions allowed — use "Next Session Starting Point"
10. Dev Agent writes final session report when module is complete

PHASE ORCHESTRATOR VALIDATES
─────────────────────────────
11. You relay session report path to Phase Orchestrator
12. Phase Orchestrator reads report + runs gate checklist generation
13. You run gate checks manually and confirm results
14. Phase Orchestrator writes: logs/phase-N-handoff.md
15. Phase Orchestrator writes: closing entry in logs/phase-N.log.md

HUB ADVANCES
─────────────
16. You return to Global Orchestrator: "Phase N gate passed"
17. Global Orchestrator reads: logs/phase-N-handoff.md
18. Global Orchestrator validates cross-phase implications
19. Global Orchestrator generates: Phase N+1 Orchestrator spawn prompt
20. Repeat from step 1
```

### The Handoff Document

Written by Phase Orchestrator to `logs/phase-N-handoff.md`:

```markdown
## Phase N Handoff — [Phase Name] — [YYYY-MM-DD]
🧠 Written by: Phase N Orchestrator

### What Was Accomplished
- Module X: complete ✅
- All gate checks: passed ✅

### Current State of Module Specs
| Module | Status | Key Interface |
|---|---|---|

### Cross-Phase Implications
(Anything Phase N+1 must know about decisions made in Phase N)

### Unresolved Issues
(Issues that couldn't be fixed in this phase — passed to next)

### Gate Check Results
| Check | Result |
|---|---|

### Prompt for Phase N+1 Orchestrator
(The exact 3-line spawn prompt to give the user — ready to copy-paste)
```

---

## 9. Log Structure

```
logs/
├── phase-0.log.md          ← All events during Phase 0 (append-only)
├── phase-1.log.md          ← All events during Phase 1
├── ...
├── phase-N-handoff.md      ← Written at end of Phase N by Phase Orchestrator
└── phase-N-dev-<mod>-report.md ← Written at end of each dev agent session
```

### Log Entry Format (append-only)

```markdown
---
## [YYYY-MM-DD HH:MM] [TYPE]: [Short Title]
**Agent:** [role name]
**Type:** DECISION | BUG | MILESTONE | BLOCKER | NOTE

**Description:**
[What happened]

**Details:**
(For DECISION: options considered + reason for choice)
(For BUG: symptom + root cause + fix + lesson)
(For MILESTONE: what was completed + gate status)

---
```

---

## 10. How to Adapt for Future Projects

To use this workflow in a new project, do the following:

### Step 1 — Copy the `.agents/` directory
Copy the entire `.agents/` folder from this project. Replace:
- Project-specific names in `global.md` (`ERIC Robotics` → your project name)
- Phase names in `workflow-protocol.md`
- Module names throughout

### Step 2 — Redefine Phases and Modules
Identify your project's natural breakdown into 4-6 phases, each with 1-3 modules. Write these into a new `implementation_plan.md`.

### Step 3 — Update `architecture.md`
Draw your module dependency DAG. Which modules does each module depend on? The most foundational (no dependencies) is always Phase 0.

### Step 4 — Update `coding-standards.md`
Replace language-specific rules (currently Python/PyTorch/Jupyter) with your project's language and framework rules.

### Step 5 — Update `testing-standards.md`
Replace the phase gate check commands with your project's test commands.

### Step 6 — Run the Planning Conversation
Spawn a planning conversation, share the `implementation_plan.md` and this `workflow.md`, and let it populate all skeleton files.

### Step 7 — Spawn the Global Orchestrator
Use the 3-line spawn prompt generated by the planning conversation.

### What NEVER changes (keep exactly as-is)
- All 8 Golden Rules (Rules A–H) in `global.md`
- The mandatory read order
- The 3-line spawn prompt convention
- The session report format
- The hub-and-spoke model
- The filesystem-as-truth principle
- The 95% confidence mandate
- The character limits and activation triggers (platform constraint — not adjustable)

---

## 11. Quick Reference Card

### Spawn Any Agent (3 Lines)
```
You are the [Role] Agent for the [Project] project.
Read `.agents/rules/global.md` first, then read `.agents/skills/<skill-file>.md`.
Do not write any code or make any decisions until you have read both files completely.
```

### Model Tier Selection
| Label | Model Examples | Use When |
|---|---|---|
| 🧠 ORCHESTRATION | Claude Sonnet, Gemini Pro, GPT-4o | Planning, architecture, cross-module decisions |
| ⚙️ DEVELOPMENT | Gemini Flash, Claude Haiku | Implementing well-defined specs |

### Context Monitoring Checkpoints
| Turn | Action |
|---|---|
| 10 | Include context status line in response |
| 20 | Announce upcoming handoff; finish current task then write report |
| 25 | Hard stop. Write session report. End session. |

### Inter-Phase Flow
```
Dev Agent finishes → writes report → you relay path to Phase Orch
Phase Orch validates → writes handoff → you confirm gate to Global Orch
Global Orch reads handoff → generates next Phase Orch prompt → repeat
```

### The 8 Rules at a Glance
| Rule | One Line |
|---|---|
| A — Hub-and-Spoke | Always return to Global Orchestrator between phases |
| B — Filesystem Truth | Nothing important lives only in chat |
| C — Minimal Prompts | 3 lines only; full instructions in skill file |
| D — Phase Gate | Manual verification before any phase advances |
| E — Session Reports | Mandatory at every session end |
| F — Token Monitoring | Track turns; handoff at 20; hard stop at 25 |
| G — 95% Confidence | Stop and ask if uncertain; never guess |
| H — Tier Labels | Label every skill file 🧠 or ⚙️ |
