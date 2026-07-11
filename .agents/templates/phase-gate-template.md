## Phase [N] Gate Checklist

**Verification Owner:** [Phase Orchestrator / User]
**Verification Date:** [YYYY-MM-DD]

Run all checks below. If any check fails, do NOT declare the phase complete.

---

### 1. Automated Unit Tests
- **Command:** `pytest tests/unit/[module]/ -v`
- **Expected:** All unit tests pass.
- **Result:** [ ] Passed | [ ] Failed

---

### 2. Interface / Import Smoke Check
- **Command:** `python -c "from modules.[module] import [function]; print('OK')"`
- **Expected:** Prints `OK` without syntax or import errors.
- **Result:** [ ] Passed | [ ] Failed

---

### 3. File Deliverables Check
Verify that the following required files exist and are populated:
- [ ] `modules/[module]/__init__.py`
- [ ] `modules/[module]/spec.md` (Contains zero TBD fields)
- [ ] `modules/[module]/graph.md`
- [ ] `modules/[module]/README.md`
- [ ] `logs/phase-[N]-dev-[module]-report.md`

---

### 4. Quantitative Constraints & Gates
Verify module-specific values:
- [ ] Labeled data count: `assert len(csv) <= 500` (If Phase 1).
- [ ] Output shapes match embedding specification (If Phase 0/2).
- [ ] Classification matrix cells are fully populated (If Phase 3).

---

### 5. Visual Deliverables Check
Verify that all generated plots exist, are non-empty, and visually legible:
- [ ] `logs/figures/[plot_name].png`

---

### 6. E2E Pipeline Smoke Check
- **Command:** `python tests/e2e/smoke_test.py`
- **Expected:** Script executes end-to-end (3 epochs SSL, 2 epochs probing on 50 frames) without error.
- **Result:** [ ] Passed | [ ] Failed

---

### 7. User Action
If all checks above pass:
- Log results in `logs/phase-[N].log.md`
- Complete `logs/phase-[N]-handoff.md`
- Relay to Global Orchestrator: `"Phase [N] gate checks passed successfully."`
