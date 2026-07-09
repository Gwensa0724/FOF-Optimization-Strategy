# FOF Project Packaging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package the FOF optimization and timing backtest project for GitHub and resume presentation.

**Architecture:** Keep the strategy code unchanged, add repository hygiene files, add GitHub-facing README documentation, and add a report-style project write-up. Commit only reproducible source files and useful summary outputs.

**Tech Stack:** Python, pandas, numpy, matplotlib, AKShare, Git.

---

### Task 1: Repository Hygiene

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`

- [ ] Add ignore rules for Python caches, virtual environments, IDE files, local scratch scripts, large reproducible simulation CSVs, and older single-asset experiment charts.
- [ ] Add runtime dependencies: `akshare`, `matplotlib`, `numpy`, and `pandas`.
- [ ] Verify ignored files are not staged with `git status --short`.

### Task 2: GitHub README

**Files:**
- Create: `README.md`

- [ ] Describe the project objective as a FOF portfolio optimization and timing backtest workflow.
- [ ] Document data source, sample period, fund universe, methodology, outputs, and run commands.
- [ ] Include key numeric conclusions from current report outputs.
- [ ] State that the project is a historical backtest and not investment advice.

### Task 3: Project Report

**Files:**
- Create: `docs/project_report.md`

- [ ] Write a report-style project summary covering background, data, method, results, limitations, and resume wording.
- [ ] Include the base-hold versus MACD comparison for Max Sharpe, Min Volatility, and Max Calmar.
- [ ] Keep conclusions focused on risk control instead of overstating return enhancement.

### Task 4: Verification and Git Publish

**Files:**
- Use existing project files.

- [ ] Run `py MA.PY` to verify the current report values and regenerate strategy comparison charts.
- [ ] Review `git status --short` and stage only project source, summary outputs, selected charts, and documentation.
- [ ] Commit the packaged project.
- [ ] Push to GitHub if a valid GitHub remote is available; otherwise report the missing remote URL clearly.
