# AutoRefine

**Compiling Trajectories into Validated Typed Agent Artifacts**

AutoRefine is a framework for self-evolving LLM agents that turns execution trajectories into **validated, reusable, and maintainable agent artifacts**. Instead of compressing every lesson into the same textual memory, AutoRefine compiles trajectory evidence into the least complex adequate representation: a **Rule**, **Skill**, or bounded **Subagent**.

> **TL;DR:** AutoRefine converts successful and failed trajectories into typed artifacts, validates each candidate before activation, and maintains a versioned repository with preservation checks and rollback.

## Motivation

Agents repeatedly encounter related tasks, but useful execution evidence is often discarded or stored in a single undifferentiated format. This creates two problems:

1. **Representation mismatch.** A locally checkable constraint, a reusable procedure, and a stateful delegated task require different execution and validation boundaries.
2. **Unsafe repository updates.** Directly activating every plausible lesson can introduce redundant, conflicting, or harmful behavior.

AutoRefine addresses both problems through typed artifact compilation and validation-gated repository updates.

## Method

AutoRefine consists of three main stages:

### 1. Evidence-grounded intervention specification

AutoRefine contrasts failed and successful trajectories to identify:

- when an intervention is needed;
- which behavior should change;
- which neighboring successful behavior should be preserved;
- what state and completion conditions the intervention requires.

Each proposed intervention remains linked to its supporting and contradicting trajectory evidence.

### 2. Minimal-boundary artifact compilation

A heuristic compiler considers artifact types in increasing order of execution ownership:

| Artifact | Best suited for | Runtime contract |
|---|---|---|
| **Rule** | Local, externally checkable constraints | Trigger, guard, response, and local check |
| **Skill** | Reusable multi-step procedures executed by the parent agent | Applicability, inputs, ordered steps, expected result, and recovery behavior |
| **Subagent** | Closed delegated objectives requiring isolated state or a private execution loop | Input/output schemas, scoped tools, isolated workspace, and explicit termination |

The compiler selects the first boundary that can preserve all required observations, state, decisions, and completion semantics. Candidates with insufficient evidence or an incomplete interface are deferred rather than activated.

### 3. Validation-gated repository updates

Every generated artifact is staged before entering the active repository. Admission requires:

- a **contract gate** that validates the selected artifact boundary;
- a **replay gate** that checks improvement on correction cases;
- **preservation cases** that detect regressions on previously correct behavior.

Rejected candidates leave the active repository unchanged. Revisions are versioned and evaluated through the same process, enabling conflict tracking and rollback.

## Main Results

AutoRefine is evaluated across embodied interaction, scientific reasoning, constraint-heavy planning, reusable skill execution, and spreadsheet manipulation.

| Benchmark | AutoRefine result | Key observation |
|---|---:|---|
| ALFWorld | **100.0%** success (134/134) | Highest measured success among the compared methods |
| ScienceWorld | **80.6%** success (116/144) | 0.7 points above the strongest compared baseline |
| TravelPlanner | **80.56%** success (145/180) | 30.6-point gain over the strongest compared baseline (50.0%) |
| SkillCraft | **100.0%** success (36/36) | Ties the best result, with 2.4 mean top-level turns |
| SpreadsheetBench | **73.57%** success (206/280) | 6.07-point gain over the strongest compared baseline (67.50%) |

### TravelPlanner ablations

The typed repository is complementary rather than interchangeable:

- removing **Skills** reduces pass rate by **20.00 percentage points**;
- removing **Subagents** reduces pass rate by **8.33 points**;
- removing all artifacts reduces pass rate from **80.56% to 34.44%**;
- removing the replay gate reduces pass rate by **16.11 points**;
- removing boundary-closure checking reduces pass rate by **15.00 points**.

These results indicate that both the selected execution boundary and preservation-aware validation are essential.

## Key Features

- Evidence attribution from successful and failed trajectories
- Typed compilation into Rules, Skills, and bounded Subagents
- Minimal-boundary selection with explicit insufficiency checks
- Type-specific contract validation
- Held-out replay and non-regression checks
- Versioned artifact revisions and rollback
- Frozen-repository evaluation
- Cross-domain artifact transfer analysis

## Paper

### AutoRefine: Compiling Trajectories into Validated Typed Agent Artifacts

The paper presents AutoRefine as an evidence-to-artifact compiler for self-evolving agents. Its central result is that heterogeneous trajectory lessons become more effective when represented through explicit execution contracts and admitted through type-specific validation. Across five benchmarks, AutoRefine demonstrates strong end-task performance, complementary benefits from Rules, Skills, and Subagents, stable capability accumulation, and positive cross-domain transfer.

## Research Contributions

1. **Typed artifact compilation** — trajectory evidence is compiled into the least complex adequate Rule, Skill, or bounded Subagent.
2. **Evidence-conditioned boundary selection** — representation is selected using verifiability, temporal span, state dependence, and interface clarity.
3. **Validation-gated evolution** — contract tests, replay evaluation, and preservation cases govern repository updates.
4. **Lifecycle-aware capability management** — versioning, conflict tracking, revision, and rollback support reliable long-term evolution.
5. **Comprehensive evaluation** — experiments span ALFWorld, ScienceWorld, TravelPlanner, SkillCraft, SpreadsheetBench, and cross-domain workflow transfer.

## Project

This is the official project repository for AutoRefine. It brings together the framework, experimental findings, artifact definitions, and reproducibility resources associated with the paper.
