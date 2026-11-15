# Evaluation Tool Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Make maintenance annotations and D2 execution evidence cover current algorithm contracts and expanded data sources.

**Architecture:** Keep structured-input-v3 and D0/D1/D3 formulas. Introduce annotation 3.1 with private model constraints, shared frozen tool-requirement validation, per-input execution scopes and explicit source adapters.

**Tech Stack:** Python, unittest, JSON Schema, NumPy/Shapely, existing isolated uv environments.

**Spec:** docs/superpowers/specs/2026-11-11-evaluation-tool-coverage-design.md

## Global Constraints

- rs-dataset-annotation/3.1 and rs-eval-1.1; public structured-input-v3 unchanged.
- No dataset-to-task inference or automatic truth creation; unknown elements/tasks remain null.
- required_tools retains AND semantics. required_tool_parameters maps tool IDs to {model_id: string}.
- Mapping source remains tools/registry.json; add physical_types for algorithm registrations.
- Existing worktree is isolated; do not modify concurrent main-checkout tool acceptance work.
- No historical run, source data or frozen report rewrites. No inference or scientific accuracy claims.

## Review Focus

- Truncated footprint responses must not grant whole-scene or unrelated-object credit.
- Multi-input evidence must preserve independent scope and reject unsupported joint observations.
- Frozen requirement validation must not reread drifting live registry/schema bytes.
- Preparation metadata must not confuse alpha/CMYK display conventions with physical bands.
- Template updates and migrations must preserve user edits and reject ambiguous model selection.

### Task 1: Execution evidence and D2

**Files:** execution_evidence.py, score.py, tests/test_execution_evidence.py, tests/test_scoring.py.
**Interfaces:** tool_contracts optional mapping tool_id -> input schema passed to evidence load; EvidenceSnapshot retains it through freeze. Calls expose parameters and input_scopes; legacy single scope keys remain for callers/tests. score_tasks consumes required_tool_parameters.

- [x] Write and run failing target-coverage, batch and model tests.
- [x] Implement per-input evidence, DamageTriage scored ranges and model parameter capture.
- [x] Match D2 requirements against correct per-input scope/model.
- [x] Run relevant tests; report limitations and changed interfaces.

### Task 2: Shared tool requirements and annotation contracts

**Files:** new rs_evaluation/tool_requirements.py; catalog.py, registry.json/schema; annotation schema/template; annotation_projection.py; annotation_snapshot.py; requirement/snapshot/projection tests.
**Interfaces:** load_tool_context(repo_root) -> ToolContext with registry, task_catalog, element_catalog, input_schemas and files; tool_context_from_files(files); validate_task_requirements(sample, context, operational=True); tool_candidates(task_id, concepts, physical_type, registry). Snapshot retains ToolContext. Annotation version constants shared through projection/schema as needed.

- [x] Write and run failing requirement/freeze/parameter tests.
- [x] Add physical_types without changing existing task/element/full-partial mappings.
- [x] Add required_tool_parameters and enforce current version.
- [x] Validate editable/frozen requirements and retain raw contract context.
- [x] Run relevant tests and report interfaces for integration.

### Task 3: Sources, migration and template synchronization

**Files:** annotations.py; annotation_migration.py; new annotation_sources.py/support synchronization module as needed; source/migration/annotation tests. Avoid CLI until root integration.
**Interfaces:** validate_annotations(dataset_root, repo_root=None) uses shared ToolContext. Existing init remains; add explicit source-manifest adaptation APIs and safe template sync callable. Migration target becomes 3.1, accepts explicit 2.0/3.0 sources with archived legacy schemas, refuses ambiguous choices.

- [x] Write and run failing new-source, modality migration and preservation tests.
- [x] Support expansion records plus old readiness with explicit roots and verified hashes.
- [x] Initialize conservative drafts; retain source evidence without manufacturing truth.
- [x] Add explicit support-template synchronization and current catalog manifest template.
- [x] Run relevant tests and document command interfaces for root.

### Task 4: Integration, documentation and review

**Files:** cli.py, protocol.py, evaluation pipeline fixtures/tests, README/scripts docs, annotation field guide, evaluation protocol and maintenance evidence records, AGENTS.md current-version statements.

- [x] Integrate shared context and evidence contracts into evaluate before output creation.
- [x] Add CLI source/template maintenance commands and update examples/version references.
- [x] Preserve main-checkout uncommitted documentation when bringing affected documents forward.
- [x] Run full evaluator and required catalog/registry/forward checks.
- [x] Perform independent review and fix findings.
- [x] Sync only requested local template support files after all verification; report untouched active data.
