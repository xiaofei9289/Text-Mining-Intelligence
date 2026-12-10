# Engineering Standards

## 1. Purpose

These standards guide the independent development
of Text Mining Intelligence.

The framework is developed incrementally from scratch,
with selective reuse of suitable algorithms and libraries.

## 2. Engineering Principles

### Simple

- Prefer ordinary functions and small modules.
- Introduce abstractions only when justified.
- Avoid unnecessary dependencies.
- Create files and directories only when required.

### General

- Keep core logic domain-independent.
- Isolate domain-specific rules in application modules.
- Use explicit data contracts.
- Validate generality using non-Yelp fixtures.

### Understandable

- Give each module a clear responsibility.
- Define inputs, outputs, and dependencies.
- Use meaningful names and type hints.
- Explain non-obvious algorithms and decisions.

### Automated

- Develop automated tests alongside functionality.
- Automate validation and reproducible execution.
- Report failures explicitly.
- Avoid silent fallback and mandatory manual processing.

### Evidence-grounded

- Preserve original text and source references.
- Record actual corpus membership.
- Record methods, parameters, and model versions.
- Associate important findings with evidence.
- Validate references and computational results.
- Preserve limitations and contradicting evidence.

## 3. Code Organization

- Organize code by functional responsibility.
- Maintain the five-step architecture.
- Avoid circular dependencies.
- Keep shared utilities small and domain-independent.
- Do not introduce empty placeholder modules.
- Reuse code only after reviewing its correctness,
  suitability, and licensing.

## 4. Python Code Standards

- Follow PEP 8 naming and formatting conventions.
- Prefer small functions with focused responsibilities.
- Use type hints for public function interfaces.
- Document public interfaces and non-obvious logic.
- Avoid unnecessary global state.
- Do not silently mutate input data.
- Use explicit exceptions for invalid inputs.
- Keep business-specific constants configurable.

## 5. Data Standards

- Preserve original source text.
- Use stable document identifiers.
- Validate required input fields.
- Record filtering and sampling parameters.
- Record actual corpus members.
- Distinguish raw data from derived data.
- Do not fabricate missing values.

## 6. Evidence Standards

Important findings must include:

- Claim
- Result
- Evidence
- Validation
- Explanation
- Limitations
- Provenance

Distinguish source evidence, statistical evidence,
semantic evidence, and validation evidence.

Evidence must be traceable to the actual data and
computational artifacts used in the analysis.

Representative examples do not replace complete
computational lineage.

Unsupported findings must not be published as
validated claims.

## 7. Testing Standards

Tests should be introduced alongside functionality.

Test categories include:

- Unit tests
- Integration tests
- End-to-end tests
- Generality tests
- Evidence integrity tests
- Regression tests for implemented functionality

Use small deterministic fixtures where appropriate.

Real data, mock responses, smoke tests, and fallback
results must be clearly distinguished.

## 8. Reproducibility Standards

Record applicable information for each analysis run:

- Run ID
- Code version
- Data version and hash
- Actual configuration
- Random seed
- Dependency and model versions
- Actual method
- Execution status
- Output references and hashes

Non-deterministic model execution must be distinguished
from deterministic replay.

## 9. Security and Privacy

- Never commit API keys or secrets.
- Do not expose restricted source data.
- Send only necessary and authorized text to external APIs.
- Treat external text and model responses as untrusted data.
- Do not allow model output to control execution privileges.

## 10. Development Workflow

For each development task:

1. Understand the problem.
2. Define inputs, processing, and outputs.
3. Implement the smallest complete solution.
4. Develop automated tests.
5. Execute and validate the tests.
6. Record results and evidence.
7. Review compliance with engineering principles.
8. Commit the validated implementation.

### Terminal run logging

- Cursor Agent `Shell` tools are logged automatically via
  `.cursor/hooks.json` and `.cursor/hooks/log_terminal_run.py`.
- Human-readable rows go to
  `00handover_document/01ProcessNotes/终端运行检查记录.md`.
- Machine-readable rows go to `Logs/terminal_runs.tsv`.
- Optional local zsh logging: `source scripts/enable_terminal_log.zsh`.
- Hook logging is operational audit, not formal experiment evidence.

## 11. Acceptance Criteria

A development task is complete only when applicable
requirements are satisfied:

- Functional correctness
- Automated test success
- Clear module responsibilities
- Domain independence
- Evidence integrity
- Reproducibility
- Documented limitations

Failed checks must identify the failure reason.

A script completion marker alone does not establish
algorithmic correctness or semantic validity.

## 12. Scope Control

Do not introduce frameworks, services, abstractions,
or dependencies without a demonstrated requirement.

Evidence Management remains a cross-cutting mechanism,
not an additional architecture layer.

## 13. Status

Version: 0.1.0

Phase 0–7: bounded fixture engineering acceptance completed.

These standards remain development requirements. The core audit
records scoped findings; it is not a certification of real-model,
large-scale or scientific validity. See [Core audit](CORE_SYSTEM_AUDIT.md).
