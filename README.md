# Text Mining Intelligence

**From Raw Text to Actionable Knowledge**

## Mission

A general-purpose, evidence-grounded text mining
framework designed to transform unstructured text
into interpretable, traceable, verifiable,
reproducible, and actionable knowledge.

## Engineering Principles

- **Simple**: Avoid unnecessary complexity.
- **General**: Keep core logic domain-independent.
- **Understandable**: Make responsibilities, inputs,
  outputs, and dependencies explicit.
- **Automated**: Automate processing, analysis,
  testing, validation, and reporting.
- **Evidence-grounded**: Ground important findings
  in traceable data, results, evidence, and validation.

## Architecture

1. Data Processing
2. Text Representation
3. Text Mining
4. Evaluation
5. Application

Evidence Management is a cross-cutting mechanism
throughout all five steps.

See [System Architecture](Docs/ARCHITECTURE.md)
for detailed design.

## Planned Capabilities

- Topic Discovery
- Semantic Mapping
- Entity Discovery
- Retrieval and Ranking
- Temporal Mining

## Evidence-grounded Knowledge

Important findings should include:

- Claim
- Result
- Evidence
- Validation
- Explanation
- Limitations
- Provenance

## Research Focus

- Text Representation
- Text Representation Evaluation
- Text Representation Learning (future research)

## Development Approach

The framework is developed independently from scratch.

Existing algorithms, libraries, and reusable code
may be selectively adopted where appropriate.

Development follows incremental vertical slices,
with automated testing and evidence validation.

### Terminal run log (full coverage)

| Channel | How |
|---|---|
| Agent Shell | `.cursor/hooks.json` (`afterShellExecution`) |
| Integrated terminal | `.vscode/settings.json` → auto `enable_terminal_log.zsh` |
| Any terminal in repo | `source scripts/install_terminal_log_chpwd.zsh` in `~/.zshrc` |
| Command + full output | `scripts/tmi-run pytest Tests/` |

Artifacts: `00handover_document/01ProcessNotes/终端运行检查记录.md`,
`Logs/terminal_runs.tsv`, `Logs/terminal_runs.jsonl` (full output).
Enable Hooks in Cursor settings; open a **new** terminal tab after pull.

## Application

Yelp review analysis is the first planned application.

The core framework remains independent of
domain-specific business logic.

## Project Scope

The initial scope includes descriptive analysis,
exploratory knowledge discovery, hypothesis generation,
and evidence-grounded decision support.

Predictive modeling, RAG, agents, tool calling,
and generative language model training are outside
the initial scope.

External LLM APIs may assist semantic validation
and evidence-constrained explanations.

Text mining results alone do not establish causality
or objective truth.

## Development Status

Phase 0: Project Initialization.

Core text mining capabilities are not yet implemented.
