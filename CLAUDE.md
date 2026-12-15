# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

AutoResearchClaw (`researchclaw` package, v0.5.0, Python ≥3.11) is an autonomous research pipeline: given a topic, it runs a 23-stage, LLM-driven state machine (literature → hypotheses → experiment code + execution → analysis → paper → review → export). `RESEARCHCLAW_CLAUDE.md` / `RESEARCHCLAW_AGENTS.md` are docs for agents *operating* the pipeline (stage table, gate semantics, Python API). This file is for *developing* it.

## Commands

```bash
pip install -e ".[dev]"        # dev extras include pytest; the checked-in .venv currently lacks pytest
researchclaw init              # creates config.arc.yaml from config.researchclaw.example.yaml
researchclaw doctor            # environment/config health check
researchclaw validate --config config.arc.yaml

pytest tests/                                   # full suite
pytest tests/test_rc_checkpoint.py -q           # one file
pytest tests/test_cli.py -k "resume" -q         # one test by name

researchclaw run --topic "..." --auto-approve               # full run
researchclaw run --config config.arc.yaml --from-stage 14 --to-stage 17   # partial run
researchclaw run --resume --output artifacts/<run>          # resume from checkpoint
```

No linter or formatter is configured.

`tests/e2e_real_llm.py` and `tests/e2e_docker_sandbox.py` need real API keys / Docker and are run directly with `python`, not part of the unit suite. `scripts/test_*.py` are live manual harnesses, not pytest tests.

Config: `config.researchclaw.example.yaml` is the tracked template (never put secrets in it). `config.arc.yaml` and `config.yaml` are local and gitignored; so are `artifacts/` run outputs.

## Architecture

**Stage machine** (`researchclaw/pipeline/`):
- `stages.py` — `Stage` IntEnum (1–23), transition table, `GATE_STAGES` (5, 9, 20), `GATE_ROLLBACK`, `DECISION_ROLLBACK` (Stage 15 PIVOT → 8, REFINE → 13, capped by `MAX_DECISION_PIVOTS`), `NONCRITICAL_STAGES` (only 21; quality gate and citation verify are deliberately critical so fabricated results/citations block export).
- `contracts.py` — per-stage `StageContract`: input files it reads from prior stages and output files it must produce. `execute_stage` fails a stage if required inputs are missing.
- `executor.py` — `execute_stage()` is the single entry for one stage: HITL pre-hook → input contract check → builds LLM client + `PromptManager` → dispatches via `_STAGE_EXECUTORS` → validates outputs → gate logic → HITL post-hook. Stage bodies live in `stage_impls/_*.py` grouped by phase (`_topic`, `_literature`, `_synthesis`, `_experiment_design`, `_code_generation`, `_execution`, `_analysis`, `_paper_writing`, `_review_publish`); shared utilities in `_helpers.py`, domain detection in `_domain.py`.
- `runner.py` — `execute_pipeline()` / `execute_iterative_pipeline()`: stage loop, rollbacks, checkpoint (`read_checkpoint`/`resume_from_checkpoint`), `heartbeat.json` (consumed by `sentinel.sh` watchdog), experiment diagnosis/repair, deliverable packaging, MetaClaw post-hook.
- Each stage writes to `<run_dir>/stage-NN/`; later stages locate prior artifacts by filename through `_read_prior_artifact`, so renaming an output file means updating its contract and every consumer.
- Review-quality add-ons: `debate.py` (multi-model panel at stages 8/14/18), `tournament.py` (best-of-N), `paper_verifier.py`, `verified_registry.py`, `requirements_judge.py` (anti-fabrication checks tying paper numbers to real experiment metrics).
- Review mode (`project.paper_type: review`): `_review.py` holds the switch and the contract overrides; the runner skips stages 10–13, and stages 8/9/14/15 hand off to `stage_impls/_review_stages.py` (review questions, protocol, evidence table + PRISMA + figures, coverage check that may roll back to stage 3). Output filenames stay the same so contracts and consumers still work. Keep every review-only path behind `is_review_mode(config)` so research mode is unchanged. Stage 20 checks table numbers against `evidence_table.json` instead of experiment metrics, and stage 22 skips experiment-based sanitizing. Review prompts are an overlay (`prompts/review.py`) applied on top of any domain bank; deterministic helpers live in `researchclaw/review/` (PRISMA counts, summaries, number check, figures).

**LLM layer** (`researchclaw/llm/`):
- `create_llm_client(config)` returns `ACPClient` (`acp_client.py`, spawns an ACP agent such as Claude Code/acpx when `llm.provider == "acp"`) or `LLMClient` (`client.py`, OpenAI-compatible chat or Responses API via `llm.wire_api`).
- `PROVIDER_PRESETS` in `llm/__init__.py` maps provider names to base URLs; presets with `adapter: "anthropic"` route through `anthropic_adapter.py` (Messages API). A new provider goes there and in the `cmd_init` provider tables in `cli.py` (numbered menu, base URLs, default models). The numbering must stay unique.
- `build_reviewer_llm` (independent `llm.reviewer_model`) and `build_panel_llms` (debate panel from primary + reviewer + fallback models) return `None`/`[]` on any failure or under ACP; they must never block the pipeline.
- Reasoning traces are stripped from responses by default so they don't leak into artifacts.

**Prompts** (`researchclaw/prompts/`): the source of truth is Python prompt banks — `ml.py` (default), `hep.py` (`hep_ph`), `biology.py` (`biology_metabolic`), plus `shared.py` blocks. `PromptManager` picks the bank once from `project.profile` (`--profile`) or topic detection, then merges YAML overrides from `prompts.custom_file`. `prompts.default.yaml` is a user-facing override template; editing it does not change defaults.

**Domains** (`researchclaw/domains/`): `profiles/*.yaml` define domain profiles (biology, chemistry, clinical, economics, …); `detector.py` picks one from the topic, `prompt_adapter.py` adapts prompts. See `docs/DOMAIN_INTEGRATION_GUIDE.md`.

**Experiment execution** (`researchclaw/experiment/`): `factory.py` picks the sandbox by `experiment.mode` (`simulated`, `sandbox`, `docker`, `ssh_remote`, `colab_drive`, plus agentic/domain-specific sandboxes). `validator.py` runs AST syntax check, security scan, and import check (with auto-repair) on generated code before it runs. Code-generation agents: `pipeline/code_agent.py`, `experiment/code_agent.py`, and `pipeline/opencode_bridge.py` (OpenCode CLI).

**Other subsystems**: `hitl/` (human-in-the-loop sessions, pause/approve/reject/guide; CLI `attach`/`status`/`approve`/`reject`/`guide`; see `docs/HITL_GUIDE.md`), `literature/` (arXiv / Semantic Scholar / OpenAlex search; `verify.py` backs citation verification), `metaclaw_bridge/` + `evolution*.py` (cross-run skill/lesson learning), `server/`, `dashboard/`, `web/` (web UI via `researchclaw serve`), `mcp/`, `overleaf/`, `wizard/`. `cli.py` is the argparse entry point for all subcommands.

## Conventions

- Branch from `main`, one concern per PR, `pytest tests/` must pass (CONTRIBUTING.md).
- `.github/copilot-instructions.md` mirrors this file; update both when changing either.
- Optional integrations (reviewer LLM, debate panel, HITL, MetaClaw, notifications) degrade to no-ops on error rather than raising. Keep new optional features the same way.
