# Copilot Instructions

AutoResearchClaw (`researchclaw` package, Python ≥3.11): a 23-stage, LLM-driven autonomous research pipeline (literature → hypotheses → experiment code + execution → analysis → paper → review → export). `RESEARCHCLAW_CLAUDE.md` / `RESEARCHCLAW_AGENTS.md` document *operating* the pipeline; `CLAUDE.md` covers development.

## Commands

```bash
pip install -e ".[dev]"            # dev extras include pytest (the checked-in .venv may lack it)
researchclaw init                  # creates config.arc.yaml from config.researchclaw.example.yaml
researchclaw doctor                # environment/config health check
researchclaw validate --config config.arc.yaml

pytest tests/                                  # full suite (must pass before a PR)
pytest tests/test_rc_checkpoint.py -q          # one file
pytest tests/test_cli.py -k "resume" -q        # one test by name

researchclaw run --topic "..." --auto-approve
researchclaw run --config config.arc.yaml --from-stage 14 --to-stage 17
researchclaw run --resume --output artifacts/<run>
```

No linter is configured. `tests/e2e_real_llm.py` and `tests/e2e_docker_sandbox.py` need real API keys/Docker and are run directly with `python`; `scripts/test_*.py` are manual live harnesses, not pytest tests.

Config: `config.researchclaw.example.yaml` is the tracked template (never add secrets). `config.arc.yaml` / `config.yaml` and `artifacts/` are gitignored.

## Architecture

**Stage machine** (`researchclaw/pipeline/`)
- `stages.py`: `Stage` IntEnum (1–23), transitions, `GATE_STAGES` (5, 9, 20), `GATE_ROLLBACK`, `DECISION_ROLLBACK` (Stage 15 PIVOT → 8, REFINE → 13, capped by `MAX_DECISION_PIVOTS`), `NONCRITICAL_STAGES` (only 21; quality gate and citation verify are deliberately critical so fabricated results/citations block export).
- `contracts.py`: per-stage `StageContract` (required input files from prior stages, required outputs). `execute_stage` fails a stage if inputs are missing.
- `executor.py`: `execute_stage()` is the single entry per stage (HITL pre-hook → contract check → LLM client + `PromptManager` → `_STAGE_EXECUTORS` dispatch → output validation → gate logic → HITL post-hook). Stage bodies live in `stage_impls/_*.py` grouped by phase; shared helpers in `_helpers.py`, domain detection in `_domain.py`.
- `runner.py`: `execute_pipeline()` / `execute_iterative_pipeline()` — stage loop, rollbacks, checkpoints, `heartbeat.json` (read by `sentinel.sh`), experiment repair, packaging, MetaClaw post-hook.
- Each stage writes to `<run_dir>/stage-NN/`; later stages find prior artifacts by filename via `_read_prior_artifact`. **Renaming an output file requires updating its contract and every consumer.**
- Anti-fabrication/review add-ons: `debate.py`, `tournament.py`, `paper_verifier.py`, `verified_registry.py`, `requirements_judge.py`.
- Review mode (`project.paper_type: review`): switch and contract overrides in `_review.py`; stages 10–13 skipped; stages 8/9/14/15 hand off to `stage_impls/_review_stages.py`; same output filenames; prompt overlay in `prompts/review.py`; deterministic PRISMA/summary/figure/number-check helpers in `researchclaw/review/`. Keep every review path behind `is_review_mode(config)` so research mode is unchanged.

**LLM layer** (`researchclaw/llm/`)
- `create_llm_client(config)` → `ACPClient` (`llm.provider == "acp"`) or `LLMClient` (OpenAI-compatible chat/Responses, via `llm.wire_api`).
- New provider: add to `PROVIDER_PRESETS` in `llm/__init__.py` (presets with `adapter: "anthropic"` use `anthropic_adapter.py`) **and** the `cmd_init` provider tables in `cli.py` (numbered menu numbers must stay unique).
- `build_reviewer_llm` / `build_panel_llms` return `None`/`[]` on any failure or under ACP and must never block the pipeline.
- Reasoning traces are stripped from responses by default.

**Prompts** (`researchclaw/prompts/`): source of truth is the Python banks (`ml.py` default, `hep.py`, `biology.py`, plus `shared.py`). `PromptManager` picks a bank from `project.profile` or topic detection, then merges YAML overrides from `prompts.custom_file`. `prompts.default.yaml` is only a user-facing override template; editing it doesn't change defaults.

**Domains** (`researchclaw/domains/`): `profiles/*.yaml` + `detector.py` + `prompt_adapter.py` (see `docs/DOMAIN_INTEGRATION_GUIDE.md`).

**Experiments** (`researchclaw/experiment/`): `factory.py` selects sandbox by `experiment.mode` (`simulated`, `sandbox`, `docker`, `ssh_remote`, `colab_drive`, agentic/domain-specific). `validator.py` runs AST, security, and import checks (with auto-repair) before generated code runs.

**Other**: `hitl/` (see `docs/HITL_GUIDE.md`), `literature/` (arXiv / Semantic Scholar / OpenAlex search; `verify.py` backs citation verification), `metaclaw_bridge/` + `evolution*.py`, `server/`, `dashboard/`, `web/`, `mcp/`, `overleaf/`, `wizard/`; `cli.py` is the argparse entry for all subcommands.

## Conventions

- Branch from `main`, one concern per PR, include tests for new functionality.
- `CLAUDE.md` mirrors this file; update both when changing either.
- Optional integrations (reviewer LLM, debate panel, HITL, MetaClaw, notifications) degrade to no-ops on error instead of raising; keep new optional features that way.
