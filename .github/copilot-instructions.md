# LM Evaluation Harness - AI Agent Guide

## Project Overview

This is the **Language Model Evaluation Harness**, a unified framework for testing generative language models on academic benchmarks. It's used by the HuggingFace Open LLM Leaderboard and hundreds of research papers.

**Core Architecture:**
- **Tasks** (YAML configs + Python): Defined in `lm_eval/tasks/` as YAML files that configure datasets, prompts, and metrics
- **Models** (abstraction layer): `lm_eval/models/` provides unified interfaces for HF transformers, vLLM, API providers (OpenAI, Anthropic), etc.
- **Evaluator** (orchestration): `lm_eval/evaluator.py` coordinates task execution, batching, and result aggregation
- **API layer**: `lm_eval/api/` defines core abstractions (`Task`, `LM`, `Instance`, registries)
- **CLI**: `lm_eval/_cli/` provides subcommands (`run`, `ls`, `validate`)

## Critical Workflows

### Running Evaluations
```bash
# Basic evaluation
lm-eval run --model hf --model_args pretrained=gpt2 --tasks hellaswag

# With config file (preferred for complex setups)
lm-eval run --config eval_config.yaml

# List available tasks
lm-eval ls tasks
```

### Adding a New Task

1. Create YAML in `lm_eval/tasks/<task_name>/<task_name>.yaml`
2. Key fields: `dataset_path`, `output_type` (generate_until|multiple_choice|loglikelihood), `doc_to_text`, `doc_to_target`, `metric_list`
3. Use Jinja2 templates for prompts: `"Question: {{question}}\nAnswer:"`
4. Optional: Add `utils.py` in same dir for custom logic using `!function utils.function_name` in YAML
5. Validate: `lm-eval validate --tasks <task_name>`

**Example structure:**
```yaml
task: my_task
dataset_path: org/dataset  # HuggingFace dataset
output_type: generate_until  # or multiple_choice, loglikelihood
doc_to_text: "Q: {{question}}\nA:"  # Jinja2 template
doc_to_target: "{{answer}}"
metric_list:
  - metric: exact_match
    aggregation: mean
```

### Testing
```bash
# Run tests (excludes slow models)
python -m pytest --showlocals -s -vv -n=auto --ignore=tests/models/test_openvino.py

# Enable verbose logging
export LMEVAL_LOG_LEVEL="DEBUG"
```

### Pre-commit Checks
```bash
pip install -e ".[dev]"
pre-commit install  # Sets up ruff linting
```

## Project-Specific Conventions

### Task Configuration Patterns
- **output_type determines behavior**: `generate_until` = free text generation, `multiple_choice` = loglikelihood over choices, `loglikelihood` = single continuation scoring
- **Filters enable post-processing**: Chain filters in YAML (regex extraction, majority voting, etc.) - see `lm_eval/tasks/gsm8k/gsm8k.yaml` for complex example
- **Multiple filter pipelines**: Same model outputs can be evaluated with different post-processing (e.g., "maj@8" vs "maj@64")
- **Fewshot config inheritance**: `fewshot_config` can override `doc_to_text`/`doc_to_target` for fewshot examples only

### Code Organization
- **Task logic**: Most tasks are pure YAML; complex tasks add `utils.py` with functions referenced via `!function` tag
- **Model backends**: Each model type (hf, vllm, openai) implements `LM` abstract class with `loglikelihood()`, `generate_until()`, `loglikelihood_rolling()`
- **Registry pattern**: Models, tasks, metrics use centralized registries (`lm_eval/api/registry.py`) with decorator-based registration
- **Instance-based evaluation**: Tasks produce `Instance` objects with args (context, continuation); models process batches of instances

### Key Abstractions
- **ConfigurableTask**: YAML-based tasks inherit from this; reads `TaskConfig` dataclass
- **TaskManager**: Indexes all tasks from `lm_eval/tasks/` and optional `--include_path`, handles task/group resolution
- **Filters**: Pipeline of transformations on model outputs before metrics (see `lm_eval/filters/`)
- **EvaluationTracker**: Logs results to W&B, HF Hub, etc. (optional)

### Common Patterns
```python
# Accessing dataset splits in YAML
training_split: train
test_split: test
fewshot_split: train  # where to draw few-shot examples from

# Custom processing function in utils.py
def process_docs(dataset):
    """Preprocess each doc before prompting."""
    def _helper(doc):
        doc["choices"] = [doc["choice1"], doc["choice2"]]
        return doc
    return dataset.map(_helper)

# Process results after model inference
def process_results(doc, results):
    """Post-process model outputs into metrics."""
    gold = doc["answer"]
    pred = results[0]
    return {"exact_match": gold.strip() == pred.strip()}
```

### Install Architecture (v0.4.9+)
**Base install excludes transformers/torch** - install backends separately:
```bash
pip install -e .              # Core framework only
pip install -e ".[hf]"        # + HuggingFace/torch
pip install -e ".[vllm]"      # + vLLM
pip install -e ".[hf,vllm,api]"  # Multiple backends
pip install -e ".[dev]"       # Dev tools (pytest, ruff, pre-commit)
```

## Critical Files to Understand

- `lm_eval/evaluator.py`: Main evaluation loop - read `simple_evaluate()` to understand flow
- `lm_eval/api/task.py`: Base `Task` and `ConfigurableTask` classes - defines how tasks work
- `lm_eval/config/task.py`: `TaskConfig` dataclass - all YAML fields defined here
- `lm_eval/tasks/__init__.py`: `TaskManager` - task discovery and indexing
- `docs/new_task_guide.md`: Comprehensive task creation guide
- `docs/task_guide.md`: Advanced YAML configuration reference

## Common Pitfalls

1. **Forgetting to set `output_type`**: Defaults to `generate_until`; must explicitly set `multiple_choice` for MC tasks
2. **Incorrect Jinja2 syntax**: Use `{{variable}}` not `{variable}`; test with `LMEVAL_LOG_LEVEL=DEBUG`
3. **Filter ordering matters**: Filters execute in sequence; `take_first` after `regex` extracts then selects
4. **Dataset splits**: If `test_split` is null, evaluates on `validation_split` instead
5. **Backend installation**: Models require separate installs - `--model hf` needs `pip install lm_eval[{hf]`
6. **Legacy CLI**: Old single-command interface auto-inserts `run` subcommand for compatibility

## Documentation Map

- User guides: `docs/interface.md` (CLI), `docs/new_task_guide.md` (task creation)
- Advanced: `docs/task_guide.md` (YAML fields), `docs/model_guide.md` (custom models)
- Contributing: `docs/CONTRIBUTING.md`, uses `ruff` via pre-commit
- API: `docs/python-api.md` for programmatic use

## When Making Changes

- **Adding tasks**: Follow `templates/new_yaml_task/` structure, validate with `lm-eval validate`
- **Modifying core**: Run full test suite; avoid breaking YAML config compatibility
- **New model types**: Inherit from `LM`, implement required methods, register with `@register_model()`
- **CLI changes**: Update `lm_eval/_cli/` subcommands; maintain backward compatibility with legacy interface
