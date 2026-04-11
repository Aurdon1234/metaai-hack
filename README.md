---
title: Protein Binding Site Design Environment
emoji: "test_tube"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
base_path: /web
pinned: false
tags:
  - openenv
  - protein
  - rl
  - evaluation
---

# Protein Binding Site Design Environment

An OpenEnv environment for deterministic protein binding-site design tasks.
Agents identify motifs in protein sequences, design peptides, score binding
affinity, assess cross-binding risk, and select the safest candidate.

---

## Overview

This environment is designed for RL post-training and evaluation using a
multi-step workflow with deterministic rewards.

| Task | What the agent does | Max Score |
|------|---------------------|-----------|
| **Easy** | Find all motif sites (`KXXL`, `RGG`, `KKXX`) in a protein sequence | 1.0 |
| **Medium** | Design an 8-15 aa peptide near a target region and score binding affinity | 1.0 |
| **Hard** | Evaluate cross-binding risk for 3 candidate peptides, rank them, pick the safest | 1.0 |

Scoring is fully deterministic:
- Motif detection by fixed pattern matching
- Binding affinity by residue-property heuristic
- Cross-binding risk by mismatch-based sliding-window similarity

---

## Project Structure

```text
project-root/
|-- __init__.py
|-- models.py              # ProteinAction, ProteinObservation, ProteinState (Pydantic)
|-- client.py              # OpenEnv WebSocket client
|-- openenv.yaml           # Submission manifest
|-- pyproject.toml
|-- requirements.txt
|-- server/
|   |-- environment.py     # Task logic + deterministic scoring
|   |-- app.py             # FastAPI/OpenEnv server app
|   `-- Dockerfile
|-- Dockerfile             # Root Dockerfile for HF Space deployment
|-- app.py                 # Root app entrypoint (imports server.app:app)
`-- inference.py           # LLM agent script (OpenAI-compatible)
```

---

## Quick Start

The simplest client usage:

```python
from client import ProteinBindingEnv
from models import ProteinAction

with ProteinBindingEnv(base_url="http://127.0.0.1:8000").sync() as env:
    reset_result = env.reset(task="easy")
    print(reset_result.observation.message)

    step_result = env.step(
        ProteinAction(action_type="scan_sequence", pam_positions=[5, 17, 31])
    )
    print(step_result.reward, step_result.done)
```

---

## Build Docker Image

```bash
docker build -t protein-binding-env -f Dockerfile .
```

---

## Deploy to Hugging Face Spaces

From the environment root (where `openenv.yaml` lives):

```bash
openenv push
```

Optional:

```bash
openenv push --repo-id irirawal/metaai-hack
openenv push --private
```

Typical endpoints after deploy:
- Web UI: `/web`
- API docs: `/docs`
- Health: `/health`
- WebSocket: `/ws`

---

## Actions (API Surface)

```text
scan_sequence(pam_positions)      -> submit motif start positions
design_guide(position)            -> return peptide near motif position
score_ontarget(guide)             -> binding affinity score [0-1]
check_offtarget(guide_index)      -> cross-binding hit count in protein context
select_best(ranking, selected)    -> final safety ranking + recommendation
```

Compatibility notes:
- Legacy keys (`guide`, `guide_index`) are still accepted
- Canonical semantics are peptide-based (`peptide`, `peptide_index`)

---

## Observation Surface

Common fields:
- `task`, `sequence`, `protein_sequence`, `message`

Medium-task fields:
- `mutation_position`, `mutation_info`
- `returned_guide` (legacy), `returned_peptide`
- `efficiency_score` (legacy), `binding_affinity_score`

Hard-task fields:
- `candidate_guides` (legacy), `candidate_peptides`
- `genome_excerpt` (legacy), `protein_context`
- `offtarget_result` (legacy), `cross_binding_result`
- `checked_so_far`

---

## Reward Structure

### Easy - Motif Scanning
```text
reward = recall - false_positive_penalty
```

### Medium - Peptide Design
```text
reward = 0.4 (valid peptide near target) + 0.6 * binding_affinity_score
```

### Hard - Safety Assessment
```text
reward = 0.3 (all 3 candidates checked)
       + 0.4 (correct safety ranking)
       + 0.3 (correct safest peptide selected)
```

---

## Deterministic Scoring Logic

### Motif Scan (`scan_sequence`)
- `KXXL`
- `RGG`
- `KKXX`

### Binding Affinity (`score_ontarget`)
- `+0.3` if peptide contains hydrophobic residue: `L, I, V, F`
- `+0.3` if peptide contains charged residue: `K, R, D, E`
- `+0.4 * (unique_residues / peptide_length)` diversity term
- Final score clamped to `[0, 1]`

### Cross-Binding (`check_offtarget`)
- Slide window across protein context
- Count windows with `<= 2` mismatches vs candidate peptide
- More similar windows means higher risk

---

## Run Locally (Server + Inference)

```bash
# Install dependencies
pip install -r requirements.txt

# Start server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# In another terminal, run inference
export HF_TOKEN=your_huggingface_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export PROTEIN_TASK=easy         # easy | medium | hard
export PROTEIN_ENV_URL=http://localhost:8000

python inference.py
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `HF_TOKEN` | Yes | Hugging Face API token |
| `API_BASE_URL` | Yes | LLM endpoint (default included in `inference.py`) |
| `MODEL_NAME` | Yes | Model identifier (default included in `inference.py`) |
| `PROTEIN_TASK` | No | Task to run: `easy`, `medium`, `hard` (default: `all`) |
| `PROTEIN_ENV_URL` | No | Environment server URL (default: local/space fallback) |
| `LOCAL_IMAGE_NAME` | No | Docker image name if using `from_docker_image()` |

---

## Validation Notes

- `inference.py` is in project root
- OpenAI client is used for LLM calls
- Required logs emitted: `[START]`, `[STEP]`, `[END]`
- Deterministic reward pipeline across tasks

---

## Author

**Iri Rawal**
