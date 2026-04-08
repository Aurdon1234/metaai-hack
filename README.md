---
title: Protein Binding Site Design Environment
emoji: "🧪"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# Protein Binding Site Design Environment

An AI agent benchmark that simulates a deterministic protein design workflow.
The agent identifies binding motifs, designs peptide candidates, scores
binding affinity, evaluates cross-binding risk, and selects the safest peptide.

---

## Overview

The agent receives a protein sequence and must solve three tasks of increasing
complexity:

| Task | What the agent does | Max Score |
|------|---------------------|-----------|
| **Easy** | Find all motif sites (`KXXL`, `RGG`, `KKXX`) in a protein sequence | 1.0 |
| **Medium** | Design an 8-15 aa peptide near a target region and score binding affinity | 1.0 |
| **Hard** | Evaluate cross-binding risk for 3 candidate peptides, rank them, pick the safest | 1.0 |

All scoring is fully deterministic: motif matching is rule-based, affinity is a
fixed residue-property heuristic, and cross-binding is mismatch-based sequence
similarity scanning.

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
`-- server/
    |-- environment.py     # All task logic + scoring functions
    |-- app.py             # FastAPI server
    `-- Dockerfile
inference.py               # LLM agent script (OpenAI-compatible)
```

---

## Available Actions (Unchanged API)

```text
scan_sequence(pam_positions)      -> submit motif start positions
design_guide(position)            -> return peptide near motif position
score_ontarget(guide)             -> binding affinity score [0-1]
check_offtarget(guide_index)      -> cross-binding hit count in protein context
select_best(ranking, selected)    -> final safety ranking + recommendation
```

Note: action keys are intentionally preserved for compatibility (`guide`,
`guide_index`, etc.), but semantically they represent peptides.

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

## Deterministic Scoring Rules

### Motif Scan (`scan_sequence`)
- `KXXL`
- `RGG`
- `KKXX`

### Binding Affinity (`score_ontarget`)
- `+0.3` if peptide contains any hydrophobic residue: `L, I, V, F`
- `+0.3` if peptide contains any charged residue: `K, R, D, E`
- `+0.4 * (unique_residues / peptide_length)` diversity term
- Final score clamped to `[0, 1]`

### Cross-Binding (`check_offtarget`)
- Slide window across the provided protein context
- Count windows with `<= 2` mismatches vs candidate peptide
- More similar windows means higher cross-binding risk

---

## Running Locally

```bash
# Install dependencies
pip install openenv-core fastapi uvicorn pydantic

# Start the environment server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# Run the agent (in a separate terminal)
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
| `API_BASE_URL` | Yes | LLM endpoint (default: HF Router) |
| `MODEL_NAME` | Yes | Model identifier |
| `PROTEIN_TASK` | No | Task to run: `easy`, `medium`, `hard` (default: `easy`) |
| `PROTEIN_ENV_URL` | No | Environment server URL (default: `http://localhost:8000`) |
| `LOCAL_IMAGE_NAME` | No | Docker image name if using `from_docker_image()` |

---

## Docker

```bash
# Build
docker build -t protein-binding-env -f server/Dockerfile .

# Run
docker run -p 8000:8000 protein-binding-env
```

---

## Author

**Iri Rawal**
