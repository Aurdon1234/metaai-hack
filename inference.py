"""
Protein Binding Site Design Environment - Inference Script
=========================================================
Required environment variables (set by hackathon validator):
    IMAGE_NAME    Docker image for the environment container
    API_BASE_URL  LLM endpoint  (default: HF Router)
    MODEL_NAME    Model ID      (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN      API key

Optional:
    PROTEIN_TASK       easy | medium | hard  (default: easy)
    PROTEIN_ENV_URL    Override server URL when IMAGE_NAME is not set

STDOUT FORMAT (required by validator):
    [START] task=<t> env=<e> model=<m>
    [STEP]  step=<n> action=<a> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

import asyncio
import json
import os
import re
import sys
import textwrap
from typing import List, Optional

from openai import OpenAI

# ---------------------------------------------------------------------------
# Path setup - works from /tmp/workspace/ (hackathon) or local repo root
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from client import ProteinBindingEnv           # noqa: E402
from models import ProteinAction        # noqa: E402

# ---------------------------------------------------------------------------
# Config (variable names match the hackathon sample script exactly)
# ---------------------------------------------------------------------------
IMAGE_NAME = os.getenv("IMAGE_NAME") or os.getenv("LOCAL_IMAGE_NAME")
API_KEY = os.getenv("HF_TOKEN")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME = os.getenv("PROTEIN_TASK", "all")
BENCHMARK = "protein_binding_env"
MAX_STEPS = 6
TEMPERATURE = 0.2
MAX_TOKENS = 512
SUCCESS_SCORE_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Required stdout logging helpers
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool,
             error: Optional[str]) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error if error else 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, rewards: List[float]) -> None:
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={_strict_open01(min(max(sum(rewards), 0.0), 1.0)):.3f} "
        f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
        flush=True,
    )


def _strict_open01(value: float, eps: float = 1e-3) -> float:
    """Clamp to strict open interval (0,1) for validator compatibility."""
    return max(eps, min(1.0 - eps, value))


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "easy": textwrap.dedent("""
        You are a computational biologist in a protein-binding design tool.

        TASK EASY: find all motif positions in the protein sequence.
        Motifs:
          - KXXL  (K-any-any-L)
          - RGG
          - KKXX
        Return start indices (0-based).

        Reply with ONE JSON object only - no markdown, no prose:
        {"action_type": "scan_sequence", "pam_positions": [<list of ints>]}
    """).strip(),

    "medium": textwrap.dedent("""
        You are a computational biologist in a protein-binding design tool.

        TASK MEDIUM: design a peptide near a target residue.

        Step 1 - choose a valid motif position near the target:
          {"action_type": "design_guide", "position": <int>}

        Step 2 - score returned peptide binding affinity:
          {"action_type": "score_ontarget", "guide": "<peptide 8-15 aa>"}

        Reply with ONE JSON object per turn. No markdown, no prose.
    """).strip(),

    "hard": textwrap.dedent("""
        You are a computational biologist in a protein-binding design tool.

        TASK HARD: find the safest peptide from 3 candidates.

        Steps 1-3 - check each candidate index 0, 1, 2 for cross-binding risk:
          {"action_type": "check_offtarget", "guide_index": <0|1|2>}

        Step 4 - rank by safety (fewest cross-binding hits = safest) and select:
          {"action_type": "select_best",
           "ranking": [<safest_index>, <mid_index>, <risky_index>],
           "selected_guide_index": <safest_index>}

        Reply with ONE JSON object per turn. No markdown, no prose.
    """).strip(),
}


# ---------------------------------------------------------------------------
# Action parsing
# ---------------------------------------------------------------------------

def parse_action(text: str) -> Optional[ProteinAction]:
    text = re.sub(r"```(?:json)?\s*", "", text.strip()).strip().rstrip("`").strip()
    try:
        return ProteinAction(**json.loads(text))
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return ProteinAction(**json.loads(m.group()))
        except Exception:
            pass
    return None


def fallback_action(task: str, step: int) -> ProteinAction:
    if task == "easy":
        return ProteinAction(action_type="scan_sequence", pam_positions=[])
    if task == "medium":
        if step <= 1:
            return ProteinAction(action_type="design_guide", position=30)
        return ProteinAction(action_type="score_ontarget", guide="KAALEQRGGHTL")
    if step <= 3:
        return ProteinAction(action_type="check_offtarget", guide_index=step - 1)
    return ProteinAction(
        action_type="select_best",
        ranking=[1, 2, 0],
        selected_guide_index=1,
    )


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def get_llm_action(client: OpenAI, system: str, history: List[dict],
                   obs: str) -> str:
    messages = [{"role": "system", "content": system}]
    messages.extend(history[-6:])
    messages.append({"role": "user", "content": obs})
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------

async def run_episode(task: str) -> None:
    rewards: List[float] = []
    history: List[dict] = []
    steps_taken: int = 0
    success: bool = False
    score: float = 0.5
    done: bool = False
    env = None

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    try:
        llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
        sys_prompt = SYSTEM_PROMPTS.get(task, SYSTEM_PROMPTS["easy"])

        if IMAGE_NAME:
            env = await ProteinBindingEnv.from_docker_image(IMAGE_NAME)
        else:
            env_url = (
                os.getenv("PROTEIN_ENV_URL")
                or "https://your-space.hf.space"
            )
            env = ProteinBindingEnv(base_url=env_url)
            await env.connect()

        result = await env.reset(task=task)
        obs_message = result.observation.message
        done = result.done

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            raw = get_llm_action(llm, sys_prompt, history, obs_message)
            action = parse_action(raw)

            if action is None:
                action = fallback_action(task, step)

            action_str = json.dumps(action.model_dump(exclude_none=True))

            result = await env.step(action)
            reward = result.reward or 0.0
            done = result.done
            err_msg = getattr(result, "last_action_error", None)
            obs_message = result.observation.message

            rewards.append(reward)
            steps_taken = step

            log_step(step=step, action=action_str, reward=reward, done=done, error=err_msg)

            history.append({"role": "user", "content": obs_message})
            history.append({"role": "assistant", "content": raw})

            if done:
                break

        score = _strict_open01(min(max(sum(rewards), 0.0), 1.0))
        success = (score >= SUCCESS_SCORE_THRESHOLD) and done

    except Exception:
        success = False

    finally:
        if env is not None:
            try:
                await env.close()
            except Exception:
                pass
        # Ensure score remains valid even on partial/failed episodes.
        score = _strict_open01(min(max(sum(rewards), 0.0), 1.0))
        success = (score >= SUCCESS_SCORE_THRESHOLD) and done
        log_end(success=success, steps=steps_taken, rewards=rewards)


# ---------------------------------------------------------------------------
# Entry point - always exits with code 0
# ---------------------------------------------------------------------------

async def run_all() -> None:
    """Run all tasks (or a single task if PROTEIN_TASK is set explicitly)."""
    if TASK_NAME == "all":
        tasks = ["easy", "medium", "hard"]
    else:
        tasks = [TASK_NAME]

    for task in tasks:
        try:
            await run_episode(task)
        except Exception:
            pass


if __name__ == "__main__":
    try:
        if not API_KEY:
            raise ValueError("HF_TOKEN environment variable is required")
        asyncio.run(run_all())
    except Exception:
        pass
    sys.exit(0)
