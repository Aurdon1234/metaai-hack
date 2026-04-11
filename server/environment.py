"""
Protein Binding Site Design Environment - Server Logic.

Implements the same three-step agent workflow as the CRISPR benchmark, with
protein motifs, peptide design, binding-affinity scoring, and cross-binding
risk assessment.
"""

import random
import uuid
from typing import Any, Dict, List, Optional

from openenv.core.env_server import Environment
from openenv.core.rubrics import Rubric

from models import ProteinAction, ProteinObservation, ProteinState


# ============================================================================
# Rubric / grader
# ============================================================================

def _clamp(value: float) -> float:
    """Clamp safely inside (0, 1) with 2-decimal logging in mind."""
    return max(0.01, min(0.99, float(value)))


class ProteinGrader(Rubric):
    """
    Grader for all three tasks.

    The environment computes the reward inside each step() call and stores it
    as observation.reward. This rubric reads that value and clamps it to the
    open interval (0, 1).
    """

    def forward(self, action: Any, observation: Any) -> float:
        reward = getattr(observation, "reward", None)
        if reward is None:
            return 0.5
        return _clamp(float(reward))


# ============================================================================
# Synthetic protein data
# ============================================================================

MOTIF_PATTERNS = ("KXXL", "RGG", "KKXX")

# Easy sequence with multiple deterministic motif hits.
EASY_SEQUENCE = (
    "MSTNPKAALVTRGGQDLKKQVMNPTKDRLAVRGGHTPKKAALEMNKTVLQRGGAPLKQDLKKTIMNQ"
)

# Medium sequence with motif sites near a target residue.
MEDIUM_SEQUENCE = (
    "MVLSPADKTNVKAALEQRGGHTLKKQVMNPKAALDERVKLTGDRGGQALKKTTMNPQLIVRDKAL"
)
TARGET_POSITION = 38

# Hard task peptide candidates with controlled cross-binding profile.
CANDIDATE_GUIDES = [
    "KAALEDRGGH",  # high cross-binding
    "RGGHTPKKAA",  # safest
    "LVQDKKTTMN",  # moderate
]

_PROTEIN_SEED = 42


def _build_protein_excerpt() -> str:
    """
    Build a reproducible 500-aa context where candidate peptide similarities are
    intentionally imbalanced.
    """
    rng = random.Random(_PROTEIN_SEED)
    residues = "ACDEFGHIKLMNPQRSTVWY"
    protein = list(rng.choices(residues, k=500))

    def embed(peptide: str, positions: List[int], n_mismatches: int) -> None:
        for pos in positions:
            variant = list(peptide)
            # Introduce mismatches in the first four positions only.
            for idx in range(min(n_mismatches, len(variant), 4)):
                orig = variant[idx]
                replacement = rng.choice([aa for aa in residues if aa != orig])
                variant[idx] = replacement
            for k, aa in enumerate(variant):
                if pos + k < len(protein):
                    protein[pos + k] = aa

    # Candidate 0: many near-matches (higher risk).
    embed(CANDIDATE_GUIDES[0], [10, 55, 110, 170, 230, 300], 1)
    for k, aa in enumerate(CANDIDATE_GUIDES[0]):
        protein[10 + k] = aa

    # Candidate 1: one near-match (safest).
    embed(CANDIDATE_GUIDES[1], [360], 2)

    # Candidate 2: moderate number of near-matches.
    embed(CANDIDATE_GUIDES[2], [390, 430, 465], 1)

    return "".join(protein[:500])


GENOME_EXCERPT = _build_protein_excerpt()


# ============================================================================
# Helper functions (signatures preserved)
# ============================================================================

def _match_pattern(window: str, pattern: str) -> bool:
    if len(window) != len(pattern):
        return False
    for aa, pat in zip(window, pattern):
        if pat != "X" and aa != pat:
            return False
    return True


def find_pam_sites(sequence: str) -> List[int]:
    """
    Return positions of motif matches in the protein sequence.

    Signature intentionally preserved for API compatibility.
    """
    seq = sequence.upper()
    sites: List[int] = []

    for i in range(len(seq)):
        for pattern in MOTIF_PATTERNS:
            plen = len(pattern)
            if i + plen <= len(seq) and _match_pattern(seq[i : i + plen], pattern):
                sites.append(i)
                break

    return sorted(set(sites))


def extract_guide(sequence: str, pam_position: int) -> Optional[str]:
    """
    Extract a peptide near motif position.

    Signature intentionally preserved; returns an 8-15 aa peptide.
    """
    seq = sequence.upper()
    if not seq:
        return None

    peptide_len = 12
    if len(seq) < 8:
        return None

    start = max(0, pam_position - 4)
    end = start + peptide_len
    if end > len(seq):
        end = len(seq)
        start = max(0, end - peptide_len)

    peptide = seq[start:end]
    if 8 <= len(peptide) <= 15:
        return peptide
    return None


def compute_efficiency_score(guide: str) -> float:
    """
    Deterministic binding-affinity heuristic.

    Signature intentionally preserved; returns score in [0, 1].
    """
    peptide = (guide or "").upper().strip()
    if not (8 <= len(peptide) <= 15):
        return 0.0

    valid_residues = set("ACDEFGHIKLMNPQRSTVWY")
    if any(aa not in valid_residues for aa in peptide):
        return 0.0

    score = 0.0

    if any(aa in "LIVF" for aa in peptide):
        score += 0.3

    if any(aa in "KRDE" for aa in peptide):
        score += 0.3

    diversity = len(set(peptide)) / len(peptide)
    score += 0.4 * diversity

    return round(max(0.0, min(1.0, score)), 4)


def find_offtargets(
    guide: str,
    genome: str,
    max_mismatches: int = 3,
    max_seed_mismatches: int = 1,
) -> List[Dict[str, Any]]:
    """
    Sliding-window similarity scan for cross-binding risk.

    Signature intentionally preserved; counts windows with <=2 mismatches.
    """
    del max_seed_mismatches  # retained only for signature compatibility

    peptide = (guide or "").upper().strip()
    context = (genome or "").upper().strip()
    n = len(peptide)
    if n == 0 or len(context) < n:
        return []

    threshold = min(max_mismatches, 2)
    hits: List[Dict[str, Any]] = []

    for i in range(len(context) - n + 1):
        window = context[i : i + n]
        mismatches = sum(1 for a, b in zip(peptide, window) if a != b)
        if mismatches <= threshold:
            hits.append(
                {
                    "position": i,
                    "mismatches": mismatches,
                    "seed_mismatches": 0,
                    "sequence": window,
                }
            )

    return hits


# ============================================================================
# Pre-computed ground truth
# ============================================================================

_TRUE_PAM_SITES_EASY: List[int] = find_pam_sites(EASY_SEQUENCE)
_TRUE_PAM_SITES_MEDIUM: List[int] = find_pam_sites(MEDIUM_SEQUENCE)

_BEST_PAM_MEDIUM: int = min(
    _TRUE_PAM_SITES_MEDIUM,
    key=lambda p: abs(TARGET_POSITION - p),
) if _TRUE_PAM_SITES_MEDIUM else 0

_TRUE_OFFTARGET_COUNTS: List[int] = [
    len(find_offtargets(g, GENOME_EXCERPT)) for g in CANDIDATE_GUIDES
]

_TRUE_BEST_GUIDE_INDEX: int = _TRUE_OFFTARGET_COUNTS.index(min(_TRUE_OFFTARGET_COUNTS))

_TRUE_SAFETY_RANKING: List[int] = sorted(
    range(3), key=lambda i: _TRUE_OFFTARGET_COUNTS[i]
)


# ============================================================================
# Environment
# ============================================================================

class ProteinBindingEnvironment(Environment):
    """
    Protein Binding Site Design Environment.

    Three tasks are supported (set PROTEIN_TASK env var or pass task= to reset):
      easy   - Motif scanning
      medium - Peptide design + binding-affinity scoring
      hard   - Cross-binding safety assessment + peptide recommendation
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__(rubric=ProteinGrader())
        self._state = ProteinState()

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task: Optional[str] = None,
        **kwargs: Any,
    ) -> ProteinObservation:
        del seed, kwargs
        import os

        self._reset_rubric()

        task_name = (
            task
            or os.getenv("PROTEIN_TASK")
            or "easy"
        ).lower()
        if task_name not in ("easy", "medium", "hard"):
            task_name = "easy"

        eid = episode_id or str(uuid.uuid4())

        if task_name == "easy":
            self._state = ProteinState(
                episode_id=eid,
                step_count=0,
                task_name="easy",
                sequence=EASY_SEQUENCE,
                protein_sequence=EASY_SEQUENCE,
                true_pam_sites=_TRUE_PAM_SITES_EASY,
                true_motif_positions=_TRUE_PAM_SITES_EASY,
            )
            return ProteinObservation(
                done=False,
                reward=None,
                task="easy",
                sequence=EASY_SEQUENCE,
                protein_sequence=EASY_SEQUENCE,
                message=(
                    "TASK (easy): Find all motif positions in the protein sequence.\n"
                    "Motif rules: KXXL, RGG, KKXX (X = any amino acid).\n"
                    "Submit with action_type='scan_sequence' and 'pam_positions' as "
                    "the 0-based motif start indices.\n\n"
                    f"Protein sequence ({len(EASY_SEQUENCE)} aa):\n{EASY_SEQUENCE}"
                ),
            )

        if task_name == "medium":
            self._state = ProteinState(
                episode_id=eid,
                step_count=0,
                task_name="medium",
                sequence=MEDIUM_SEQUENCE,
                protein_sequence=MEDIUM_SEQUENCE,
                true_pam_sites=_TRUE_PAM_SITES_MEDIUM,
                true_motif_positions=_TRUE_PAM_SITES_MEDIUM,
                mutation_position=TARGET_POSITION,
                best_pam_position=_BEST_PAM_MEDIUM,
            )
            return ProteinObservation(
                done=False,
                reward=None,
                task="medium",
                sequence=MEDIUM_SEQUENCE,
                protein_sequence=MEDIUM_SEQUENCE,
                mutation_position=TARGET_POSITION,
                mutation_info=(
                    f"Target binding region centered near residue {TARGET_POSITION}. "
                    "Design a peptide near a valid motif."
                ),
                message=(
                    "TASK (medium): Design an 8-15 aa peptide near the target region "
                    f"around residue {TARGET_POSITION}.\n\n"
                    "Steps:\n"
                    "  1. Call action_type='design_guide' with 'position' set to a "
                    "valid motif start position.\n"
                    "  2. Call action_type='score_ontarget' with the returned peptide "
                    "(using legacy key 'guide') to get binding affinity.\n\n"
                    f"Protein sequence ({len(MEDIUM_SEQUENCE)} aa):\n{MEDIUM_SEQUENCE}"
                ),
            )

        self._state = ProteinState(
            episode_id=eid,
            step_count=0,
            task_name="hard",
            sequence=MEDIUM_SEQUENCE,
            protein_sequence=MEDIUM_SEQUENCE,
            candidate_guides=CANDIDATE_GUIDES,
            candidate_peptides=CANDIDATE_GUIDES,
            genome_excerpt=GENOME_EXCERPT,
            protein_context=GENOME_EXCERPT,
            true_offtarget_counts=_TRUE_OFFTARGET_COUNTS,
            true_best_guide_index=_TRUE_BEST_GUIDE_INDEX,
            checked_guides={},
        )
        return ProteinObservation(
            done=False,
            reward=None,
            task="hard",
            sequence=MEDIUM_SEQUENCE,
            protein_sequence=MEDIUM_SEQUENCE,
            candidate_guides=CANDIDATE_GUIDES,
            candidate_peptides=CANDIDATE_GUIDES,
            genome_excerpt=GENOME_EXCERPT,
            protein_context=GENOME_EXCERPT,
            checked_so_far={},
            message=(
                "TASK (hard): Assess cross-binding risk for 3 candidate peptides "
                "against the provided protein context, then recommend the safest.\n\n"
                "Steps:\n"
                "  1. For each candidate (index 0, 1, 2), call "
                "action_type='check_offtarget' with 'guide_index'.\n"
                "  2. After checking all 3, call action_type='select_best' with "
                "'ranking' (indices safest->most risky) and 'selected_guide_index'.\n\n"
                "Candidate peptides:\n"
                + "\n".join(f"  [{i}] {g}" for i, g in enumerate(CANDIDATE_GUIDES))
                + f"\n\nProtein context ({len(GENOME_EXCERPT)} aa) is in "
                "'genome_excerpt' for API compatibility."
            ),
        )

    # ------------------------------------------------------------------- step
    def step(
        self,
        action: ProteinAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> ProteinObservation:
        del timeout_s, kwargs
        self._state.step_count += 1
        task = self._state.task_name

        if task == "easy":
            return self._step_easy(action)
        if task == "medium":
            return self._step_medium(action)
        return self._step_hard(action)

    # --------------------------------------------------------- easy task step
    def _step_easy(self, action: ProteinAction) -> ProteinObservation:
        if action.action_type != "scan_sequence":
            return ProteinObservation(
                done=False,
                reward=_clamp(0.0),
                task="easy",
                sequence=self._state.sequence,
                protein_sequence=self._state.protein_sequence,
                message=(
                    f"Invalid action '{action.action_type}' for easy task. "
                    "Use action_type='scan_sequence'."
                ),
            )

        predicted = set(action.pam_positions or [])
        true_set = set(self._state.true_pam_sites)

        correct = predicted & true_set
        recall = len(correct) / len(true_set) if true_set else 1.0
        fp_penalty = max(0.0, (len(predicted - true_set) / max(len(true_set), 1)) * 0.1)
        raw = max(0.0, recall - fp_penalty)
        reward = round(_clamp(raw), 4)

        self._state.cumulative_reward += reward

        return ProteinObservation(
            done=True,
            reward=reward,
            task="easy",
            sequence=self._state.sequence,
            protein_sequence=self._state.protein_sequence,
            message=(
                f"Found {len(correct)}/{len(true_set)} motif sites correctly. "
                f"False positives: {len(predicted - true_set)}. "
                f"Reward: {reward:.4f}\n"
                f"True motif sites: {sorted(true_set)}\n"
                f"Your answer:      {sorted(predicted)}"
            ),
        )

    # ------------------------------------------------------- medium task step
    def _step_medium(self, action: ProteinAction) -> ProteinObservation:
        atype = action.action_type

        # ---- design_guide ----
        if atype == "design_guide":
            pos = action.position
            if pos is None:
                return ProteinObservation(
                    done=False,
                    reward=_clamp(0.0),
                    task="medium",
                    sequence=self._state.sequence,
                    protein_sequence=self._state.protein_sequence,
                    mutation_position=self._state.mutation_position,
                    message="design_guide requires a 'position' integer.",
                )

            true_motifs = set(self._state.true_pam_sites)
            dist = abs(self._state.mutation_position - pos)
            valid_motif = pos in true_motifs
            near_target = dist <= 25

            peptide = extract_guide(self._state.sequence, pos)
            reward = _clamp(0.0)
            if valid_motif and near_target and peptide:
                # Keep medium-task cumulative reward safely < 1.0
                reward = 0.39
                self._state.designed_guide = peptide
                self._state.designed_peptide = peptide
                msg = (
                    f"Valid motif at position {pos} (distance {dist} aa from target). "
                    f"Designed peptide: {peptide}\n"
                    "Now call score_ontarget with this peptide."
                )
            else:
                reasons = []
                if not valid_motif:
                    reasons.append(f"position {pos} is not a valid motif site")
                if not near_target:
                    reasons.append(f"too far from target region (dist={dist}, max=25)")
                if not peptide:
                    reasons.append("could not extract peptide segment safely")
                msg = "Invalid design_guide: " + "; ".join(reasons) + "."

            self._state.cumulative_reward += reward
            return ProteinObservation(
                done=False,
                reward=reward,
                task="medium",
                sequence=self._state.sequence,
                protein_sequence=self._state.protein_sequence,
                mutation_position=self._state.mutation_position,
                returned_guide=peptide if (valid_motif and near_target) else None,
                returned_peptide=peptide if (valid_motif and near_target) else None,
                message=msg,
            )

        # ---- score_ontarget ----
        if atype == "score_ontarget":
            peptide_seq = ((action.guide or action.peptide) or "").upper().strip()
            if not peptide_seq:
                return ProteinObservation(
                    done=False,
                    reward=_clamp(0.0),
                    task="medium",
                    sequence=self._state.sequence,
                    protein_sequence=self._state.protein_sequence,
                    message="score_ontarget requires a peptide string in 'guide' or 'peptide'.",
                )

            affinity = compute_efficiency_score(peptide_seq)
            reward = round(_clamp(0.6 * affinity), 4)
            self._state.ontarget_score = affinity
            self._state.binding_affinity_score = affinity
            self._state.cumulative_reward += reward

            return ProteinObservation(
                done=True,
                reward=reward,
                task="medium",
                sequence=self._state.sequence,
                protein_sequence=self._state.protein_sequence,
                mutation_position=self._state.mutation_position,
                returned_guide=peptide_seq,
                returned_peptide=peptide_seq,
                efficiency_score=affinity,
                binding_affinity_score=affinity,
                message=(
                    f"Binding affinity score: {affinity:.4f}\n"
                    f"Step reward: {reward:.4f} (= 0.6 x {affinity:.4f})\n"
                    f"Cumulative reward: {self._state.cumulative_reward:.4f}"
                ),
            )

        return ProteinObservation(
            done=False,
            reward=_clamp(0.0),
            task="medium",
            sequence=self._state.sequence,
            protein_sequence=self._state.protein_sequence,
            message=(
                f"Invalid action '{atype}' for medium task. "
                "Use 'design_guide' then 'score_ontarget'."
            ),
        )

    # --------------------------------------------------------- hard task step
    def _step_hard(self, action: ProteinAction) -> ProteinObservation:
        atype = action.action_type

        # ---- check_offtarget ----
        if atype == "check_offtarget":
            idx = action.guide_index if action.guide_index is not None else action.peptide_index
            if idx is None or idx not in (0, 1, 2):
                return ProteinObservation(
                    done=False,
                    reward=_clamp(0.0),
                    task="hard",
                    sequence=self._state.sequence,
                    protein_sequence=self._state.protein_sequence,
                    candidate_guides=self._state.candidate_guides,
                    candidate_peptides=self._state.candidate_peptides,
                    genome_excerpt=self._state.genome_excerpt,
                    protein_context=self._state.protein_context,
                    checked_so_far=dict(self._state.checked_guides),
                    message="check_offtarget requires 'guide_index' (or 'peptide_index') in {0, 1, 2}.",
                )

            peptide_seq = self._state.candidate_guides[idx]
            hits = find_offtargets(peptide_seq, self._state.genome_excerpt)
            count = len(hits)

            key = str(idx)
            self._state.checked_guides[key] = count
            # Keep hard-task cumulative reward safely < 1.0
            reward = _clamp(0.0)
            self._state.cumulative_reward += reward

            result_payload = {
                "guide_index": idx,
                "peptide_index": idx,
                "guide_sequence": peptide_seq,
                "peptide_sequence": peptide_seq,
                "off_target_count": count,
                "cross_binding_count": count,
                "hits": hits[:5],
                "total_hits": count,
            }

            return ProteinObservation(
                done=False,
                reward=reward,
                task="hard",
                sequence=self._state.sequence,
                protein_sequence=self._state.protein_sequence,
                candidate_guides=self._state.candidate_guides,
                candidate_peptides=self._state.candidate_peptides,
                genome_excerpt=self._state.genome_excerpt,
                protein_context=self._state.protein_context,
                offtarget_result=result_payload,
                cross_binding_result=result_payload,
                checked_so_far=dict(self._state.checked_guides),
                message=(
                    f"Peptide [{idx}] ({peptide_seq}): {count} cross-binding hit(s) found.\n"
                    f"Candidates checked so far: {list(self._state.checked_guides.keys())}\n"
                    + (
                        "Check the remaining candidates, then call select_best."
                        if len(self._state.checked_guides) < 3
                        else "All 3 candidates checked. Now call select_best."
                    )
                ),
            )

        # ---- select_best ----
        if atype == "select_best":
            checked = self._state.checked_guides
            all_checked = len(checked) == 3
            ranking = action.ranking or []
            sel_idx = (
                action.selected_guide_index
                if action.selected_guide_index is not None
                else action.selected_peptide_index
            )

            raw_reward = 0.0
            if all_checked:
                raw_reward += 0.3
            if ranking and list(ranking) == _TRUE_SAFETY_RANKING:
                raw_reward += 0.4
            if sel_idx == _TRUE_BEST_GUIDE_INDEX:
                raw_reward += 0.3

            # Keep the full hard-task cumulative score strictly within (0, 1):
            # three check_offtarget calls contribute 0.01 each, so cap final
            # select_best reward at 0.96 (0.03 + 0.96 = 0.99 max).
            reward = round(max(0.01, min(0.96, raw_reward)), 4)
            self._state.cumulative_reward += reward

            true_counts = self._state.true_offtarget_counts
            return ProteinObservation(
                done=True,
                reward=reward,
                task="hard",
                sequence=self._state.sequence,
                protein_sequence=self._state.protein_sequence,
                candidate_guides=self._state.candidate_guides,
                candidate_peptides=self._state.candidate_peptides,
                checked_so_far=dict(checked),
                message=(
                    "=== Hard Task Complete ===\n"
                    f"True cross-binding counts: {true_counts}\n"
                    f"True safety ranking (safest->risky): {_TRUE_SAFETY_RANKING}\n"
                    f"True safest peptide: [{_TRUE_BEST_GUIDE_INDEX}] "
                    f"{CANDIDATE_GUIDES[_TRUE_BEST_GUIDE_INDEX]}\n\n"
                    f"Your ranking:     {ranking}\n"
                    f"Your selection:   [{sel_idx}]\n\n"
                    "Step reward breakdown:\n"
                    f"  All 3 checked:   {'+0.3' if all_checked else '+0.0'}\n"
                    f"  Correct ranking: {'+0.4' if list(ranking)==_TRUE_SAFETY_RANKING else '+0.0'}\n"
                    f"  Correct pick:    {'+0.3' if sel_idx==_TRUE_BEST_GUIDE_INDEX else '+0.0'}\n"
                    f"  Step reward:     {reward:.2f}\n"
                    f"  Cumulative:      {self._state.cumulative_reward:.4f}"
                ),
            )

        return ProteinObservation(
            done=False,
            reward=_clamp(0.0),
            task="hard",
            sequence=self._state.sequence,
            protein_sequence=self._state.protein_sequence,
            candidate_guides=self._state.candidate_guides,
            candidate_peptides=self._state.candidate_peptides,
            genome_excerpt=self._state.genome_excerpt,
            protein_context=self._state.protein_context,
            checked_so_far=dict(self._state.checked_guides),
            message=(
                f"Invalid action '{atype}' for hard task. "
                "Use 'check_offtarget' (x3) then 'select_best'."
            ),
        )

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> ProteinState:
        return self._state


# Backward-compatible aliases
CRISPRGrader = ProteinGrader
CRISPREnvironment = ProteinBindingEnvironment
