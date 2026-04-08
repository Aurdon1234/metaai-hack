"""
Protein Binding Site Design Environment - Data Models.

Pydantic models defining the action, observation, and state for the
three-task environment.

Tasks
-----
easy   : Find binding motifs in a protein sequence.
medium : Design a peptide near a motif and score binding affinity.
hard   : Assess cross-binding risk for 3 candidate peptides and
         recommend the safest one.
"""

from typing import Any, Dict, List, Optional
from openenv.core.env_server import Action, Observation, State


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class ProteinAction(Action):
    """
    A single step taken by the agent in the protein-binding environment.

    action_type must be one of:
        scan_sequence   - (easy)   Submit predicted motif positions.
        design_guide    - (medium) Request peptide near a motif position.
        score_ontarget  - (medium) Score peptide binding affinity.
        check_offtarget - (hard)   Check cross-binding for one candidate peptide.
        select_best     - (hard)   Submit final peptide ranking + recommendation.
    """

    action_type: str

    # --- scan_sequence (easy) -------------------------------------------
    # Agent submits the list of motif positions it found.
    pam_positions: Optional[List[int]] = None

    # --- design_guide (medium) ------------------------------------------
    # Agent selects which motif position to target.
    position: Optional[int] = None

    # --- score_ontarget (medium) ----------------------------------------
    # Legacy field name kept for API compatibility. Semantically this is peptide.
    guide: Optional[str] = None
    peptide: Optional[str] = None

    # --- check_offtarget (hard) -----------------------------------------
    # Legacy field name kept for API compatibility. Semantically peptide index.
    guide_index: Optional[int] = None
    peptide_index: Optional[int] = None

    # --- select_best (hard) ---------------------------------------------
    # Agent's safety ranking (safest -> most dangerous) and final pick.
    ranking: Optional[List[int]] = None           # e.g. [1, 2, 0]
    selected_guide_index: Optional[int] = None    # legacy key
    selected_peptide_index: Optional[int] = None


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class ProteinObservation(Observation):
    """
    What the agent sees after each step.

    Common fields (all tasks)
    -------------------------
    task            : "easy" | "medium" | "hard"
    sequence        : Backward-compatible sequence field.
    protein_sequence: Canonical protein sequence field.
    message         : Human-readable feedback / instructions.

    Medium-task fields
    ------------------
    mutation_position      : Target residue position.
    mutation_info          : Text description of the target region.
    returned_guide         : Legacy response key (contains peptide string).
    returned_peptide       : Canonical peptide response key.
    efficiency_score       : Legacy score key (binding affinity).
    binding_affinity_score : Canonical score key.

    Hard-task fields
    ----------------
    candidate_guides      : Legacy list key (contains peptide strings).
    candidate_peptides    : Canonical list of 3 peptide candidates.
    genome_excerpt        : Legacy context key.
    protein_context       : Canonical protein context sequence.
    offtarget_result      : Legacy result key (cross-binding data).
    cross_binding_result  : Canonical result key.
    checked_so_far        : Dict mapping index -> cross-binding count.
    """

    task: str
    sequence: str
    protein_sequence: Optional[str] = None
    message: str

    # Medium
    mutation_position: Optional[int] = None
    mutation_info: Optional[str] = None
    returned_guide: Optional[str] = None
    returned_peptide: Optional[str] = None
    efficiency_score: Optional[float] = None
    binding_affinity_score: Optional[float] = None

    # Hard
    candidate_guides: Optional[List[str]] = None
    candidate_peptides: Optional[List[str]] = None
    genome_excerpt: Optional[str] = None
    protein_context: Optional[str] = None
    offtarget_result: Optional[Dict[str, Any]] = None
    cross_binding_result: Optional[Dict[str, Any]] = None
    checked_so_far: Optional[Dict[str, int]] = None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ProteinState(State):
    """
    Internal episode metadata (not exposed to the agent directly).
    """

    task_name: str = "easy"
    sequence: str = ""
    protein_sequence: str = ""

    # Easy
    true_pam_sites: List[int] = []
    true_motif_positions: List[int] = []

    # Medium
    mutation_position: int = 0
    best_pam_position: int = 0
    designed_guide: Optional[str] = None
    designed_peptide: Optional[str] = None
    ontarget_score: Optional[float] = None
    binding_affinity_score: Optional[float] = None

    # Hard
    candidate_guides: List[str] = []
    candidate_peptides: List[str] = []
    genome_excerpt: str = ""
    protein_context: str = ""
    true_offtarget_counts: List[int] = []   # [count_p0, count_p1, count_p2]
    true_best_guide_index: int = 0          # index of safest peptide
    checked_guides: Dict[str, int] = {}     # index_str -> count discovered

    # Reward tracking
    cumulative_reward: float = 0.0


# Backward-compatible aliases
CRISPRAction = ProteinAction
CRISPRObservation = ProteinObservation
CRISPRState = ProteinState
