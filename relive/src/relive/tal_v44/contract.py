"""Append independently switchable prompt factors to the exact MC2 input."""

from pathlib import Path

from relive.claim_revalidation.offline import digest, read_json
from relive.storage.artifacts import stable_hash
from relive.tal_v43.contract import BOUNDARY, RENDER
from relive.tal_v43_mc import contract as mc

from . import VERSION


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT.parents[1] / "configs" / "tal_v44_experiment.json"
PROMPTS = {name: ROOT / "prompts" / f"tal_v44_{name}.txt" for name in ("semantic_grounding", "atomic_refinement")}
VARIANTS = {"SG1": ["semantic_grounding"], "SG2": ["atomic_refinement"],
            "SG3": ["semantic_grounding", "atomic_refinement"]}
CONTROLS = ("MC1", "MC2")
ARMS = (*CONTROLS, *VARIANTS)


def protocol():
    config = read_json(CONFIG)
    if (config["format"] != VERSION or config["historical_controls"] != list(CONTROLS) or config["variants"] != VARIANTS
            or config["stage2_direct_rag"] is not False or config["attempts_per_arm_target"] != 1):
        raise ValueError("TAL44_CONFIGURATION_MISMATCH")
    spec = {**config, "base_protocol_sha256": mc.protocol()["protocol_sha256"],
            "prompt_sha256": {k: digest(p) for k, p in PROMPTS.items()}, "backend_config_sha256": mc.CONFIG_SHA256,
            "truth_status": "UNVERIFIED", "retry_calls": 0, "critic_calls": 0, "repair_calls": 0}
    return {**spec, "protocol_sha256": stable_hash(spec)}


def request(row, arm, identity):
    base = mc.request(row, "MC2", identity)
    boundary = "\n\n" + RENDER["JSON"] + "\n\n" + BOUNDARY
    core, sep, data = base["prompt"].partition(boundary)
    if not sep:
        raise ValueError("TAL44_MC2_PROMPT_BOUNDARY_MISSING")
    blocks = [PROMPTS[name].read_text(encoding="utf-8").strip() for name in VARIANTS[arm]]
    return {**base, "stage": "tal_v44_stage2", "prompt_version": VERSION,
            "prompt": "\n\n".join([core, *blocks]) + sep + data}
