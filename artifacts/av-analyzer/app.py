import streamlit as st
import openai
import json
import os
import copy
from collections import Counter
from datetime import datetime

st.set_page_config(
    page_title="AV Incident Investigation System",
    page_icon="🚔",
    layout="wide",
)

api_key = os.environ.get("OPENAI_API_KEY", "")
if not api_key:
    st.error("No OpenAI API key found. Please set the OPENAI_API_KEY secret.")
    st.stop()

# ── SESSION STATE ──────────────────────────────────────────────────────────────
if "incidents" not in st.session_state:
    st.session_state.incidents = []   # list of dicts: {party, root_cause, risk_level, conflict_score, timestamp}

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}

SYSTEM_PROMPT = (
    "You are an expert in autonomous vehicle safety analysis. "
    "Given an incident report, return ONLY a valid JSON object with these exact fields:\n"
    "- collision_type (string): brief label for the type of collision (e.g. 'Rear-end', 'Pedestrian strike', 'Side-swipe')\n"
    "- risk_level (string): one of 'low', 'medium', 'high'\n"
    "- root_cause (string): one of 'perception', 'planning', 'human', 'environment'\n"
    "- confidence (number): a value between 0 and 1\n"
    "- reasoning (string): 1-2 sentences explaining the analysis\n\n"
    "Return ONLY the JSON object, no markdown, no explanation."
)

LIABILITY_PARTIES = {
    "av":      "⚙️ Autonomous System",
    "human":   "🧑 Human Driver",
    "shared":  "⚖️ Shared Responsibility",
    "unclear": "❓ Unclear — Requires Investigation",
}

PARTY_COLORS = {"av": "🔴", "human": "🟠", "shared": "🟡", "unclear": "⚪"}

ROOT_CAUSE_LABELS = {
    "perception":          "Perception",
    "planning":            "Planning",
    "planning/prediction": "Planning / Prediction",
    "human":               "Human",
    "environment":         "Environment",
    "control":             "Control / Actuation",
}

LAYER_ORDER = ["perception", "prediction", "planning", "control", "environment", "human_behavior"]

LAYER_DISPLAY = {
    "perception":     ("👁️",  "Perception"),
    "prediction":     ("🔮",  "Prediction"),
    "planning":       ("🧠",  "Planning"),
    "control":        ("🔧",  "Control / Actuation"),
    "environment":    ("🌧️", "Environment"),
    "human_behavior": ("🧑",  "Human Behavior"),
}

STATUS_DISPLAY = {
    "success":         ("✅", "Success",          "#1a7a1a", "#e8f5e9"),
    "partial_failure": ("⚠️", "Partial Failure",  "#b35c00", "#fff3e0"),
    "failure":         ("❌", "Failure",           "#c62828", "#ffebee"),
    "unknown":         ("❓", "Unknown",            "#555",    "#f5f5f5"),
}

LAYER_SIGNAL_MAP: dict[str, dict[str, list[str]]] = {
    "perception": {
        "failure": [
            "failed to detect", "did not detect", "sensor failure", "missed", "blind spot",
            "lidar failed", "radar failed", "camera failed", "not detected", "undetected",
            "detection failure",
        ],
        "success": [
            "detected", "sensor detected", "lidar detected", "camera detected",
            "radar detected", "identified", "flagged", "saw the",
        ],
    },
    "prediction": {
        "failure": [
            "misjudged", "incorrect trajectory", "wrong trajectory", "speed estimation",
            "failed to predict", "incorrectly predicted", "underestimated speed",
            "overestimated", "unexpected movement", "trajectory error", "prediction error",
            "did not anticipate", "failed to anticipate", "miscalculated",
        ],
        "success": [
            "correctly predicted", "trajectory assessed", "speed correctly estimated",
            "accurate prediction",
        ],
    },
    "planning": {
        "failure": [
            "did not yield", "failed to yield", "unsafe maneuver", "planning failure",
            "failed to stop", "failed to brake", "no response", "failed to respond",
            "wrong decision", "chose to continue", "did not slow", "did not brake",
            "insufficient deceleration", "selected wrong", "incorrect path",
        ],
        "success": [
            "yielded", "correct path", "safe maneuver", "correctly planned", "evasive action",
        ],
    },
    "control": {
        "failure": [
            "control failure", "actuator failure", "brake failure",
            "steering failed", "mechanical failure",
        ],
        "partial_failure": [
            "insufficient braking", "delayed", "latency", "too late",
            "braked but", "attempted to brake", "response time", "delayed response",
            "partial brake",
        ],
        "success": [
            "braked in time", "successfully stopped", "correct actuation", "fully braked",
        ],
    },
    "environment": {
        "failure": [
            "fog", "heavy rain", "wet road", "low visibility", "glare", "ice", "snow",
            "poor lighting", "road debris", "occlusion", "blinding sun", "dark",
        ],
        "partial_failure": [
            "night", "rain", "overcast", "dusk", "dawn",
        ],
    },
    "human_behavior": {
        "failure": [
            "driver error", "human error", "driver failed", "driver caused",
            "pedestrian ran", "cyclist swerved", "ran red light", "driving under",
        ],
        "partial_failure": [
            "pedestrian", "cyclist", "jaywalking", "darted", "sudden movement",
            "unpredictable", "ran red", "wrong lane", "speeding", "intoxicated",
            "unexpected", "driver",
        ],
    },
}


# ── CORE FUNCTIONS ─────────────────────────────────────────────────────────────

def analyze(client: openai.OpenAI, text: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()},
        ],
        temperature=0.2,
    )
    raw = response.choices[0].message.content.strip()
    return json.loads(raw)


def apply_policy_rules(result: dict, description: str) -> tuple[dict, list[str]]:
    result = copy.deepcopy(result)
    triggered = []
    collision_type = result.get("collision_type", "").lower()
    root_cause = result.get("root_cause", "").lower()
    risk = result.get("risk_level", "low")
    desc_lower = description.lower()

    if "pedestrian" in collision_type or "pedestrian" in desc_lower:
        if RISK_ORDER.get(risk, 0) < RISK_ORDER["medium"]:
            result["risk_level"] = "medium"
            triggered.append("Pedestrian involvement → risk raised to at least **medium**")

    for kw in ["drag", "run over", "secondary impact"]:
        if kw in desc_lower:
            if RISK_ORDER.get(result["risk_level"], 0) < RISK_ORDER["high"]:
                result["risk_level"] = "high"
                triggered.append(f'Keyword "{kw}" detected → risk escalated to **high**')
            break

    hazard_detected = any(p in desc_lower for p in [
        "detected", "sensor", "lidar", "radar", "camera", "saw", "identified"
    ])
    no_response = any(p in desc_lower for p in [
        "failed to brake", "did not brake", "failed to stop", "did not stop",
        "failed to respond", "no response", "did not respond", "failed to avoid"
    ])
    if hazard_detected and no_response and root_cause not in ("planning", "control"):
        result["root_cause"] = "planning"
        triggered.append("Hazard detected but no response → root cause overridden to **planning**")

    return result, triggered


def compute_conflict(r1: dict, r2: dict) -> tuple[int, list]:
    conflicts = []

    def norm(s):
        return s.strip().lower()

    ct1, ct2 = norm(r1.get("collision_type", "")), norm(r2.get("collision_type", ""))
    if ct1 != ct2:
        overlap = set(ct1.split()) & set(ct2.split())
        conflicts.append(("major" if not overlap else "minor", "collision_type", ct1, ct2))

    rc1, rc2 = norm(r1.get("root_cause", "")), norm(r2.get("root_cause", ""))
    if rc1 != rc2:
        conflicts.append(("major", "root_cause", rc1, rc2))

    rl1, rl2 = norm(r1.get("risk_level", "")), norm(r2.get("risk_level", ""))
    if rl1 != rl2:
        diff = abs(RISK_ORDER.get(rl1, 0) - RISK_ORDER.get(rl2, 0))
        conflicts.append(("major" if diff > 1 else "minor", "risk_level", rl1, rl2))

    has_major = any(c[0] == "major" for c in conflicts)
    has_minor = any(c[0] == "minor" for c in conflicts)
    return (2 if has_major else (1 if has_minor else 0)), conflicts


def merge_results(r1: dict, r2: dict, conflict_score: int) -> dict:
    merged = {k: r1.get(k, r2.get(k, "")) for k in ("collision_type", "root_cause", "risk_level", "reasoning")}
    rl1, rl2 = r1.get("risk_level", "low"), r2.get("risk_level", "low")
    merged["risk_level"] = rl1 if RISK_ORDER.get(rl1, 0) >= RISK_ORDER.get(rl2, 0) else rl2
    avg_conf = (r1.get("confidence", 0) + r2.get("confidence", 0)) / 2
    merged["confidence"] = max(0.0, round(avg_conf - {0: 0.0, 1: 0.1, 2: 0.2}.get(conflict_score, 0), 2))
    return merged


def compute_liability(
    final: dict,
    police_text: str,
    vehicle_text: str,
    conflict_score: int,
    stack_layers: dict | None = None,
) -> dict:
    root_cause = final.get("root_cause", "").lower()
    combined = (police_text + " " + vehicle_text).lower()
    party = "unclear"
    rules_fired = []
    reasoning_parts = []

    # ── Derive rich signals from stack layer analysis when available ──────────
    if stack_layers:
        _sl = stack_layers
        perception_failed  = _sl["perception"]["status"]     == "failure"
        prediction_failed  = _sl["prediction"]["status"]     == "failure"
        planning_failed    = _sl["planning"]["status"]       in ("failure", "partial_failure")
        control_partial    = _sl["control"]["status"]        == "partial_failure"
        human_contributed  = _sl["human_behavior"]["status"] in ("failure", "partial_failure")
        human_primary      = _sl["human_behavior"]["status"] == "failure"
        env_dominant       = _sl["environment"]["status"]    in ("failure", "partial_failure") and not any(
            _sl[l]["status"] in ("failure", "partial_failure")
            for l in ["perception", "prediction", "planning", "control"]
        )
        av_stack_failed = any(
            _sl[l]["status"] in ("failure", "partial_failure")
            for l in ["perception", "prediction", "planning", "control"]
        )
    else:
        # Fallback: keyword-based detection when no stack analysis available
        perception_failed  = root_cause == "perception" or any(k in combined for k in [
            "failed to detect", "did not detect", "sensor failure", "missed",
            "lidar failed", "radar failed", "camera failed", "blind spot",
        ])
        prediction_failed  = any(k in combined for k in [
            "misjudged", "trajectory error", "failed to predict", "prediction error",
        ])
        planning_failed    = root_cause in ("planning", "planning/prediction") or any(k in combined for k in [
            "detected but", "saw but", "failed to brake", "failed to stop",
            "insufficient braking", "latency", "planning failure",
        ])
        control_partial    = any(k in combined for k in [
            "insufficient braking", "delayed", "latency", "attempted to brake",
        ])
        human_contributed  = root_cause == "human" or any(k in combined for k in [
            "driver error", "human error", "ran red light", "wrong lane",
            "intoxicated", "speeding", "jaywalking", "darted", "unpredictable",
        ])
        human_primary      = human_contributed and root_cause == "human"
        env_dominant       = root_cause == "environment"
        av_stack_failed    = perception_failed or prediction_failed or planning_failed

    av_failed_detect      = perception_failed
    av_detected_no_response = planning_failed or prediction_failed
    human_caused          = human_contributed
    av_failed_mitigate    = av_stack_failed or any(k in combined for k in [
        "failed to mitigate", "could have avoided", "av failed", "system failed",
        "emergency braking", "did not respond", "no response",
    ])
    human_unpredictable   = any(k in combined for k in [
        "unpredictable", "darted", "sudden", "unexpected", "erratic",
        "jaywalking", "wrong way", "without warning",
    ])

    if human_caused and av_failed_mitigate:
        party = "shared"
        rules_fired.append("Human caused initial conditions AND AV failed to mitigate")
        reasoning_parts.append(
            "Evidence indicates the human driver contributed to the initial impact conditions, "
            "while the autonomous system also failed to execute a mitigating response."
        )
    if av_failed_detect and not human_caused:
        party = "av"
        rules_fired.append("AV failed to detect hazard (perception failure)")
        reasoning_parts.append(
            "The autonomous system failed to detect a hazard that should have been within "
            "sensor range, indicating a perception-layer deficiency attributable to the AV."
        )
    if av_detected_no_response and not human_caused:
        party = "av"
        rules_fired.append("AV detected hazard but response was insufficient (planning/control failure)")
        reasoning_parts.append(
            "The system registered the hazard but failed to execute an adequate response, "
            "pointing to a planning or control failure within the autonomous stack."
        )
    if human_unpredictable and not av_failed_detect and not av_detected_no_response:
        party = "human"
        rules_fired.append("Human behavior was unpredictable; no clear AV system fault detected")
        reasoning_parts.append(
            "The incident appears to have been triggered by unpredictable human behavior "
            "that exceeded the reasonably foreseeable operating domain of the AV system."
        )
    if av_failed_detect and human_caused and party != "shared":
        party = "shared"
        rules_fired.append("Both AV perception failure and human fault signals present")
        reasoning_parts.append(
            "Signals from both sources suggest contributing factors on both the human and "
            "autonomous system sides, warranting a shared liability determination."
        )

    # ── Stack-layer-specific rules (higher precision when layer data available) ─
    if stack_layers:
        if prediction_failed and not human_caused and party not in ("av", "shared"):
            party = "av"
            rules_fired.append("AV prediction layer failed (misjudged trajectory/speed/intent)")
            reasoning_parts.append(
                "The AV prediction module misjudged the trajectory, speed, or intent of an "
                "obstacle — a failure intrinsic to the autonomous stack."
            )
        if prediction_failed and planning_failed and party != "shared":
            if not human_caused:
                party = "av"
                rules_fired.append("Compounded AV failure: prediction error propagated to unsafe planning decision")
                reasoning_parts.append(
                    "A prediction error caused the planning module to commit to an unsafe maneuver, "
                    "representing a cascading failure within the AV stack."
                )
            else:
                party = "shared"
                rules_fired.append("Human behavior contributed; AV prediction+planning also failed")
                reasoning_parts.append(
                    "While human behavior was a contributing factor, the AV prediction and "
                    "planning layers independently failed to select a safe response."
                )
        if env_dominant and party == "unclear":
            reasoning_parts.append(
                "Environmental conditions appear to be the dominant factor with no clear AV "
                "or human fault signal — determination remains unclear pending further investigation."
            )

    if party == "unclear" and not rules_fired:
        reasoning_parts.append(
            "Insufficient evidence in the available reports to conclusively attribute "
            "responsibility to any single party. A full investigation is required."
        )

    base_conf = 0.85 if len(rules_fired) == 1 else (0.70 if len(rules_fired) > 1 else 0.45)
    conflict_penalty = {0: 0.0, 1: 0.12, 2: 0.25}.get(conflict_score, 0)
    liability_confidence = max(0.10, round(base_conf - conflict_penalty, 2))

    if liability_confidence < 0.35 and party != "unclear":
        reasoning_parts.append(
            "Due to significant conflict between source reports, this determination "
            "carries high uncertainty and must be reviewed by a qualified investigator."
        )
        party = "unclear"

    return {
        "party": party,
        "confidence": liability_confidence,
        "reasoning": " ".join(reasoning_parts) if reasoning_parts else "No clear liability signal found.",
        "rules_fired": rules_fired,
    }


def validate_and_correct(final: dict, liability: dict, police_text: str, vehicle_text: str) -> dict:
    """
    Check for logical contradictions between signals, root_cause, and liability.
    Returns corrected final/liability dicts plus a full audit of what was found and fixed.
    """
    combined = (police_text + " " + vehicle_text).lower()

    # ── Shared signal flags (mirrors those in compute_liability / build_decision_trace)
    perception_ok = any(k in combined for k in [
        "detected", "lidar detected", "radar detected", "camera detected",
        "sensor detected", "identified", "saw the", "flagged",
    ])
    perception_fail = any(k in combined for k in [
        "failed to detect", "did not detect", "sensor failure", "missed",
        "blind spot", "lidar failed", "radar failed", "camera failed",
    ])
    response_fail = any(k in combined for k in [
        "failed to brake", "did not brake", "failed to stop", "no response",
        "failed to respond", "latency", "delayed", "insufficient braking", "planning failure",
    ])
    av_no_response_signal = any(k in combined for k in [
        "detected but", "saw but", "identified but", "failed to brake",
        "failed to stop", "insufficient braking", "delayed response",
        "response time", "latency", "planning failure",
    ])
    human_caused_text = any(k in combined for k in [
        "driver error", "human error", "driver failed", "ran red light",
        "wrong lane", "intoxicated", "distracted driver", "speeding",
        "jaywalking", "darted", "sudden movement", "unpredictable",
    ])
    av_failed_mitigate = any(k in combined for k in [
        "failed to mitigate", "could have avoided", "av failed", "system failed",
        "emergency brake", "emergency braking", "did not respond", "no response",
    ])

    cf = copy.deepcopy(final)
    cl = copy.deepcopy(liability)
    root_cause = cf.get("root_cause", "").lower()
    party      = cl.get("party", "unclear")

    contradictions   = []
    resolution_notes = []

    # ── Check 1: Perception reported as OK but root_cause == "perception"
    if perception_ok and not perception_fail and root_cause == "perception":
        contradictions.append(
            "Perception layer shows **successful detection** signals, yet root cause was classified as "
            "**perception failure** — these are mutually exclusive."
        )
        if response_fail or av_no_response_signal:
            cf["root_cause"] = "planning"
            resolution_notes.append(
                "Root cause corrected **perception → planning** "
                "(detection succeeded; response pipeline failed)."
            )
        else:
            cf["root_cause"] = "environment"
            resolution_notes.append(
                "Root cause corrected **perception → environment** "
                "(no downstream failure evidence; external factors assumed)."
            )
        cf["confidence"] = max(0.0, round(cf.get("confidence", 0) - 0.15, 2))

    # ── Check 2: Planning failure signals present, root_cause not "planning" or "perception"
    if response_fail and av_no_response_signal and root_cause not in ("planning", "perception"):
        if not (human_caused_text and root_cause == "human"):
            contradictions.append(
                f"Planning/response failure signals are present (latency, insufficient braking, "
                f"no response), but root cause is classified as **'{root_cause}'**."
            )
            cf["root_cause"] = "planning"
            resolution_notes.append(
                "Root cause corrected to **planning** based on response failure evidence."
            )
            cf["confidence"] = max(0.0, round(cf.get("confidence", 0) - 0.10, 2))
        else:
            resolution_notes.append(
                "Planning failure signals noted as **secondary factor** alongside primary human causation."
            )

    # ── Check 3: Conflicting perception signals (both OK and FAIL in same reports)
    if perception_ok and perception_fail:
        contradictions.append(
            "**Conflicting perception signals**: reports simultaneously indicate both "
            "successful sensor detection and sensor failure — sources are internally inconsistent."
        )
        resolution_notes.append(
            "Perception status marked **ambiguous**. Confidence reduced; manual review of raw sensor logs required."
        )
        cf["confidence"]  = max(0.0, round(cf.get("confidence", 0) - 0.10, 2))
        cl["confidence"] = max(0.10, round(cl.get("confidence", 0) - 0.10, 2))

    # ── Check 4: Liability = "av" but root_cause = "human" with no AV mitigation failure
    if party == "av" and cf.get("root_cause", "") == "human" and not av_failed_mitigate:
        contradictions.append(
            "Liability attributed to **Autonomous System**, but root cause is **human** "
            "with no AV mitigation failure detected — logically inconsistent."
        )
        cl["party"]      = "unclear"
        cl["confidence"] = max(0.10, round(cl.get("confidence", 0) - 0.20, 2))
        cl["reasoning"]  = cl.get("reasoning", "") + (
            " Contradiction detected: liability attribution revised to 'unclear' pending manual review."
        )
        resolution_notes.append(
            "Liability corrected **AV → unclear** (root cause and liability were contradictory)."
        )

    # ── Check 5: Liability = "human" but AV system failure is the root cause
    if party == "human" and cf.get("root_cause", "") in ("perception", "planning") and not human_caused_text:
        contradictions.append(
            "Liability attributed to **Human Driver**, but root cause indicates an "
            "**AV system failure** — attribution does not match failure evidence."
        )
        cl["party"]     = "av"
        cl["reasoning"] = cl.get("reasoning", "") + (
            " Contradiction detected: liability corrected to Autonomous System based on root cause."
        )
        resolution_notes.append(
            "Liability corrected **human → AV** (AV system failure is root cause; no human causal signals)."
        )

    # ── Append resolution note to reasoning if anything was changed
    if resolution_notes:
        suffix = " [Consistency correction: " + " | ".join(resolution_notes) + "]"
        cf["reasoning"] = cf.get("reasoning", "") + suffix

    severity = "clean" if not contradictions else (
        "adjusted" if len(contradictions) <= 1 else "uncertain"
    )

    return {
        "is_consistent":      len(contradictions) == 0,
        "severity":           severity,
        "contradictions":     contradictions,
        "resolution_notes":   resolution_notes,
        "corrected_final":    cf,
        "corrected_liability": cl,
    }


def analyze_av_stack_layers(
    final: dict,
    police_text: str,
    vehicle_text: str,
) -> dict:
    """
    Evaluate each AV stack layer from keyword evidence in the source reports.
    Returns:
      {
        layer_name: {
          status:   "success"|"partial_failure"|"failure"|"unknown",
          reasons:  [str, ...],     # matched signal phrases
          evidence: [{source, quote}, ...],
        },
        ...
        "derived_root_cause": str,  # root cause derived from failed layers
        "failed_layers":      [str],
        "partial_layers":     [str],
      }
    """
    combined = (police_text + " " + vehicle_text).lower()

    layers: dict[str, dict] = {}

    for layer in LAYER_ORDER:
        signals = LAYER_SIGNAL_MAP.get(layer, {})
        status  = "unknown"
        reasons: list[str] = []

        # Priority order: failure > partial_failure > success
        for sev in ("failure", "partial_failure", "success"):
            kws = signals.get(sev, [])
            matched = [kw for kw in kws if kw in combined]
            if matched:
                status  = sev
                reasons = matched
                break

        evidence: list[dict] = []
        if reasons:
            evidence = _evidence_for_step(police_text, vehicle_text, reasons, max_each=1)

        layers[layer] = {"status": status, "reasons": reasons, "evidence": evidence}

    # ── Derive root cause from failed/partial layers ───────────────────────
    failed  = [l for l in LAYER_ORDER[:4] if layers[l]["status"] == "failure"]
    partial = [l for l in LAYER_ORDER[:4] if layers[l]["status"] == "partial_failure"]

    perception_failed  = layers["perception"]["status"] == "failure"
    prediction_failed  = layers["prediction"]["status"] == "failure"
    planning_failed    = layers["planning"]["status"] in ("failure", "partial_failure")
    control_partial    = layers["control"]["status"] == "partial_failure"
    control_failed     = layers["control"]["status"] == "failure"
    env_failed         = layers["environment"]["status"] in ("failure", "partial_failure")
    human_contributed  = layers["human_behavior"]["status"] in ("failure", "partial_failure")

    if perception_failed:
        derived_rc = "perception"
    elif prediction_failed and planning_failed:
        derived_rc = "planning/prediction"
    elif prediction_failed:
        derived_rc = "planning/prediction"
    elif planning_failed:
        derived_rc = "planning"
    elif control_failed:
        derived_rc = "control"
    elif human_contributed and not any(
        layers[l]["status"] in ("failure", "partial_failure")
        for l in ["perception", "prediction", "planning", "control"]
    ):
        derived_rc = "human"
    elif env_failed and not any(
        layers[l]["status"] in ("failure", "partial_failure")
        for l in ["perception", "prediction", "planning", "control"]
    ):
        derived_rc = "environment"
    else:
        # Fall back to AI-derived root cause
        derived_rc = final.get("root_cause", "unknown")

    return {
        **layers,
        "derived_root_cause": derived_rc,
        "failed_layers":       [l for l in LAYER_ORDER if layers[l]["status"] == "failure"],
        "partial_layers":      [l for l in LAYER_ORDER if layers[l]["status"] == "partial_failure"],
    }


def compute_workflow_decisions(final: dict, liability: dict, conflict_score: int) -> dict:
    """Rule-based operational decision flags."""
    party      = liability.get("party", "unclear")
    risk_level = final.get("risk_level", "low")
    lib_conf   = liability.get("confidence", 0)

    requires_human_review    = conflict_score >= 1 or party == "unclear" or lib_conf < 0.50
    regulatory_report_required = risk_level == "high"
    legal_review_flag         = party in ("av", "shared")

    triggered = []
    if conflict_score >= 1:
        triggered.append(f"Conflict score {conflict_score} ≥ 1 → human review required")
    if party == "unclear":
        triggered.append("Liability is unclear → human review required")
    if lib_conf < 0.50:
        triggered.append(f"Liability confidence {int(lib_conf*100)}% < 50% → human review required")
    if risk_level == "high":
        triggered.append("Risk level is high → regulatory report required")
    if party in ("av", "shared"):
        triggered.append(f"Liability attributed to '{party}' → legal review flagged")

    return {
        "requires_human_review":     requires_human_review,
        "regulatory_report_required": regulatory_report_required,
        "legal_review_flag":          legal_review_flag,
        "rules_triggered":            triggered,
    }


def compute_uncertainty(
    final: dict,
    liability: dict,
    conflict_score: int,
    validation: dict,
    police_text: str,
    vehicle_text: str,
) -> dict:
    """
    Derive an uncertainty score (0–1) from multiple evidence quality signals.
    Returns: {score, level, label, contributors, explanation, forced_unclear}
    """
    combined  = (police_text + " " + vehicle_text).lower()
    party     = liability.get("party", "unclear")
    lib_conf  = liability.get("confidence", 0)
    root_cause = final.get("root_cause", "")

    score = 0.0
    contributors = []  # list of (reason_str, weight_added)

    # ── Source conflict ───────────────────────────────────────────────────────
    if conflict_score == 2:
        score += 0.30
        contributors.append(("Major conflict between police and vehicle reports", 0.30))
    elif conflict_score == 1:
        score += 0.15
        contributors.append(("Minor discrepancies between source reports", 0.15))

    # ── Validation contradictions ─────────────────────────────────────────────
    n_contra = len(validation.get("contradictions", []))
    contra_weight = min(0.40, n_contra * 0.20)
    if contra_weight > 0:
        score += contra_weight
        contributors.append((
            f"{n_contra} logical contradiction(s) detected in outputs",
            contra_weight,
        ))

    # ── Liability confidence ──────────────────────────────────────────────────
    if lib_conf < 0.50:
        score += 0.20
        contributors.append((f"Liability confidence is low ({int(lib_conf*100)}%)", 0.20))
    elif lib_conf < 0.70:
        score += 0.10
        contributors.append((f"Liability confidence is moderate ({int(lib_conf*100)}%)", 0.10))

    # ── Unclear liability party ───────────────────────────────────────────────
    if party == "unclear":
        score += 0.15
        contributors.append(("Liability party could not be determined", 0.15))

    # ── Missing perception evidence ───────────────────────────────────────────
    has_any_perception = any(k in combined for k in [
        "detected", "failed to detect", "sensor", "lidar", "radar", "camera",
        "identified", "missed", "blind spot",
    ])
    if not has_any_perception:
        score += 0.10
        contributors.append(("No sensor/perception evidence in either report", 0.10))

    # ── Missing root cause evidence ───────────────────────────────────────────
    if not root_cause or root_cause == "unknown":
        score += 0.10
        contributors.append(("Root cause could not be determined", 0.10))

    # ── Thin evidence (very short reports) ───────────────────────────────────
    police_words  = len(police_text.split())
    vehicle_words = len(vehicle_text.split())
    if police_words < 30 or vehicle_words < 30:
        score += 0.15
        contributors.append(("One or both reports are very short (< 30 words) — thin evidence base", 0.15))
    elif police_words < 60 or vehicle_words < 60:
        score += 0.07
        contributors.append(("Reports are brief — limited evidence base", 0.07))

    # ── No human / AV fault signals at all ───────────────────────────────────
    has_av_signal = any(k in combined for k in [
        "av", "autonomous", "system", "sensor", "lidar", "radar", "camera",
        "failed to brake", "planning", "perception",
    ])
    has_human_signal = any(k in combined for k in [
        "driver", "pedestrian", "human", "cyclist", "jaywalking", "ran red",
    ])
    if not has_av_signal and not has_human_signal:
        score += 0.10
        contributors.append(("No AV or human fault signals detected in either report", 0.10))

    score = round(min(1.0, score), 2)

    # ── Level classification ──────────────────────────────────────────────────
    if score < 0.30:
        level, label, color = "low",      "Low",      "green"
    elif score < 0.60:
        level, label, color = "moderate", "Moderate", "orange"
    elif score < 0.80:
        level, label, color = "high",     "High",     "red"
    else:
        level, label, color = "critical", "Critical", "darkred"

    # ── Apply effects when score > 0.6 ───────────────────────────────────────
    forced_unclear = score > 0.60
    corrected_liability = copy.deepcopy(liability)
    if forced_unclear:
        corrected_liability["party"] = "unclear"
        corrected_liability["confidence"] = min(
            corrected_liability.get("confidence", 0.35), 0.35
        )
        if "reasoning" in corrected_liability:
            corrected_liability["reasoning"] += (
                f" [Uncertainty override: score {score} > 0.6 — liability forced to 'unclear', "
                f"confidence capped at 35%.]"
            )

    # ── Narrative explanation ─────────────────────────────────────────────────
    if level == "low":
        explanation = (
            "Evidence is sufficient and internally consistent. "
            "The system can make a reliable determination with the available data."
        )
    elif level == "moderate":
        explanation = (
            "Some gaps or discrepancies exist in the evidence. "
            "The determination is made with reduced confidence and secondary review is recommended."
        )
    elif level == "high":
        explanation = (
            "Significant uncertainty exists due to conflicting sources, missing evidence, or logical contradictions. "
            "Liability has been set to 'unclear' and confidence is capped. Manual investigation is required."
        )
    else:
        explanation = (
            "Evidence quality is critically insufficient for automated determination. "
            "Multiple compounding uncertainty factors are present. "
            "This case must be escalated to a qualified human investigator immediately."
        )

    return {
        "score":                score,
        "level":                level,
        "label":                label,
        "color":                color,
        "contributors":         contributors,
        "explanation":          explanation,
        "forced_unclear":       forced_unclear,
        "corrected_liability":  corrected_liability,
    }


def _find_evidence(text: str, keywords: list[str], max_quotes: int = 2) -> list[str]:
    """
    Return up to max_quotes sentences from *text* that contain any of *keywords*.
    Case-insensitive. Splits on sentence-ending punctuation or newlines.
    """
    if not text or not text.strip():
        return []
    import re as _re
    sentences = _re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    seen:  set[str] = set()
    found: list[str] = []
    for kw in keywords:
        kw_lower = kw.lower()
        for raw in sentences:
            sent = raw.strip()
            if not sent:
                continue
            if kw_lower in sent.lower() and sent not in seen:
                found.append(sent)
                seen.add(sent)
                if len(found) >= max_quotes:
                    return found
    return found


def _evidence_for_step(
    police_text: str,
    vehicle_text: str,
    keywords: list[str],
    max_each: int = 2,
) -> list[dict]:
    """
    Build an evidence list for a trace step by searching both source texts.
    Returns [{source, quote}, ...].
    """
    result: list[dict] = []
    for quote in _find_evidence(police_text, keywords, max_each):
        result.append({"source": "Police Report", "quote": quote})
    for quote in _find_evidence(vehicle_text, keywords, max_each):
        result.append({"source": "Vehicle Report", "quote": quote})
    return result


def build_decision_trace(
    final: dict,
    liability: dict,
    police_text: str,
    vehicle_text: str,
    conflict_score: int,
    all_policy_rules: list,
    validation: dict | None = None,
    stack_layers: dict | None = None,
) -> list[dict]:
    """
    Build a step-by-step reasoning chain from observed facts → liability conclusion.
    Each step carries an `evidence` list of {source, quote} dicts drawn directly
    from the police and vehicle-system reports, and a `layer_status` field when
    AV stack layer analysis is available.
    Returns a list of {step, label, detail, icon, evidence, layer_status?} dicts.
    """
    combined  = (police_text + " " + vehicle_text).lower()
    party      = liability.get("party", "unclear")
    root_cause = final.get("root_cause", "unknown")
    risk_level = final.get("risk_level", "low")
    collision  = final.get("collision_type", "unknown")
    conf_pct   = int(liability.get("confidence", 0) * 100)

    trace = []

    # ── Step 1 — Incident Classification ────────────────────────────────────
    collision_kws = [collision, "collision", "impact", "struck", "crash", "accident", "incident"]
    trace.append({
        "step": 1, "icon": "🚗",
        "label": "Incident Classification",
        "detail": f"Collision categorized as **{collision.capitalize()}** based on combined source analysis.",
        "evidence": _evidence_for_step(police_text, vehicle_text, collision_kws),
    })

    # ── Step 2 — Vehicle Operating Mode ─────────────────────────────────────
    av_mode_kws = ["autonomous mode", "self-driving", "autopilot", "driverless", "av was operating",
                   "autonomous vehicle", "fully autonomous", "semi-autonomous"]
    if any(k in combined for k in av_mode_kws):
        mode_note = "Vehicle confirmed operating in **autonomous mode** at time of incident."
    else:
        mode_note = "Vehicle operating mode not explicitly confirmed — assumed autonomous based on context."
    trace.append({
        "step": 2, "icon": "⚙️",
        "label": "Vehicle Operating Mode",
        "detail": mode_note,
        "evidence": _evidence_for_step(police_text, vehicle_text, av_mode_kws),
    })

    # ── Step 3 — Alert / Warning System ─────────────────────────────────────
    no_alert_kws   = ["no warning", "no alert", "gave no warning", "no notification",
                      "did not warn", "failed to alert", "no collision warning"]
    alert_kws      = ["warning issued", "alert triggered", "collision warning",
                      "buzzer", "beep", "alarm", "warning", "alert"]
    no_alert      = any(k in combined for k in no_alert_kws)
    alert_issued  = any(k in combined for k in alert_kws)
    # evidence: search the no-alert phrase first; fall back to alert keywords
    alert_ev_kws  = no_alert_kws if no_alert else alert_kws
    if no_alert:
        alert_detail = "Evidence indicates **no warning or alert was issued** to occupants or external parties before impact."
        alert_icon   = "🔕"
    elif alert_issued:
        alert_detail = "An alert or warning was issued prior to impact, suggesting the system detected the hazard."
        alert_icon   = "🔔"
    else:
        alert_detail = "Alert system status could not be determined from available reports."
        alert_icon   = "❓"
        alert_ev_kws = ["warning", "alert", "notification", "alarm"]
    trace.append({
        "step": 3, "icon": alert_icon,
        "label": "Alert System Check",
        "detail": alert_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, alert_ev_kws),
    })

    # ── Step 4 — Perception Layer ────────────────────────────────────────────
    perception_fail_kws = ["failed to detect", "did not detect", "sensor failure", "missed",
                           "blind spot", "lidar failed", "radar failed", "camera failed",
                           "not detected", "undetected"]
    perception_ok_kws   = ["detected", "lidar detected", "radar detected", "camera detected",
                           "sensor detected", "identified", "saw the", "flagged"]
    if stack_layers:
        perc_status = stack_layers["perception"]["status"]
        perc_ev     = stack_layers["perception"]["evidence"]
    else:
        if any(k in combined for k in perception_fail_kws):
            perc_status = "failure"
        elif any(k in combined for k in perception_ok_kws):
            perc_status = "success"
        else:
            perc_status = "unknown"
        perc_ev = _evidence_for_step(police_text, vehicle_text,
                                     perception_fail_kws if perc_status != "success" else perception_ok_kws)

    _perc_details = {
        "failure":         "Sensor/perception layer **failed to detect** the hazard — a fundamental input failure in the AV stack.",
        "partial_failure": "Perception layer showed **degraded performance** — partial or late detection of the hazard.",
        "success":         "Sensors **successfully detected** the hazard before impact — perception layer functioned correctly.",
        "unknown":         "Perception layer status is **inconclusive** from available evidence.",
    }
    trace.append({
        "step": 4, "icon": "👁️",
        "label": "Perception Layer",
        "detail": _perc_details.get(perc_status, f"Perception status: {perc_status}"),
        "evidence": perc_ev,
        "layer_status": {"layer": "perception", "status": perc_status},
    })

    # ── Step 4b — Prediction Layer (new) ────────────────────────────────────
    pred_fail_kws = ["misjudged", "incorrect trajectory", "failed to predict", "prediction error",
                     "unexpected movement", "did not anticipate", "miscalculated", "speed estimation"]
    pred_ok_kws   = ["correctly predicted", "trajectory assessed", "accurate prediction"]
    if stack_layers:
        pred_status = stack_layers["prediction"]["status"]
        pred_ev     = stack_layers["prediction"]["evidence"]
    else:
        if any(k in combined for k in pred_fail_kws):
            pred_status = "failure"
        elif any(k in combined for k in pred_ok_kws):
            pred_status = "success"
        else:
            pred_status = "unknown"
        pred_ev = _evidence_for_step(police_text, vehicle_text,
                                     pred_fail_kws if pred_status != "success" else pred_ok_kws)

    _pred_details = {
        "failure":         "Prediction layer **failed** — the AV misjudged the trajectory, speed, or intent of an obstacle.",
        "partial_failure": "Prediction layer showed **partial error** — trajectory or speed estimation was inaccurate.",
        "success":         "Prediction layer **succeeded** — trajectory and intent were correctly assessed.",
        "unknown":         "Prediction layer status is **inconclusive** — no clear evidence of success or failure.",
    }
    trace.append({
        "step": 5, "icon": "🔮",
        "label": "Prediction Layer",
        "detail": _pred_details.get(pred_status, f"Prediction status: {pred_status}"),
        "evidence": pred_ev,
        "layer_status": {"layer": "prediction", "status": pred_status},
    })

    # ── Step 5b — Planning & Control Response ───────────────────────────────
    resp_fail_kws = ["failed to brake", "did not brake", "failed to stop", "no response",
                     "failed to respond", "latency", "delayed", "insufficient braking",
                     "planning failure", "did not respond", "did not yield", "failed to yield"]
    resp_ok_kws   = ["braked", "brake applied", "emergency brake activated",
                     "decelerated", "responded", "evasive action", "yielded"]
    ctrl_partial_kws = ["insufficient braking", "delayed", "latency", "too late", "attempted to brake"]

    if stack_layers:
        plan_status = stack_layers["planning"]["status"]
        ctrl_status = stack_layers["control"]["status"]
        plan_ev = stack_layers["planning"]["evidence"]
        ctrl_ev = stack_layers["control"]["evidence"]
    else:
        if any(k in combined for k in resp_fail_kws):
            plan_status = "failure"
        elif any(k in combined for k in resp_ok_kws):
            plan_status = "success"
        else:
            plan_status = "unknown"
        if any(k in combined for k in ctrl_partial_kws):
            ctrl_status = "partial_failure"
        elif any(k in combined for k in ["control failure", "brake failure", "actuator failure"]):
            ctrl_status = "failure"
        elif any(k in combined for k in resp_ok_kws):
            ctrl_status = "success"
        else:
            ctrl_status = "unknown"
        plan_ev = _evidence_for_step(police_text, vehicle_text,
                                     resp_fail_kws if plan_status != "success" else resp_ok_kws)
        ctrl_ev = _evidence_for_step(police_text, vehicle_text, ctrl_partial_kws)

    _plan_details = {
        "failure":         "Planning module **failed to select a safe maneuver** — committed to an incorrect path or failed to yield.",
        "partial_failure": "Planning module showed **degraded decision quality** — response was inadequate given available inputs.",
        "success":         "Planning module **selected a correct response** — maneuver choice was appropriate.",
        "unknown":         "Planning layer status is **inconclusive** from available evidence.",
    }
    _ctrl_details = {
        "failure":         "Control/actuation layer **failed to execute** the commanded response — physical actuation deficiency.",
        "partial_failure": "Control layer executed a **partial response** — braking or steering was too late or insufficient.",
        "success":         "Control layer **executed correctly** — commanded action was fully realized.",
        "unknown":         "Control layer status is **inconclusive** from available evidence.",
    }
    trace.append({
        "step": 6, "icon": "🧠",
        "label": "Planning Layer",
        "detail": _plan_details.get(plan_status, f"Planning status: {plan_status}"),
        "evidence": plan_ev,
        "layer_status": {"layer": "planning", "status": plan_status},
    })
    trace.append({
        "step": 7, "icon": "🔧",
        "label": "Control / Actuation Layer",
        "detail": _ctrl_details.get(ctrl_status, f"Control status: {ctrl_status}"),
        "evidence": ctrl_ev,
        "layer_status": {"layer": "control", "status": ctrl_status},
    })

    # ── Step 6c — Root Cause Determination (now stack-derived) ───────────────
    if stack_layers:
        rc_derived = stack_layers.get("derived_root_cause", root_cause)
        failed_l   = stack_layers.get("failed_layers", [])
        partial_l  = stack_layers.get("partial_layers", [])
        layer_names = {
            "perception": "Perception", "prediction": "Prediction",
            "planning": "Planning", "control": "Control/Actuation",
            "environment": "Environment", "human_behavior": "Human Behavior",
        }
        if failed_l or partial_l:
            failure_str = ", ".join(layer_names.get(l, l) for l in (failed_l + partial_l))
            rc_detail_txt = (
                f"Root cause derived from failed/degraded layers: **{failure_str}**. "
                f"Stack-derived root cause: **{ROOT_CAUSE_LABELS.get(rc_derived, rc_derived)}**."
            )
        else:
            rc_detail_txt = f"No explicit AV layer failures detected. Root cause classified as **{ROOT_CAUSE_LABELS.get(rc_derived, rc_derived)}** from AI analysis."
        rc_ev_kws = [l.replace("_", " ") for l in (failed_l + partial_l)] or [root_cause]
    else:
        rc_derived = root_cause
        rc_kw_map = {
            "perception":          ["sensor", "lidar", "radar", "camera", "detect", "missed"],
            "planning":            ["planning", "brake", "decelerate", "decision", "latency"],
            "planning/prediction": ["trajectory", "predicted", "misjudged", "planning"],
            "human":               ["driver", "pedestrian", "cyclist", "jaywalking"],
            "environment":         ["rain", "fog", "visibility", "glare", "ice", "snow"],
        }
        rc_detail_txt = {
            "perception":          "Root cause: **perception failure** — system did not adequately sense the environment.",
            "planning":            "Root cause: **planning failure** — system sensed the hazard but chose an inadequate action.",
            "planning/prediction": "Root cause: **planning/prediction failure** — AV misjudged the situation and committed to an unsafe maneuver.",
            "human":               "Root cause: **human behaviour** — driver or third-party actions directly caused the incident.",
            "environment":         "Root cause: **environmental factors** — conditions contributed beyond system design limits.",
        }.get(root_cause, f"Root cause classified as **{root_cause}**.")
        rc_ev_kws = rc_kw_map.get(root_cause, [root_cause])

    trace.append({
        "step": 8, "icon": "🔍",
        "label": "Root Cause Determination",
        "detail": rc_detail_txt,
        "evidence": _evidence_for_step(police_text, vehicle_text, rc_ev_kws),
    })

    # ── Step 9 — Risk Level Assessment ──────────────────────────────────────
    risk_kws = {
        "high":   ["fatal", "killed", "serious injury", "pedestrian", "severe", "critical",
                   "hospitalized", "life-threatening"],
        "medium": ["injury", "injured", "moderate", "pedestrian", "minor collision", "harm"],
        "low":    ["no injury", "minor damage", "property damage", "low speed", "slow"],
    }.get(risk_level, ["risk", "severity", "harm", "damage"])
    risk_detail = {
        "high":   "Risk assessed as **HIGH** — severity of outcome and/or involvement of vulnerable road users demands urgent action.",
        "medium": "Risk assessed as **MEDIUM** — incident involves moderate harm potential or pedestrian proximity.",
        "low":    "Risk assessed as **LOW** — limited harm observed; standard investigative procedures apply.",
    }.get(risk_level, f"Risk level: **{risk_level}**.")
    trace.append({
        "step": 9, "icon": "⚠️",
        "label": "Risk Level Assessment",
        "detail": risk_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, risk_kws),
    })

    # ── Step 10 — Policy Rule Overrides ──────────────────────────────────────
    policy_ev_kws = ["pedestrian", "drag", "run over", "secondary impact", "hazard detected",
                     "no response", "speed", "alcohol"]
    if all_policy_rules:
        rules_str = "; ".join(all_policy_rules[:3])
        policy_detail = f"The following policy rules modified the raw AI output: {rules_str}"
    else:
        policy_detail = "No policy overrides were triggered — raw AI output accepted as-is."
        policy_ev_kws = []
    trace.append({
        "step": 10, "icon": "📏",
        "label": "Policy Rule Overrides",
        "detail": policy_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, policy_ev_kws) if policy_ev_kws else [],
    })

    # ── Step 11 — Source Conflict Assessment ─────────────────────────────────
    conflict_detail = {
        0: "Sources **fully agree** — no conflict detected. High confidence in merged output.",
        1: "Sources show **minor discrepancies** — confidence reduced by 10%. Human review recommended.",
        2: "Sources show **major conflict** — confidence significantly reduced. Automated decision withheld.",
    }.get(conflict_score, "")
    conflict_ev_kws = ["speed", "fault", "braked", "warning", "detected", "impact", "cause"]
    trace.append({
        "step": 11, "icon": "⚖️",
        "label": "Source Conflict Assessment",
        "detail": conflict_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, conflict_ev_kws) if conflict_score > 0 else [],
    })

    # ── Step 12 — Liability Rules Matched ────────────────────────────────────
    rules_fired = liability.get("rules_fired", [])
    rule_ev_kws: list[str] = []
    for r in rules_fired:
        rule_ev_kws += r.lower().split()
    rule_ev_kws = [w for w in rule_ev_kws if len(w) > 4]
    if rules_fired:
        fired_str = "; ".join(rules_fired)
        rule_detail = f"Triggered: {fired_str}"
    else:
        rule_detail = "No specific liability rules matched — defaulting to unclear."
    trace.append({
        "step": 12, "icon": "📐",
        "label": "Liability Rules Matched",
        "detail": rule_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, rule_ev_kws) if rule_ev_kws else [],
    })

    # ── Step 13 — Consistency Validation ─────────────────────────────────────
    if validation:
        if validation["is_consistent"]:
            val_icon   = "✅"
            val_detail = (
                "All intermediate outputs are **logically consistent** — root cause, "
                "liability party, and detected signals are fully aligned. No corrections needed."
            )
            val_ev_kws: list[str] = []
        else:
            corrections_str = " | ".join(validation["resolution_notes"]) if validation["resolution_notes"] else "None"
            val_detail = (
                f"**{len(validation['contradictions'])} contradiction(s) detected.** "
                f"Automatic corrections applied: {corrections_str}. "
                f"Confidence adjusted accordingly."
            )
            val_icon = "⚠️" if validation["severity"] == "adjusted" else "🔴"
            val_ev_kws = ["confidence", "liability", "root cause", "risk", "perception",
                          "planning", "human", "unclear"]
        trace.append({
            "step": 13, "icon": val_icon,
            "label": "Consistency Validation",
            "detail": val_detail,
            "evidence": _evidence_for_step(police_text, vehicle_text, val_ev_kws),
        })
    else:
        trace.append({
            "step": 13, "icon": "✅",
            "label": "Consistency Validation",
            "detail": "Consistency check not performed.",
            "evidence": [],
        })

    # ── Step 14 — Liability Conclusion ────────────────────────────────────────
    party_labels = {
        "av":     "Autonomous System",
        "human":  "Human Driver",
        "shared": "Shared Responsibility",
        "unclear": "Unclear — Requires Investigation",
    }
    liability_ev_kws = {
        "av":      ["av", "autonomous", "system", "sensor", "failed to", "perception", "planning"],
        "human":   ["driver", "pedestrian", "cyclist", "fault", "negligence", "human"],
        "shared":  ["shared", "both", "contributed", "partial", "partially"],
        "unclear": ["unclear", "undetermined", "conflicting", "insufficient", "could not"],
    }.get(party, ["liability", "fault", "cause"])
    trace.append({
        "step": 14, "icon": "🎯",
        "label": "Liability Conclusion",
        "detail": (
            f"**{party_labels.get(party, party)}** attributed with **{conf_pct}% confidence**. "
            + ("⚠️ High uncertainty — external review required." if conf_pct < 50 else
               "Further review recommended." if conf_pct < 70 else
               "Confidence sufficient for preliminary determination.")
        ),
        "evidence": _evidence_for_step(police_text, vehicle_text, liability_ev_kws),
    })

    return trace


def build_causal_chain(
    final: dict,
    police_text: str,
    vehicle_text: str,
    stack_layers: dict | None = None,
) -> list[dict]:
    """
    Build a failure-sequence causal chain. When stack_layers is available the chain
    reflects explicit layer statuses; otherwise falls back to keyword signals.
    Returns list of {stage, description, active, terminal, icon, layer?} dicts.
    """
    combined   = (police_text + " " + vehicle_text).lower()
    root_cause = final.get("root_cause", "unknown")
    risk_level = final.get("risk_level", "low")

    # ── Resolve layer statuses from analysis or fall back to keyword detection ──
    def _layer_status(layer: str, fail_kws: list[str], ok_kws: list[str]) -> str:
        if stack_layers and layer in stack_layers:
            return stack_layers[layer]["status"]
        if any(k in combined for k in fail_kws):
            return "failure"
        if any(k in combined for k in ok_kws):
            return "success"
        return "unknown"

    env_status   = _layer_status("environment",
        ["fog", "rain", "wet road", "low visibility", "glare", "ice", "snow",
         "poor lighting", "dark", "road debris", "occlusion"],
        ["clear", "dry road", "good visibility"],
    )
    human_status = _layer_status("human_behavior",
        ["driver error", "human error", "jaywalking", "darted", "ran red", "speeding",
         "intoxicated", "wrong lane", "unexpected"],
        [],
    )
    perc_status  = _layer_status("perception",
        ["failed to detect", "did not detect", "sensor failure", "missed",
         "blind spot", "lidar failed", "radar failed"],
        ["detected", "sensor detected", "identified", "flagged"],
    )
    pred_status  = _layer_status("prediction",
        ["misjudged", "trajectory error", "failed to predict", "prediction error",
         "did not anticipate", "miscalculated"],
        ["correctly predicted", "trajectory assessed"],
    )
    plan_status  = _layer_status("planning",
        ["failed to brake", "did not brake", "failed to stop", "planning failure",
         "no response", "did not yield", "failed to yield"],
        ["yielded", "safe maneuver", "correctly planned"],
    )
    ctrl_status  = _layer_status("control",
        ["insufficient braking", "control failure", "actuator failure", "brake failure",
         "steering failed", "latency", "too late"],
        ["braked in time", "successfully stopped"],
    )

    def _is_active(s: str) -> bool:
        return s in ("failure", "partial_failure")

    rc = stack_layers.get("derived_root_cause", root_cause) if stack_layers else root_cause

    stages = []

    # Stage 0 — Environment (precondition)
    if _is_active(env_status):
        stages.append({
            "stage": "Environmental Condition",
            "description": "Adverse environmental conditions (weather, lighting, road surface) present — may have reduced AV sensor effectiveness.",
            "active": True, "terminal": False, "icon": "🌧️", "layer": "environment",
            "layer_status": env_status,
        })
    else:
        stages.append({
            "stage": "Environmental Condition",
            "description": "No significant environmental factors identified — nominal operating conditions assumed.",
            "active": False, "terminal": False, "icon": "🌤️", "layer": "environment",
            "layer_status": env_status,
        })

    # Stage 1 — Human / Third-Party Behavior
    if human_status == "failure":
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "A driver, pedestrian, or third party made an erroneous action that directly initiated or caused the incident.",
            "active": True, "terminal": rc == "human", "icon": "🧑", "layer": "human_behavior",
            "layer_status": human_status,
        })
    elif _is_active(human_status):
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "Unpredictable or unexpected human behavior contributed to incident conditions — assessed as a contributing, non-primary factor.",
            "active": True, "terminal": False, "icon": "🧑", "layer": "human_behavior",
            "layer_status": human_status,
        })
    else:
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "No significant human causal action identified from available reports.",
            "active": False, "terminal": False, "icon": "🧑", "layer": "human_behavior",
            "layer_status": human_status,
        })

    # Stage 2 — Perception
    if perc_status == "failure":
        stages.append({
            "stage": "Perception Failure",
            "description": "AV sensor stack failed to detect or correctly classify the hazard — system was effectively 'blind' to the threat.",
            "active": True, "terminal": rc == "perception", "icon": "👁️", "layer": "perception",
            "layer_status": perc_status,
        })
    elif perc_status == "partial_failure":
        stages.append({
            "stage": "Perception (Degraded)",
            "description": "Sensors detected the hazard late or with insufficient confidence — partial failure that degraded downstream decisions.",
            "active": True, "terminal": False, "icon": "👁️", "layer": "perception",
            "layer_status": perc_status,
        })
    elif perc_status == "success":
        stages.append({
            "stage": "Perception (Succeeded)",
            "description": "Sensors correctly detected the hazard — failure occurred downstream in prediction, planning, or control.",
            "active": False, "terminal": False, "icon": "👁️", "layer": "perception",
            "layer_status": perc_status,
        })
    else:
        stages.append({
            "stage": "Perception (Unknown)",
            "description": "Insufficient data to confirm whether the perception layer functioned correctly.",
            "active": True, "terminal": False, "icon": "👁️", "layer": "perception",
            "layer_status": perc_status,
        })

    # Stage 3 — Prediction (new explicit stage)
    if pred_status == "failure":
        stages.append({
            "stage": "Prediction Error",
            "description": "AV prediction module misjudged trajectory, speed, or intent of an obstacle — error propagated to unsafe planning decision.",
            "active": True, "terminal": rc in ("planning/prediction",) and not _is_active(plan_status),
            "icon": "🔮", "layer": "prediction", "layer_status": pred_status,
        })
    elif pred_status == "partial_failure":
        stages.append({
            "stage": "Prediction (Partial Error)",
            "description": "Trajectory or speed estimation was inaccurate — contributed to suboptimal planning response.",
            "active": True, "terminal": False, "icon": "🔮", "layer": "prediction",
            "layer_status": pred_status,
        })
    elif pred_status == "success":
        stages.append({
            "stage": "Prediction (Succeeded)",
            "description": "Trajectory and intent were correctly predicted — planning module received accurate inputs.",
            "active": False, "terminal": False, "icon": "🔮", "layer": "prediction",
            "layer_status": pred_status,
        })
    else:
        stages.append({
            "stage": "Prediction (Unknown)",
            "description": "Insufficient data to determine whether prediction layer functioned correctly.",
            "active": True, "terminal": False, "icon": "🔮", "layer": "prediction",
            "layer_status": pred_status,
        })

    # Stage 4 — Planning
    if _is_active(plan_status):
        stages.append({
            "stage": "Planning / Decision Failure",
            "description": (
                "Planning module received a corrupted prediction input and committed to an unsafe maneuver."
                if _is_active(pred_status) else
                "Planning module selected an inadequate response despite receiving valid sensor/prediction data — incorrect path, failed to yield, or insufficient deceleration."
            ),
            "active": True, "terminal": rc in ("planning", "planning/prediction"), "icon": "🧠",
            "layer": "planning", "layer_status": plan_status,
        })
    else:
        stages.append({
            "stage": "Planning / Decision",
            "description": "Planning layer not identified as a primary failure point — selected response was appropriate.",
            "active": False, "terminal": False, "icon": "🧠", "layer": "planning",
            "layer_status": plan_status,
        })

    # Stage 5 — Control / Actuation
    if ctrl_status == "failure":
        stages.append({
            "stage": "Control / Actuation Failure",
            "description": "Control or actuation layer failed to physically execute the commanded response — braking/steering commands were not realized.",
            "active": True, "terminal": rc == "control", "icon": "🔧", "layer": "control",
            "layer_status": ctrl_status,
        })
    elif ctrl_status == "partial_failure":
        stages.append({
            "stage": "Control / Actuation (Partial)",
            "description": "Response was executed but too late or with insufficient force — action was initiated but could not prevent the collision.",
            "active": True, "terminal": False, "icon": "🔧", "layer": "control",
            "layer_status": ctrl_status,
        })
    else:
        stages.append({
            "stage": "Control / Actuation",
            "description": "No specific control/actuation failure identified from available evidence.",
            "active": False, "terminal": False, "icon": "🔧", "layer": "control",
            "layer_status": ctrl_status,
        })

    # Stage 6 — Collision (terminal)
    severity_note = {
        "high":   "High-severity impact — injuries, fatalities, or significant property damage reported.",
        "medium": "Medium-severity impact — notable damage or minor injuries.",
        "low":    "Low-severity impact — minor contact or property damage only.",
    }.get(risk_level, "Impact occurred.")
    stages.append({
        "stage": "Collision",
        "description": severity_note,
        "active": True, "terminal": True, "icon": "💥", "layer": None,
        "layer_status": None,
    })

    return stages


def generate_report_draft(
    client: openai.OpenAI,
    police_text: str,
    vehicle_text: str,
    final: dict,
    liability: dict,
    workflow: dict,
) -> str:
    """Ask OpenAI to produce a structured incident report draft."""
    party_label = LIABILITY_PARTIES.get(liability["party"], "Unclear")
    lib_conf_pct = int(liability["confidence"] * 100)
    flags = []
    if workflow["requires_human_review"]:
        flags.append("Human review required")
    if workflow["regulatory_report_required"]:
        flags.append("Regulatory report required")
    if workflow["legal_review_flag"]:
        flags.append("Legal review flagged")
    flags_str = "; ".join(flags) if flags else "None"

    prompt = f"""You are a professional AV safety investigator writing a formal incident report.
Based on the following investigation data, write a structured incident report draft.

--- POLICE REPORT ---
{police_text}

--- VEHICLE SYSTEM REPORT ---
{vehicle_text}

--- ANALYSIS RESULTS ---
Collision Type: {final.get('collision_type', 'Unknown')}
Risk Level: {final.get('risk_level', 'Unknown')}
Root Cause: {final.get('root_cause', 'Unknown')}
AI Reasoning: {final.get('reasoning', '')}
Liability Party: {party_label}
Liability Confidence: {lib_conf_pct}%
Liability Reasoning: {liability.get('reasoning', '')}
Compliance Flags: {flags_str}

Write the report with these exact sections:
1. INCIDENT SUMMARY (2-3 sentences)
2. KEY FACTS (bullet list)
3. ROOT CAUSE ANALYSIS (1-2 sentences)
4. LIABILITY ASSESSMENT (2-3 sentences including confidence level)
5. COMPLIANCE & NEXT STEPS (bullet list based on flags)
6. INVESTIGATOR NOTE (one sentence on whether further review is required)

Use professional, neutral language appropriate for legal and insurance review."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


def compute_insights(incidents: list) -> dict:
    n = len(incidents)
    if n == 0:
        return {}
    party_counts = Counter(r["party"] for r in incidents)
    root_counts  = Counter(r["root_cause"] for r in incidents)
    risk_counts  = Counter(r["risk_level"] for r in incidents)
    conflict_counts = Counter(r["conflict_score"] for r in incidents)
    avg_conf = sum(r["liability_confidence"] for r in incidents) / n
    return {
        "total": n,
        "party_counts": dict(party_counts),
        "root_counts": dict(root_counts),
        "risk_counts": dict(risk_counts),
        "conflict_counts": dict(conflict_counts),
        "avg_liability_confidence": round(avg_conf * 100),
        "top_root_cause": root_counts.most_common(1)[0][0] if root_counts else "—",
        "top_risk": risk_counts.most_common(1)[0][0] if risk_counts else "—",
    }


def risk_badge(risk: str) -> str:
    return {"low": "🟢 Low", "medium": "🟡 Medium", "high": "🔴 High"}.get(risk.lower(), f"⚪ {risk}")


def pct(count, total):
    return f"{round(count / total * 100)}%" if total else "—"


def bar(count, total, color="blue"):
    filled = round((count / total) * 20) if total else 0
    return "█" * filled + "░" * (20 - filled)


# ── HEADER ─────────────────────────────────────────────────────────────────────
st.title("🚔 AV Incident Investigation System")
st.caption("Multi-source analysis · Policy rule enforcement · Conflict detection · Liability assessment · Aggregate insights")

# ── INSIGHTS PANEL (sidebar) ───────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Incident Insights")
    incidents = st.session_state.incidents
    insights = compute_insights(incidents)

    if not incidents:
        st.info("No incidents analyzed yet. Run an investigation to populate insights.")
    else:
        n = insights["total"]
        st.metric("Total Incidents Analyzed", n)
        st.metric("Avg Liability Confidence", f"{insights['avg_liability_confidence']}%")

        st.divider()
        st.markdown("**Liability Attribution**")
        party_labels = {"av": "AV System", "human": "Human", "shared": "Shared", "unclear": "Unclear"}
        for party, label in party_labels.items():
            count = insights["party_counts"].get(party, 0)
            icon = PARTY_COLORS.get(party, "⚪")
            st.markdown(
                f"{icon} **{label}** — {count} ({pct(count, n)})  \n"
                f"`{bar(count, n)}`"
            )

        st.divider()
        st.markdown("**Root Cause Breakdown**")
        for rc, label in ROOT_CAUSE_LABELS.items():
            count = insights["root_counts"].get(rc, 0)
            st.markdown(f"- **{label}**: {count} ({pct(count, n)})")

        st.divider()
        st.markdown("**Risk Level Distribution**")
        for rl, icon in [("high", "🔴"), ("medium", "🟡"), ("low", "🟢")]:
            count = insights["risk_counts"].get(rl, 0)
            st.markdown(f"{icon} **{rl.capitalize()}**: {count} ({pct(count, n)})")

        st.divider()
        st.markdown("**Conflict Score Distribution**")
        for cs, label in [(0, "No conflict"), (1, "Minor"), (2, "Major")]:
            count = insights["conflict_counts"].get(cs, 0)
            st.markdown(f"- Score {cs} ({label}): {count} ({pct(count, n)})")

        st.divider()
        st.markdown(f"**Most Common Root Cause:** {ROOT_CAUSE_LABELS.get(insights['top_root_cause'], insights['top_root_cause']).capitalize()}")
        st.markdown(f"**Most Common Risk Level:** {insights['top_risk'].capitalize() if insights['top_risk'] != '—' else '—'}")

        if st.button("🗑 Clear All Incidents", use_container_width=True):
            st.session_state.incidents = []
            st.rerun()

        st.divider()
        st.markdown("**Case Log**")
        for i, rec in enumerate(reversed(incidents), 1):
            ts = rec.get("timestamp", "")
            party = rec.get("party", "unclear")
            icon = PARTY_COLORS.get(party, "⚪")
            st.markdown(f"`#{n-i+1}` {icon} {party_labels.get(party,'?')} · {ts}")


# ── INPUT SECTION ──────────────────────────────────────────────────────────────
st.subheader("📋 Incident Reports")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**🗂 Police Report**")
    police_text = st.text_area(
        "police_report", label_visibility="collapsed",
        placeholder=(
            "e.g. Officers arrived at the scene at 14:32. The AV struck a pedestrian "
            "in the crosswalk. Driver reported the system gave no warning before impact. "
            "Road conditions were dry and visibility was clear."
        ),
        height=200, key="police",
    )

with col_right:
    st.markdown("**🖥 Vehicle System Report**")
    vehicle_text = st.text_area(
        "vehicle_report", label_visibility="collapsed",
        placeholder=(
            "e.g. System log shows lidar detected obstruction at 2.1s before impact. "
            "Emergency braking was triggered but deceleration was insufficient. "
            "Sensor fusion pipeline flagged a latency spike of 340ms prior to event."
        ),
        height=200, key="vehicle",
    )

can_run = bool(police_text.strip()) and bool(vehicle_text.strip())
if not can_run:
    st.caption("Fill in both reports to run the analysis.")

if st.button("🔍 Run Investigation", type="primary", disabled=not can_run):
    client = openai.OpenAI(api_key=api_key)

    with st.spinner("Analyzing police report..."):
        try:
            police_raw = analyze(client, police_text)
        except Exception as e:
            st.error(f"Failed to analyze police report: {e}")
            st.stop()

    with st.spinner("Analyzing vehicle system report..."):
        try:
            vehicle_raw = analyze(client, vehicle_text)
        except Exception as e:
            st.error(f"Failed to analyze vehicle report: {e}")
            st.stop()

    police_adj, police_rules = apply_policy_rules(police_raw, police_text)
    vehicle_adj, vehicle_rules = apply_policy_rules(vehicle_raw, vehicle_text)
    conflict_score, conflicts = compute_conflict(police_adj, vehicle_adj)
    final = merge_results(police_adj, vehicle_adj, conflict_score)
    final, final_rules = apply_policy_rules(final, police_text + " " + vehicle_text)
    # ── AV Stack Layer Analysis (runs before liability so it can influence it) ─
    stack_layers = analyze_av_stack_layers(final, police_text, vehicle_text)
    # Override root cause in final with the stack-derived determination
    if stack_layers.get("derived_root_cause") and stack_layers["derived_root_cause"] != "unknown":
        final["root_cause"] = stack_layers["derived_root_cause"]
    liability   = compute_liability(final, police_text, vehicle_text, conflict_score, stack_layers)
    validation  = validate_and_correct(final, liability, police_text, vehicle_text)
    final       = validation["corrected_final"]
    liability   = validation["corrected_liability"]
    uncertainty = compute_uncertainty(final, liability, conflict_score, validation, police_text, vehicle_text)
    liability   = uncertainty["corrected_liability"]
    workflow    = compute_workflow_decisions(final, liability, conflict_score)
    all_policy_rules = list(dict.fromkeys(
        apply_policy_rules(police_raw, police_text)[1]
        + apply_policy_rules(vehicle_raw, vehicle_text)[1]
        + apply_policy_rules(final, police_text + " " + vehicle_text)[1]
    ))
    decision_trace = build_decision_trace(
        final, liability, police_text, vehicle_text, conflict_score,
        all_policy_rules, validation, stack_layers,
    )
    causal_chain = build_causal_chain(final, police_text, vehicle_text, stack_layers)

    with st.spinner("Generating incident report draft..."):
        try:
            report_text = generate_report_draft(
                client, police_text, vehicle_text, final, liability, workflow
            )
        except Exception as e:
            report_text = f"Report generation failed: {e}"

    # ── STORE ALL RESULTS IN SESSION STATE ───────────────────────────────────
    st.session_state.incidents.append({
        "party":                liability["party"],
        "root_cause":           final.get("root_cause", "unclear"),
        "risk_level":           final.get("risk_level", "low"),
        "conflict_score":       conflict_score,
        "liability_confidence": liability["confidence"],
        "timestamp":            datetime.now().strftime("%H:%M:%S"),
    })
    st.session_state.last_result = {
        "police_raw":      police_raw,
        "vehicle_raw":     vehicle_raw,
        "police_adj":      police_adj,
        "vehicle_adj":     vehicle_adj,
        "police_rules":    police_rules,
        "vehicle_rules":   vehicle_rules,
        "final_rules":     final_rules,
        "conflict_score":  conflict_score,
        "conflicts":       conflicts,
        "final":           final,
        "liability":       liability,
        "workflow":        workflow,
        "report_text":     report_text,
        "decision_trace":  decision_trace,
        "causal_chain":    causal_chain,
        "validation":      validation,
        "uncertainty":     uncertainty,
        "stack_layers":    stack_layers,
    }

# ── RESULTS (rendered from session state — persists across reruns) ──────────
if "last_result" in st.session_state:
    r = st.session_state.last_result
    police_raw    = r["police_raw"]
    vehicle_raw   = r["vehicle_raw"]
    police_adj    = r["police_adj"]
    vehicle_adj   = r["vehicle_adj"]
    police_rules  = r["police_rules"]
    vehicle_rules = r["vehicle_rules"]
    final_rules   = r["final_rules"]
    conflict_score = r["conflict_score"]
    conflicts     = r["conflicts"]
    final         = r["final"]
    liability      = r["liability"]
    workflow       = r["workflow"]
    report_text    = r["report_text"]
    decision_trace = r["decision_trace"]
    causal_chain   = r["causal_chain"]
    validation     = r["validation"]
    uncertainty    = r["uncertainty"]
    stack_layers   = r.get("stack_layers")

    FIELDS = ["collision_type", "risk_level", "root_cause", "confidence"]
    LABELS = {
        "collision_type": "Collision Type", "risk_level": "Risk Level",
        "root_cause": "Root Cause", "confidence": "Confidence"
    }
    conflict_fields = {c[1] for c in conflicts}

    # ── SOURCE COMPARISON ────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔎 Source Comparison")

    header_cols = st.columns([2, 3, 3, 1])
    header_cols[0].markdown("**Field**")
    header_cols[1].markdown("**🗂 Police Report**")
    header_cols[2].markdown("**🖥 Vehicle Report**")
    header_cols[3].markdown("**Status**")

    for field in FIELDS:
        v1, v2 = police_adj.get(field, "—"), vehicle_adj.get(field, "—")
        if field == "risk_level":
            d1, d2 = risk_badge(str(v1)), risk_badge(str(v2))
        elif field == "confidence":
            d1, d2 = f"{int(float(v1)*100)}%", f"{int(float(v2)*100)}%"
        else:
            d1, d2 = str(v1).capitalize(), str(v2).capitalize()
        severity = next((c[0] for c in conflicts if c[1] == field), None)
        status = ("🔴 Major" if severity == "major" else "🟡 Minor") if field in conflict_fields else "✅ Match"
        row = st.columns([2, 3, 3, 1])
        row[0].markdown(f"**{LABELS[field]}**")
        row[1].markdown(d1)
        row[2].markdown(d2)
        row[3].markdown(status)

    # ── CONFLICT SCORE ───────────────────────────────────────────────────────
    st.divider()
    score_label = {0: "✅ No Conflict", 1: "🟡 Minor Differences", 2: "🔴 Major Conflict"}
    st.subheader(f"Conflict Score: {conflict_score}/2 — {score_label[conflict_score]}")
    if conflicts:
        for severity, field, v1, v2 in conflicts:
            st.markdown(f"{'🔴' if severity == 'major' else '🟡'} **{LABELS.get(field, field)}**: `{v1}` vs `{v2}`")

    all_rules = list(dict.fromkeys(police_rules + vehicle_rules + final_rules))
    if all_rules:
        with st.expander("⚡ Policy Rule Overrides Applied", expanded=True):
            for rule in all_rules:
                st.warning(rule, icon=None)

    # ── FINAL DECISION ───────────────────────────────────────────────────────
    st.divider()
    if conflict_score == 2:
        st.error("🚨 **REQUIRES HUMAN REVIEW** — Major conflict between sources. Automated decision withheld.")
    elif conflict_score == 1:
        st.warning("⚠️ Minor discrepancies detected. Confidence reduced. Recommend secondary review.")
    else:
        st.success("✅ Sources consistent. Final decision issued automatically.")

    st.subheader("📌 Final Decision")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collision Type", final.get("collision_type", "—").capitalize())
    c2.metric("Risk Level", risk_badge(final.get("risk_level", "—")))
    c3.metric("Root Cause", final.get("root_cause", "—").capitalize())
    conf_pct = int(final.get("confidence", 0) * 100)
    c4.metric(
        "Confidence", f"{conf_pct}%",
        delta=f"-{int({1:10,2:20}.get(conflict_score,0))}% conflict penalty" if conflict_score > 0 else None,
        delta_color="inverse",
    )
    st.info(final.get("reasoning", ""))

    # ── AV SYSTEM FAILURE BREAKDOWN ──────────────────────────────────────────
    st.divider()
    st.subheader("🔬 AV System Failure Breakdown")

    if stack_layers:
        _derived_rc = stack_layers.get("derived_root_cause", final.get("root_cause", "unknown"))
        _failed_l   = stack_layers.get("failed_layers", [])
        _partial_l  = stack_layers.get("partial_layers", [])

        # ── Summary bar of all 6 layers ────────────────────────────────────
        layer_cols = st.columns(6)
        for col, layer in zip(layer_cols, LAYER_ORDER):
            ldata  = stack_layers.get(layer, {})
            status = ldata.get("status", "unknown")
            s_icon, s_label, s_fg, s_bg = STATUS_DISPLAY.get(status, ("❓", "Unknown", "#555", "#f5f5f5"))
            l_icon, l_name = LAYER_DISPLAY.get(layer, ("📦", layer.replace("_", " ").title()))
            col.markdown(
                f"<div style='background:{s_bg};border:1px solid {s_fg};border-radius:8px;"
                f"padding:10px 6px;text-align:center'>"
                f"<div style='font-size:1.4rem'>{l_icon}</div>"
                f"<div style='font-size:0.72rem;font-weight:700;color:#333;margin:3px 0 1px'>{l_name}</div>"
                f"<div style='font-size:0.95rem'>{s_icon}</div>"
                f"<div style='font-size:0.65rem;color:{s_fg};font-weight:600'>{s_label}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # ── Derived root cause banner ───────────────────────────────────────
        st.markdown("")
        rc_display = ROOT_CAUSE_LABELS.get(_derived_rc, _derived_rc.replace("_", " ").title())
        if _failed_l or _partial_l:
            failed_names  = [LAYER_DISPLAY.get(l, (None, l))[1] for l in _failed_l]
            partial_names = [LAYER_DISPLAY.get(l, (None, l))[1] for l in _partial_l]
            rc_msg_parts  = []
            if failed_names:
                rc_msg_parts.append(f"❌ Failed: **{', '.join(failed_names)}**")
            if partial_names:
                rc_msg_parts.append(f"⚠️ Degraded: **{', '.join(partial_names)}**")
            st.warning(
                f"🔍 **Stack-Derived Root Cause: {rc_display}**\n\n"
                + "  |  ".join(rc_msg_parts)
            )
        else:
            st.info(
                f"🔍 **Stack-Derived Root Cause: {rc_display}** "
                f"— No explicit AV layer failures detected from keyword analysis."
            )

        # ── Per-layer detail expanders ──────────────────────────────────────
        layer_failed_any = bool(_failed_l or _partial_l)
        with st.expander("📋 Layer-by-Layer Evidence Detail", expanded=layer_failed_any):
            for layer in LAYER_ORDER:
                ldata   = stack_layers.get(layer, {})
                status  = ldata.get("status", "unknown")
                reasons = ldata.get("reasons", [])
                ev_list = ldata.get("evidence", [])
                s_icon, s_label, s_fg, s_bg = STATUS_DISPLAY.get(status, ("❓", "Unknown", "#555", "#f5f5f5"))
                l_icon, l_name = LAYER_DISPLAY.get(layer, ("📦", layer.replace("_", " ").title()))

                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;margin:8px 0 4px'>"
                    f"<span style='font-size:1.1rem'>{l_icon}</span>"
                    f"<strong style='font-size:0.95rem'>{l_name}</strong>"
                    f"<span style='background:{s_bg};color:{s_fg};border:1px solid {s_fg};"
                    f"border-radius:4px;padding:1px 8px;font-size:0.7rem;font-weight:700'>"
                    f"{s_icon} {s_label}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                if reasons:
                    st.markdown(
                        "<small>**Matched signals:** "
                        + " · ".join(f"`{r}`" for r in reasons[:5])
                        + "</small>",
                        unsafe_allow_html=True,
                    )

                SOURCE_STYLES = {
                    "Police Report":  ("🚔", "#1a4f8a", "#e8f0fb"),
                    "Vehicle Report": ("🤖", "#6b3a9e", "#f3eeff"),
                }
                if ev_list:
                    for ev in ev_list:
                        src   = ev.get("source", "Source")
                        quote = ev.get("quote", "").strip().rstrip(".")
                        _icon, _fg, _bg = SOURCE_STYLES.get(src, ("📄", "#444", "#f5f5f5"))
                        st.markdown(
                            f"<div style='margin:2px 0 2px 16px'>"
                            f"<span style='background:{_bg};color:{_fg};border:1px solid {_fg};"
                            f"border-radius:3px;padding:1px 6px;font-size:0.68rem;font-weight:600;"
                            f"margin-right:6px'>{_icon} {src}</span>"
                            f"<span style='font-size:0.8rem;color:#555;font-style:italic'>"
                            f"&ldquo;{quote}&rdquo;</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                elif status == "unknown":
                    st.markdown(
                        "<small style='color:#aaa;margin-left:16px'>No signals detected for this layer.</small>",
                        unsafe_allow_html=True,
                    )
                st.markdown("<hr style='border:0;border-top:1px solid #eee;margin:6px 0'>",
                            unsafe_allow_html=True)
    else:
        st.info("Stack layer analysis not available for this result.")

    # ── UNCERTAINTY LEVEL ────────────────────────────────────────────────────
    st.divider()
    st.subheader("🌫️ Uncertainty Level")

    u_score = uncertainty["score"]
    u_level = uncertainty["level"]
    u_label = uncertainty["label"]

    u_col1, u_col2 = st.columns([1, 3])

    with u_col1:
        pct_display = int(u_score * 100)
        st.metric("Uncertainty Score", f"{pct_display}%")
        level_badges = {
            "low":      "🟢 Low",
            "moderate": "🟡 Moderate",
            "high":     "🔴 High",
            "critical": "🚨 Critical",
        }
        st.markdown(f"**Level:** {level_badges.get(u_level, u_label)}")
        if uncertainty["forced_unclear"]:
            st.error("⚠️ Liability overridden → **Unclear**")

    with u_col2:
        if u_level == "low":
            st.success(f"✅ {uncertainty['explanation']}")
        elif u_level == "moderate":
            st.info(f"ℹ️ {uncertainty['explanation']}")
        elif u_level == "high":
            st.warning(f"⚠️ {uncertainty['explanation']}")
        else:
            st.error(f"🚨 {uncertainty['explanation']}")

    if uncertainty["contributors"]:
        with st.expander("📊 Uncertainty Factors Breakdown", expanded=(u_level in ("high", "critical"))):
            st.markdown("Each factor below contributed to the overall uncertainty score:")
            total = sum(w for _, w in uncertainty["contributors"])
            for reason, weight in sorted(uncertainty["contributors"], key=lambda x: -x[1]):
                share = int(weight / max(total, 0.01) * 100)
                bar_filled = round(weight / 1.0 * 20)
                bar_str = "█" * bar_filled + "░" * (20 - bar_filled)
                st.markdown(
                    f"- **+{int(weight*100)}%** &nbsp; `{bar_str}` &nbsp; {reason} "
                    f"<small>({share}% of total uncertainty)</small>",
                    unsafe_allow_html=True,
                )

    # ── CONSISTENCY VALIDATION BADGE ─────────────────────────────────────────
    st.divider()
    st.subheader("🧪 Consistency Validation")
    sev = validation["severity"]
    if sev == "clean":
        st.success(
            "✅ **All outputs are internally consistent.** "
            "Root cause, liability attribution, and detected signals are logically aligned."
        )
    elif sev == "adjusted":
        st.warning(
            f"⚠️ **{len(validation['contradictions'])} contradiction(s) detected and automatically corrected.** "
            "Outputs below reflect the corrected values."
        )
    else:
        st.error(
            f"🔴 **{len(validation['contradictions'])} significant contradiction(s) detected.** "
            "Confidence has been reduced and manual review is strongly recommended."
        )

    if validation["contradictions"]:
        with st.expander("🔎 Contradictions Found", expanded=True):
            for c in validation["contradictions"]:
                st.markdown(f"- {c}")
        with st.expander("🔧 Corrections Applied"):
            if validation["resolution_notes"]:
                for note in validation["resolution_notes"]:
                    st.markdown(f"- {note}")
            else:
                st.markdown("_No automatic corrections were possible — manual review required._")

    # ── LIABILITY ASSESSMENT ─────────────────────────────────────────────────
    st.divider()
    st.subheader("⚖️ Liability Assessment")

    party = liability["party"]
    lib_conf = int(liability["confidence"] * 100)
    lib_label = LIABILITY_PARTIES.get(party, "❓ Unclear")

    if party == "av":
        st.error(f"**Attributed Party: {lib_label}**")
    elif party in ("human", "shared"):
        st.warning(f"**Attributed Party: {lib_label}**")
    else:
        st.info(f"**Attributed Party: {lib_label}**")

    la1, la2 = st.columns([1, 3])
    la1.metric(
        "Liability Confidence", f"{lib_conf}%",
        delta=f"-{int({1:12,2:25}.get(conflict_score,0))}% conflict penalty" if conflict_score > 0 else None,
        delta_color="inverse",
    )
    with la2:
        if lib_conf < 50:
            st.warning(
                f"⚠️ **High uncertainty** — liability confidence is only {lib_conf}%. "
                "This assessment should not be used as a standalone legal or insurance determination.",
                icon=None,
            )
        elif lib_conf < 70:
            st.info(f"ℹ️ Moderate confidence ({lib_conf}%). Further review is recommended.")
        else:
            st.success(f"Confidence is sufficient ({lib_conf}%) for preliminary review purposes.")

    st.markdown("**Liability Reasoning**")
    st.info(liability["reasoning"])

    with st.expander("📐 Liability Rules Triggered"):
        if liability["rules_fired"]:
            for rule in liability["rules_fired"]:
                st.markdown(f"- {rule}")
        else:
            st.markdown("_No specific liability rules matched. Defaulting to unclear._")

    if party == "unclear" or lib_conf < 50:
        st.error("🔍 **Recommended Action:** Refer to a qualified accident reconstructionist and legal counsel before making any liability or coverage determination.")
    elif party == "shared":
        st.warning("📋 **Recommended Action:** Conduct joint review with AV manufacturer and human driver's insurer to apportion shared liability percentages.")
    elif party == "av":
        st.error("📋 **Recommended Action:** Escalate to AV system manufacturer for root cause analysis of the autonomous stack. Preserve all telemetry logs immediately.")
    else:
        st.warning("📋 **Recommended Action:** Review human driver's actions and applicable traffic law before finalising liability determination.")

    # ── EXPLAINABILITY & REASONING TRACE ────────────────────────────────────
    st.divider()
    st.subheader("🔍 Explainability & Reasoning Trace")

    tab_trace, tab_chain = st.tabs(["📋 Decision Trace", "🔗 Causal Chain"])

    with tab_trace:
        st.markdown(
            "Step-by-step reasoning chain showing how the system moved from observed facts to the liability conclusion."
        )
        for item in decision_trace:
            is_conclusion = item["step"] == len(decision_trace)
            step_color = "#d62728" if is_conclusion else "#1f77b4"
            with st.container(border=True):
                col_num, col_body = st.columns([1, 11])
                col_num.markdown(
                    f"<div style='font-size:1.3rem;font-weight:700;color:{step_color};text-align:center'>"
                    f"{item['icon']}<br><small style='font-size:0.7rem'>Step {item['step']}</small></div>",
                    unsafe_allow_html=True,
                )
                col_body.markdown(f"**{item['label']}**")
                col_body.markdown(item["detail"])

                evidence = item.get("evidence", [])
                if evidence:
                    SOURCE_STYLES = {
                        "Police Report":  ("🚔", "#1a4f8a", "#e8f0fb"),
                        "Vehicle Report": ("🤖", "#6b3a9e", "#f3eeff"),
                    }
                    ev_html_parts = []
                    for ev in evidence:
                        src   = ev["source"]
                        quote = ev["quote"].strip().rstrip(".")
                        icon, fg, bg = SOURCE_STYLES.get(src, ("📄", "#444", "#f5f5f5"))
                        badge = (
                            f"<span style='display:inline-block;background:{bg};color:{fg};"
                            f"border:1px solid {fg};border-radius:4px;padding:2px 7px;"
                            f"font-size:0.72rem;font-weight:600;margin-right:4px;white-space:nowrap'>"
                            f"{icon} {src}</span>"
                        )
                        ev_html_parts.append(
                            f"<div style='margin:4px 0 2px 0'>"
                            f"{badge}"
                            f"<span style='font-size:0.82rem;color:#444;font-style:italic'>"
                            f"&ldquo;{quote}&rdquo;</span>"
                            f"</div>"
                        )
                    col_body.markdown(
                        "<div style='margin-top:6px;border-left:3px solid #ddd;padding-left:8px'>"
                        + "".join(ev_html_parts)
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    col_body.markdown(
                        "<small style='color:#aaa;font-style:italic'>No direct evidence quotes "
                        "found in source reports for this step.</small>",
                        unsafe_allow_html=True,
                    )

    with tab_chain:
        st.markdown(
            "Sequence of failure stages that led to the collision — active stages are highlighted."
        )

        for i, stage in enumerate(causal_chain):
            active  = stage["active"]
            terminal = stage.get("terminal", False)

            if terminal and active:
                border_color = "#d62728"
                bg = "#fff0f0"
            elif active:
                border_color = "#ff7f0e"
                bg = "#fff8f0"
            else:
                border_color = "#cccccc"
                bg = "#f8f8f8"

            st.markdown(
                f"<div style='"
                f"border-left: 4px solid {border_color};"
                f"background:{bg};"
                f"padding:10px 14px;"
                f"border-radius:6px;"
                f"margin-bottom:4px;"
                f"opacity:{'1.0' if active else '0.45'};"
                f"'>"
                f"<span style='font-size:1.1rem'>{stage['icon']}</span> "
                f"<strong>{stage['stage']}</strong>"
                f"{'  🔴 <em>Failure point</em>' if terminal and active else ''}"
                f"<br><span style='font-size:0.9rem;color:#444'>{stage['description']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if i < len(causal_chain) - 1:
                connector_color = "#d62728" if causal_chain[i+1]["active"] else "#cccccc"
                st.markdown(
                    f"<div style='text-align:center;font-size:1.2rem;color:{connector_color};margin:2px 0'>↓</div>",
                    unsafe_allow_html=True,
                )

    # ── ACTION & WORKFLOW LAYER ──────────────────────────────────────────────
    st.divider()
    st.subheader("🔁 Action & Workflow Layer")

    st.markdown("#### Decision Output")
    d1, d2, d3 = st.columns(3)

    def flag_display(col, label, value):
        if value:
            col.error(f"🔴 **{label}**\n\nYES — action required")
        else:
            col.success(f"🟢 **{label}**\n\nNo action needed")

    flag_display(d1, "Requires Human Review",      workflow["requires_human_review"])
    flag_display(d2, "Regulatory Report Required", workflow["regulatory_report_required"])
    flag_display(d3, "Legal Review Flagged",        workflow["legal_review_flag"])

    with st.expander("📐 Decision Rules Triggered"):
        if workflow["rules_triggered"]:
            for rule in workflow["rules_triggered"]:
                st.markdown(f"- {rule}")
        else:
            st.markdown("_No workflow rules triggered. Case can proceed automatically._")

    st.markdown("#### Recommended Actions")
    actions = []
    if workflow["requires_human_review"]:
        actions.append(("🧑‍💼", "Escalate to Safety Review",
            "Assign this case to a qualified human safety investigator before any further decisions are made."))
    if workflow["regulatory_report_required"]:
        actions.append(("📋", "Prepare Regulatory Report",
            "A high-risk incident has been detected. Prepare and file an incident report in accordance with applicable AV safety regulations (e.g. NHTSA SGO 2016-01 or equivalent)."))
    if workflow["legal_review_flag"]:
        actions.append(("⚖️", "Flag for Legal Review",
            "Liability has been attributed to the autonomous system or is shared. Preserve all system logs, sensor data, and communications. Notify legal counsel immediately."))
    if not actions:
        actions.append(("✅", "No Immediate Escalation Required",
            "All automated checks passed. File the case in the incident log and monitor for any follow-up from involved parties."))

    for icon, title, desc in actions:
        with st.container(border=True):
            st.markdown(f"**{icon} {title}**")
            st.markdown(desc)

    # ── REPORT DRAFT ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📄 Generated Report Draft")
    st.text_area(
        "report_draft_output",
        label_visibility="collapsed",
        value=report_text,
        height=420,
        key="report_output",
    )
    st.download_button(
        label="⬇️ Download Report Draft (.txt)",
        data=report_text,
        file_name=f"av_incident_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
    )

    # ── RAW AI OUTPUTS ───────────────────────────────────────────────────────
    st.divider()
    with st.expander("📄 Raw AI Outputs"):
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**🗂 Police Report (AI)**")
            st.json(police_raw)
        with rc2:
            st.markdown("**🖥 Vehicle Report (AI)**")
            st.json(vehicle_raw)
