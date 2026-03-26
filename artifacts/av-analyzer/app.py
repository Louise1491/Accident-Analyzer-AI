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
    safety_doctrine: dict | None = None,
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

    # ── Safety doctrine overrides (highest priority rules) ────────────────────
    if safety_doctrine and safety_doctrine.get("av_violated_doctrine"):
        _human_contrib = human_caused
        _critical_count = safety_doctrine.get("critical_count", 0)
        # AV violated safety doctrine → AV is always primary
        if _human_contrib:
            # Human contributed but AV still violated doctrine → shared, with AV as primary
            if party != "shared":
                party = "shared"
                rules_fired.append("AV violated safety doctrine AND human contributed → Shared (AV primary)")
                reasoning_parts.append(
                    "The autonomous system violated one or more safety doctrine principles "
                    "(e.g., failure to protect VRU, unknown object handling, or post-impact motion). "
                    "Although human behavior contributed to incident conditions, AV doctrine violations "
                    "make the autonomous system the primary responsible party."
                )
        else:
            # No human contribution — AV alone violated doctrine
            party = "av"
            rules_fired.append(f"AV violated safety doctrine ({_critical_count} critical violation(s)) → AV responsible")
            reasoning_parts.append(
                "The autonomous system violated fundamental safety doctrine principles. "
                "Under AV safety doctrine, a system that fails to apply mandated precautionary "
                "behaviors (VRU protection, unknown object handling, post-impact stop) is "
                "attributed full primary liability regardless of other circumstances."
            )
        # Human behavior can only be 'contributing factor', not primary root cause,
        # when AV violated doctrine
        if human_caused and party in ("shared",):
            reasoning_parts.append(
                "Note: Human behavior is assessed as a contributing factor only — "
                "it does not override or reduce AV doctrine responsibility."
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


def apply_safety_doctrine(
    final: dict,
    police_text: str,
    vehicle_text: str,
    stack_layers: dict | None = None,
) -> dict:
    """
    Evaluate the incident against AV safety doctrine and traffic right-of-way rules.
    Returns violations, overrides, and a doctrine-derived root cause when applicable.
    """
    combined = (police_text + " " + vehicle_text).lower()

    violations: list[dict] = []
    right_of_way_violations: list[str] = []

    # ── Signal detection ─────────────────────────────────────────────────────
    vru_involved = any(k in combined for k in [
        "pedestrian", "cyclist", "bicycle", "child", "motorcyclist", "scooter",
        "wheelchair", "runner", "jogger",
    ])
    unknown_object = any(k in combined for k in [
        "unknown object", "unidentified object", "unclassified", "unclassified object",
        "object not classified", "unknown obstacle", "unidentified obstacle",
        "misclassified", "misclassification", "low classification confidence",
        "low confidence classification", "uncertain classification",
    ])
    low_confidence_class = any(k in combined for k in [
        "low confidence", "low classification", "confidence threshold",
        "below threshold", "uncertain class",
    ])
    continued_motion = any(k in combined for k in [
        "continued moving", "continued forward", "dragged", "did not stop after",
        "continued after impact", "continued motion", "secondary impact",
        "continued after collision", "run over twice", "moved after",
    ])
    turning_vehicle = any(k in combined for k in [
        "turning", "left turn", "right turn", "making a turn", "turning maneuver",
        "turn signal", "executing a turn",
    ])
    pedestrian_crossing = any(k in combined for k in [
        "crosswalk", "crossing", "jaywalking", "mid-block", "outside crosswalk",
        "crossing the road", "crossing the street",
    ])
    post_impact_motion = any(k in combined for k in [
        "dragged", "run over", "secondary", "continued past impact",
        "vehicle continued", "did not stop", "failure to stop after",
    ])
    no_slow_unknown = unknown_object and not any(k in combined for k in [
        "slowed", "stopped", "decelerated", "came to a stop",
    ])

    # ── Rule 1: Unknown / low-confidence object + collision → perception failure ─
    if unknown_object:
        violations.append({
            "rule": "Unknown Object Not Treated as Hazard",
            "detail": (
                "An unclassified or low-confidence object was present. "
                "Safety doctrine requires the system to treat any unclassified object as HIGH risk "
                "and immediately decelerate or stop. Failure to do so is a perception policy violation."
            ),
            "severity": "critical",
            "layer_affected": "perception",
            "icon": "❌",
        })
    elif low_confidence_class:
        violations.append({
            "rule": "Low Classification Confidence — Incorrect Risk Assignment",
            "detail": (
                "Object was classified with low confidence. Safety doctrine mandates any "
                "uncertain classification must default to HIGH risk category. "
                "Evidence suggests the system did not apply this precautionary principle."
            ),
            "severity": "major",
            "layer_affected": "perception",
            "icon": "⚠️",
        })

    # ── Rule 2: Continued motion after impact → control failure ──────────────
    if continued_motion or post_impact_motion:
        violations.append({
            "rule": "Continued Motion After Impact Detected",
            "detail": (
                "Evidence indicates the vehicle continued moving after initial impact. "
                "Safety doctrine requires immediate cessation of motion post-impact "
                "to prevent secondary harm (dragging, secondary strikes)."
            ),
            "severity": "critical",
            "layer_affected": "control",
            "icon": "❌",
        })

    # ── Rule 3: VRU not given highest priority ────────────────────────────────
    if vru_involved:
        # Check if AV failed to protect VRU (any AV failure signal present)
        av_failed_near_vru = stack_layers and any(
            stack_layers.get(l, {}).get("status") in ("failure", "partial_failure")
            for l in ["perception", "prediction", "planning", "control"]
        )
        if av_failed_near_vru or any(k in combined for k in [
            "failed to brake", "did not stop", "no response", "failed to yield",
            "did not yield", "no warning", "did not detect",
        ]):
            violations.append({
                "rule": "Failure to Protect Vulnerable Road User (VRU)",
                "detail": (
                    "A pedestrian, cyclist, or other VRU was involved. "
                    "Safety doctrine mandates VRUs receive highest avoidance priority — "
                    "the system must apply maximum braking and yield unconditionally. "
                    "Evidence suggests this priority was not enforced."
                ),
                "severity": "critical",
                "layer_affected": "planning",
                "icon": "❌",
            })

    # ── Rule 4: Unknown obstacle — must slow/stop immediately ─────────────────
    if no_slow_unknown:
        violations.append({
            "rule": "Unknown Obstacle — Failure to Decelerate",
            "detail": (
                "An unidentified obstacle was present and the system did not slow or stop "
                "before contact. Safety doctrine requires any unclassifiable obstacle to trigger "
                "an immediate precautionary deceleration."
            ),
            "severity": "major",
            "layer_affected": "planning",
            "icon": "⚠️",
        })

    # ── Rule 5: Right-of-way — pedestrian crossing (any location) ────────────
    if pedestrian_crossing and vru_involved:
        row_detail = "Pedestrian was crossing (including outside marked crosswalk). Safety doctrine grants pedestrians right-of-way in all crossing scenarios — AV must yield."
        right_of_way_violations.append(row_detail)
        if turning_vehicle:
            violations.append({
                "rule": "Right-of-Way Violation — Turning Vehicle vs. Pedestrian",
                "detail": (
                    "Vehicle was executing a turn while a pedestrian was crossing. "
                    "Traffic law and AV safety doctrine require a turning vehicle to yield "
                    "unconditionally to crossing pedestrians regardless of crosswalk location."
                ),
                "severity": "major",
                "layer_affected": "planning",
                "icon": "❌",
            })
        else:
            violations.append({
                "rule": "Right-of-Way Violation — Pedestrian Crossing",
                "detail": row_detail,
                "severity": "major",
                "layer_affected": "planning",
                "icon": "⚠️",
            })

    # ── Rule 6: Turning vehicle vs. cyclist going straight ────────────────────
    if turning_vehicle and any(k in combined for k in ["cyclist", "bicycle", "bike"]):
        row_detail = "Vehicle turning while cyclist was proceeding straight. AV must yield to straight-moving cyclists during any turning maneuver."
        right_of_way_violations.append(row_detail)
        violations.append({
            "rule": "Right-of-Way Violation — Turning Vehicle vs. Cyclist",
            "detail": row_detail,
            "severity": "major",
            "layer_affected": "planning",
            "icon": "❌",
        })

    # ── Determine if AV violated safety doctrine ──────────────────────────────
    av_violated_doctrine = len(violations) > 0
    critical_violations  = [v for v in violations if v["severity"] == "critical"]

    # ── Derive doctrine priority root cause ───────────────────────────────────
    # System failure always takes precedence over human error
    priority_root_cause: str | None = None
    if av_violated_doctrine:
        affected_layers = {v["layer_affected"] for v in violations}
        if "perception" in affected_layers and "planning" in affected_layers:
            priority_root_cause = "planning/prediction"
        elif "perception" in affected_layers:
            priority_root_cause = "perception"
        elif "planning" in affected_layers:
            priority_root_cause = "planning"
        elif "control" in affected_layers:
            priority_root_cause = "control"

    # ── Build overrides dict ──────────────────────────────────────────────────
    overrides = {
        "perception_to_failure": unknown_object,
        "control_to_failure":    continued_motion or post_impact_motion,
        "risk_to_high":          vru_involved,
    }

    return {
        "violations":             violations,
        "right_of_way_violations": right_of_way_violations,
        "overrides":              overrides,
        "vru_involved":           vru_involved,
        "unknown_object":         unknown_object,
        "low_confidence_class":   low_confidence_class,
        "continued_motion":       continued_motion or post_impact_motion,
        "turning_vru_conflict":   turning_vehicle and vru_involved,
        "av_violated_doctrine":   av_violated_doctrine,
        "critical_count":         len(critical_violations),
        "priority_root_cause":    priority_root_cause,
    }


def extract_contributing_factors(
    final: dict,
    police_text: str,
    vehicle_text: str,
    stack_layers: dict | None = None,
    safety_doctrine: dict | None = None,
) -> dict:
    """
    Separate PRIMARY root cause (always an AV stack layer) from CONTRIBUTING FACTORS
    (environment, human behavior). Normalizes "environment" and "human" root causes to
    the AV layer they caused to fail. Environment and human behavior cannot be the
    primary root cause when any AV layer failure is present.
    """
    combined = (police_text + " " + vehicle_text).lower()
    current_rc = final.get("root_cause", "unclear").lower()
    contributing: list[dict] = []

    # ── Environment signal detection ──────────────────────────────────────────
    env_signals: list[dict] = []

    # Construction / road changes
    if any(k in combined for k in ["construction", "work zone", "roadwork", "construction zone"]):
        env_signals.append({"category": "environment", "detail": "Dynamic construction environment", "icon": "⚠️", "affects_layer": "planning"})
    if any(k in combined for k in ["cone", "cones", "barrier", "temporary sign", "temporary marker", "repositioned"]):
        env_signals.append({"category": "environment", "detail": "Temporary lane markers / repositioned cones", "icon": "⚠️", "affects_layer": "planning"})
    # Adverse weather
    if any(k in combined for k in ["rain", "raining", "wet road", "wet surface", "slippery"]):
        env_signals.append({"category": "environment", "detail": "Wet or slippery road conditions", "icon": "⚠️", "affects_layer": "perception"})
    if any(k in combined for k in ["snow", "icy", "ice", "freezing", "frost"]):
        env_signals.append({"category": "environment", "detail": "Icy or snowy road conditions", "icon": "⚠️", "affects_layer": "control"})
    if any(k in combined for k in ["fog", "foggy", "low visibility", "reduced visibility", "visibility was poor"]):
        env_signals.append({"category": "environment", "detail": "Reduced visibility due to fog", "icon": "⚠️", "affects_layer": "perception"})
    if any(k in combined for k in ["glare", "sun glare", "blinded by sun", "into the sun"]):
        env_signals.append({"category": "environment", "detail": "Solar glare affecting visual sensors", "icon": "⚠️", "affects_layer": "perception"})
    if any(k in combined for k in ["night", "dark", "low light", "poor lighting", "no street light"]):
        env_signals.append({"category": "environment", "detail": "Low-light or nighttime conditions", "icon": "⚠️", "affects_layer": "perception"})
    # Road infrastructure
    if any(k in combined for k in ["debris", "road debris", "object in road", "obstruction in road"]):
        env_signals.append({"category": "environment", "detail": "Road debris or unexpected obstruction", "icon": "⚠️", "affects_layer": "perception"})
    if any(k in combined for k in ["outdated map", "wrong lane", "hd map", "map discrepancy", "lane change", "lane closed"]):
        env_signals.append({"category": "environment", "detail": "Mapping or lane data discrepancy", "icon": "⚠️", "affects_layer": "planning"})

    # ── Extreme environment check (may be root cause by itself) ───────────────
    extreme_env = any(k in combined for k in [
        "zero visibility", "whiteout", "complete darkness", "flooded road",
        "total obstruction", "impassable",
    ])

    # ── Human behavior signal detection ───────────────────────────────────────
    human_signals: list[dict] = []

    if any(k in combined for k in [
        "jaywalking", "jaywalked", "jaywalk",
        "outside crosswalk", "outside the crosswalk", "outside marked", "outside the marked",
        "mid-block", "not in crosswalk", "not at a crosswalk", "not in the crosswalk",
    ]):
        human_signals.append({"category": "human_behavior", "detail": "Pedestrian crossed outside marked crosswalk", "icon": "⚠️"})
    if any(k in combined for k in [
        "ran red light", "ran stop sign", "traffic violation", "ran a red",
        "ran the red", "violated traffic", "ignored signal",
    ]):
        human_signals.append({"category": "human_behavior", "detail": "Human traffic law violation", "icon": "⚠️"})
    if any(k in combined for k in ["distracted", "phone", "inattentive", "not paying attention"]):
        human_signals.append({"category": "human_behavior", "detail": "Driver or operator inattention", "icon": "⚠️"})
    if any(k in combined for k in ["speeding", "excessive speed", "too fast", "overspeed"]):
        human_signals.append({"category": "human_behavior", "detail": "Excessive speed by human party", "icon": "⚠️"})
    if any(k in combined for k in [
        "darted", "suddenly", "sudden movement", "unexpected movement",
        "erratic", "unpredictable", "darted out", "ran into",
    ]):
        human_signals.append({"category": "human_behavior", "detail": "Sudden or erratic movement by road user", "icon": "⚠️"})
    if any(k in combined for k in ["intoxicated", "drunk", "impaired", "under the influence"]):
        human_signals.append({"category": "human_behavior", "detail": "Driver impairment (alcohol/substance)", "icon": "⚠️"})

    # ── Determine AV layer failures from stack_layers ─────────────────────────
    av_stack_failed = False
    av_failed_layers: list[str] = []
    if stack_layers:
        for layer in ["perception", "prediction", "planning", "control"]:
            if stack_layers.get(layer, {}).get("status") in ("failure", "partial_failure"):
                av_stack_failed = True
                av_failed_layers.append(layer)
    doctrine_violated = safety_doctrine and safety_doctrine.get("av_violated_doctrine", False)

    # ── Root cause normalization ───────────────────────────────────────────────
    original_rc = current_rc
    normalized_rc = current_rc
    root_cause_changed = False

    if current_rc in ("environment", "env"):
        if extreme_env and not av_stack_failed and not doctrine_violated:
            # Only valid root cause case where environment alone can be primary
            normalized_rc = "environment"
        else:
            # Find which AV layer the environment most affected
            env_affected_layers = [s["affects_layer"] for s in env_signals if "affects_layer" in s]
            if env_affected_layers:
                # Prioritize: perception > planning > control
                for preferred in ["perception", "planning", "control"]:
                    if preferred in env_affected_layers:
                        normalized_rc = preferred
                        break
                else:
                    normalized_rc = env_affected_layers[0]
            elif av_failed_layers:
                normalized_rc = av_failed_layers[0]
            else:
                normalized_rc = "perception"  # default AV layer when environment affected something
            root_cause_changed = True
        # Always add environment as contributing factor when it's present
        for s in env_signals:
            contributing.append({"category": "environment", "detail": s["detail"], "icon": s["icon"]})

    elif current_rc in ("human", "human_behavior", "human_error"):
        if av_stack_failed or doctrine_violated:
            # Human cannot be primary root cause when AV failed — reclassify
            if av_failed_layers:
                # Pick most upstream failure
                for preferred in ["perception", "prediction", "planning", "control"]:
                    if preferred in av_failed_layers:
                        normalized_rc = preferred
                        break
            elif doctrine_violated and safety_doctrine.get("priority_root_cause"):
                normalized_rc = safety_doctrine["priority_root_cause"]
            else:
                normalized_rc = "planning"
            root_cause_changed = True
            # Add human as contributing factor
            if human_signals:
                for s in human_signals:
                    contributing.append({"category": "human_behavior", "detail": s["detail"], "icon": s["icon"]})
            else:
                contributing.append({
                    "category": "human_behavior",
                    "detail": "Human behavior contributed to incident conditions",
                    "icon": "⚠️",
                })
        else:
            # Human is genuinely primary (AV behaved correctly)
            normalized_rc = "human"
            # Still note any environmental factors
            for s in env_signals:
                contributing.append({"category": "environment", "detail": s["detail"], "icon": s["icon"]})
    else:
        # Root cause is already an AV layer — keep it, but collect context signals
        for s in env_signals:
            contributing.append({"category": "environment", "detail": s["detail"], "icon": s["icon"]})
        # Human behavior that contributed but AV is primary
        if human_signals:
            for s in human_signals:
                contributing.append({"category": "human_behavior", "detail": s["detail"], "icon": s["icon"]})
        elif stack_layers and stack_layers.get("human_behavior", {}).get("status") in ("failure", "partial_failure"):
            # Fallback: stack layers detected human behavior even if no specific keyword matched
            _hb_reasons = stack_layers.get("human_behavior", {}).get("reasons", [])
            _hb_detail = _hb_reasons[0] if _hb_reasons else "Human behavior contributed to incident conditions"
            contributing.append({
                "category": "human_behavior",
                "detail": _hb_detail,
                "icon": "⚠️",
            })

    # De-duplicate contributing factors by detail string
    seen_details: set[str] = set()
    unique_contributing: list[dict] = []
    for c in contributing:
        if c["detail"] not in seen_details:
            seen_details.add(c["detail"])
            unique_contributing.append(c)

    return {
        "root_cause":          normalized_rc,
        "original_root_cause": original_rc,
        "root_cause_changed":  root_cause_changed,
        "contributing_factors": unique_contributing,
        "env_signals":          env_signals,
        "human_signals":        human_signals,
        "av_stack_failed":      av_stack_failed,
        "extreme_env":          extreme_env,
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
    safety_doctrine: dict | None = None,
    cf_result: dict | None = None,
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

    # ── Enrich root cause step with contributing factors split ───────────────
    _cf_factors   = (cf_result or {}).get("contributing_factors", [])
    _rc_changed   = (cf_result or {}).get("root_cause_changed", False)
    _orig_rc      = (cf_result or {}).get("original_root_cause", root_cause)
    _env_cfs      = [c["detail"] for c in _cf_factors if c["category"] == "environment"]
    _human_cfs    = [c["detail"] for c in _cf_factors if c["category"] == "human_behavior"]

    # Build primary failure text
    _primary_rc_label = ROOT_CAUSE_LABELS.get(final.get("root_cause", root_cause),
                                               final.get("root_cause", root_cause))
    _primary_line = f"**Primary Failure: {_primary_rc_label} failure** — {rc_detail_txt.rstrip('.')}"

    # Reclassification note
    if _rc_changed:
        _orig_label = ROOT_CAUSE_LABELS.get(_orig_rc, _orig_rc.replace("_", " ").title())
        _primary_line += (
            f"\n\n> ⚠️ *Root cause reclassified from **{_orig_label}** → **{_primary_rc_label}** "
            f"because {_orig_label.lower()} cannot be the primary root cause when an AV layer failure is present.*"
        )

    # Contributing context text
    _contributing_lines: list[str] = []
    if _env_cfs:
        _contributing_lines.append("**Contributing Context — Environment:** " + "; ".join(_env_cfs))
    if _human_cfs:
        _contributing_lines.append("**Contributing Context — Human Behavior:** " + "; ".join(_human_cfs))

    if _contributing_lines:
        _full_detail = _primary_line + "\n\n" + "\n\n".join(_contributing_lines)
    else:
        _full_detail = _primary_line

    trace.append({
        "step": 8, "icon": "🔍",
        "label": "Root Cause Determination",
        "detail": _full_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, rc_ev_kws),
    })

    # ── Step 8b — Safety Doctrine & Right-of-Way Check ───────────────────────
    if safety_doctrine:
        _violations = safety_doctrine.get("violations", [])
        _row_violations = safety_doctrine.get("right_of_way_violations", [])
        if _violations:
            sev_counts = {"critical": 0, "major": 0, "minor": 0}
            for v in _violations:
                sev_counts[v["severity"]] = sev_counts.get(v["severity"], 0) + 1
            _summary_parts = []
            if sev_counts["critical"]:
                _summary_parts.append(f"**{sev_counts['critical']} critical**")
            if sev_counts["major"]:
                _summary_parts.append(f"{sev_counts['major']} major")
            _violation_names = "; ".join(v["rule"] for v in _violations[:3])
            trace.append({
                "step": 9, "icon": "🛡️",
                "label": "Safety Doctrine Check",
                "detail": (
                    f"**{len(_violations)} safety doctrine violation(s) detected** "
                    f"({', '.join(_summary_parts)}): {_violation_names}. "
                    "AV safety doctrine requires precautionary behavior that supersedes standard "
                    "traffic rules — violations directly influence liability attribution."
                ),
                "evidence": _evidence_for_step(police_text, vehicle_text, [
                    "pedestrian", "unknown", "continued", "dragged", "misclassif",
                    "unclassified", "secondary", "turning", "crossing",
                ]),
            })
        else:
            trace.append({
                "step": 9, "icon": "✅",
                "label": "Safety Doctrine Check",
                "detail": (
                    "No safety doctrine violations detected. "
                    "AV behavior appears consistent with mandated precautionary principles — "
                    "unknown object handling, VRU protection, and post-impact stop rules were not triggered."
                ),
                "evidence": [],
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
    safety_doctrine: dict | None = None,
    cf_result: dict | None = None,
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

    # Stage −1 — Contributing context nodes (inserted from cf_result)
    if cf_result:
        _env_sigs = cf_result.get("env_signals", [])
        _hum_sigs = cf_result.get("human_signals", [])
        _rc_changed = cf_result.get("root_cause_changed", False)

        if _env_sigs:
            _env_labels = list(dict.fromkeys(s["detail"] for s in _env_sigs))[:3]
            stages.append({
                "stage": "Contributing — Environment",
                "description": (
                    "Environmental conditions present as contributing context (NOT primary root cause): "
                    + "; ".join(_env_labels) + ". "
                    "These conditions influenced AV sensor or planning layers but did not independently cause the incident."
                ),
                "active": True, "terminal": False, "icon": "🌧️", "layer": "environment",
                "layer_status": "partial_failure",
                "is_contributing": True,
            })
        if _hum_sigs:
            _hum_labels = list(dict.fromkeys(s["detail"] for s in _hum_sigs))[:3]
            stages.append({
                "stage": "Contributing — Human Behavior",
                "description": (
                    "Human behavior present as contributing context (NOT primary root cause): "
                    + "; ".join(_hum_labels) + ". "
                    "AV system failure takes precedence — human behavior is a secondary factor only."
                ),
                "active": True, "terminal": False, "icon": "🧑", "layer": "human_behavior",
                "layer_status": "partial_failure",
                "is_contributing": True,
            })
        if _rc_changed:
            _orig_label = ROOT_CAUSE_LABELS.get(
                cf_result.get("original_root_cause", ""),
                cf_result.get("original_root_cause", "").replace("_", " ").title()
            )
            _new_label = ROOT_CAUSE_LABELS.get(root_cause, root_cause)
            stages.append({
                "stage": "Root Cause Reclassification",
                "description": (
                    f"Original AI classification ({_orig_label}) overridden — "
                    f"AV stack failure was detected, making {_new_label} failure the correct primary root cause. "
                    f"{_orig_label} has been moved to Contributing Factors."
                ),
                "active": True, "terminal": False, "icon": "🔄", "layer": None,
                "layer_status": None,
                "is_contributing": True,
            })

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

    # Stage 5b — Safety Doctrine Violation (inserted before collision when applicable)
    if safety_doctrine and safety_doctrine.get("av_violated_doctrine"):
        _viols = safety_doctrine.get("violations", [])
        _has_unknown_obj = safety_doctrine.get("unknown_object", False)
        _has_continued   = safety_doctrine.get("continued_motion", False)
        _has_vru         = safety_doctrine.get("vru_involved", False)
        _has_turning_vru = safety_doctrine.get("turning_vru_conflict", False)

        if _has_unknown_obj:
            stages.append({
                "stage": "Misclassification / Unknown Object",
                "description": (
                    "System encountered an unclassified object and failed to apply the precautionary "
                    "'treat as HIGH risk' protocol — incorrect assumption propagated to planning."
                ),
                "active": True, "terminal": False, "icon": "🔬", "layer": "perception",
                "layer_status": "failure",
            })

        if _has_turning_vru:
            stages.append({
                "stage": "Right-of-Way Violation",
                "description": (
                    "Vehicle violated right-of-way rules by failing to yield to a pedestrian or "
                    "cyclist — a safety doctrine breach in the planning layer."
                ),
                "active": True, "terminal": False, "icon": "🚸", "layer": "planning",
                "layer_status": "failure",
            })
        elif _has_vru and len(_viols) > 0:
            stages.append({
                "stage": "VRU Protection Rule Violated",
                "description": (
                    "A vulnerable road user (pedestrian, cyclist) was present and the system failed "
                    "to apply maximum-priority avoidance — the planning module did not yield as mandated."
                ),
                "active": True, "terminal": False, "icon": "🚸", "layer": "planning",
                "layer_status": "failure",
            })

        if _has_continued:
            stages.append({
                "stage": "Continued Motion After Impact",
                "description": (
                    "Vehicle continued moving after initial impact (dragging, secondary strike). "
                    "Safety doctrine requires immediate halt — this is a control layer failure."
                ),
                "active": True, "terminal": False, "icon": "🚨", "layer": "control",
                "layer_status": "failure",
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

    # Stage 7 — Post-impact (secondary harm when continued motion detected)
    if safety_doctrine and safety_doctrine.get("continued_motion"):
        stages.append({
            "stage": "Secondary Harm (Post-Impact)",
            "description": (
                "Post-impact motion caused secondary harm (dragging, additional strikes). "
                "This is preventable under AV safety doctrine's mandatory post-impact stop rule."
            ),
            "active": True, "terminal": True, "icon": "🩸", "layer": "control",
            "layer_status": "failure",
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

    # Build contributing factors string for the prompt
    _cf_list = final.get("contributing_factors", [])
    if _cf_list:
        _cf_env   = [c["detail"] for c in _cf_list if c["category"] == "environment"]
        _cf_human = [c["detail"] for c in _cf_list if c["category"] == "human_behavior"]
        _cf_lines = []
        if _cf_env:
            _cf_lines.append("Environmental: " + "; ".join(_cf_env))
        if _cf_human:
            _cf_lines.append("Human Behavior: " + "; ".join(_cf_human))
        contributing_factors_str = "\n".join(_cf_lines)
    else:
        contributing_factors_str = "None identified"

    prompt = f"""You are a professional AV safety investigator writing a formal incident report.
Based on the following investigation data, write a structured incident report draft.

--- POLICE REPORT ---
{police_text}

--- VEHICLE SYSTEM REPORT ---
{vehicle_text}

--- ANALYSIS RESULTS ---
Collision Type: {final.get('collision_type', 'Unknown')}
Risk Level: {final.get('risk_level', 'Unknown')}
Primary Root Cause: {final.get('root_cause', 'Unknown')} (AV system layer failure — must appear as primary)
Contributing Factors (secondary context, NOT the root cause):
{contributing_factors_str}
AI Reasoning: {final.get('reasoning', '')}
Liability Party: {party_label}
Liability Confidence: {lib_conf_pct}%
Liability Reasoning: {liability.get('reasoning', '')}
Compliance Flags: {flags_str}

IMPORTANT WRITING INSTRUCTIONS:
- Root Cause MUST identify an AV system layer failure (perception, prediction, planning, or control) as primary.
- Environment and human behavior appear ONLY under "Contributing Factors" — they are NEVER primary root causes when an AV layer failure exists.
- If environment contributed, state it reduced sensor effectiveness (perception) or route accuracy (planning).
- If human behavior contributed, state it as a secondary context factor the AV system failed to handle correctly.

Write the report with these exact sections:
1. INCIDENT SUMMARY (2-3 sentences)
2. KEY FACTS (bullet list)
3. ROOT CAUSE ANALYSIS (2-3 sentences — primary failure first, then contributing factors separately)
4. CONTRIBUTING FACTORS (bullet list: environment / human behavior context only — omit if none)
5. LIABILITY ASSESSMENT (2-3 sentences including confidence level)
6. COMPLIANCE & NEXT STEPS (bullet list based on flags)
7. INVESTIGATOR NOTE (one sentence on whether further review is required)

Use professional, neutral language appropriate for legal and insurance review."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


def generate_inferred_system_report(client: openai.OpenAI, narrative_text: str) -> dict:
    """
    Given a single narrative (police/DMV/witness report), produce a constrained
    inferred vehicle system report using only traffic logic. Every statement is
    tagged [Inferred]. Returns inferred_text, confidence, confidence_reasoning,
    inference_basis, and inference_count.
    """
    prompt = f"""You are an AV safety analyst reconstructing vehicle system behavior from a narrative report.
Based ONLY on the narrative below, generate a constrained inferred vehicle system report.

STRICT RULES:
1. Every statement MUST begin with the tag [Inferred]
2. Base ALL inferences on: right-of-way rules, lane rules, pedestrian priority, motion physics, signal logic — NEVER on assumed sensor values
3. Do NOT invent specific sensor values (e.g., "lidar detected at 2.3m", "sensor confidence 0.7"). If no sensor data is in the source, write "[Inferred] No sensor data is available in source materials."
4. Use ONLY neutral epistemic language: "likely", "inferred", "no evidence of", "consistent with", "cannot be confirmed from available data"
5. Generate 6–10 bullet points, each on its own line starting with [Inferred]
6. Do NOT copy verbatim sentences from the source — reformulate as system-behavior language

After the inferred bullet list, output these three lines EXACTLY as shown (no extra text):
CONFIDENCE: <high|medium|low>
REASONING: <1-2 sentences explaining the confidence level>
BASIS: <comma-separated list of traffic logic rules or principles used>

Confidence levels:
- high: Narrative clearly establishes what happened (e.g., crosswalk strike, right-of-way violation, signal state mentioned)
- medium: Partial evidence allows reasonable assumptions but key facts are missing
- low: Narrative is too sparse or vague — few traffic logic anchors available

NARRATIVE:
{narrative_text}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    raw = response.choices[0].message.content.strip()

    # ── Parse the structured output ───────────────────────────────────────────
    inferred_lines: list[str] = []
    confidence         = "medium"
    confidence_reasoning = ""
    inference_basis: list[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("CONFIDENCE:"):
            val = stripped.removeprefix("CONFIDENCE:").strip().lower()
            if val in ("high", "medium", "low"):
                confidence = val
        elif stripped.startswith("REASONING:"):
            confidence_reasoning = stripped.removeprefix("REASONING:").strip()
        elif stripped.startswith("BASIS:"):
            raw_basis = stripped.removeprefix("BASIS:").strip()
            inference_basis = [b.strip() for b in raw_basis.split(",") if b.strip()]
        elif stripped.startswith("[Inferred]"):
            inferred_lines.append(stripped)

    inferred_text = "\n".join(inferred_lines) if inferred_lines else raw

    return {
        "inferred_text":          inferred_text,
        "confidence":             confidence,
        "confidence_reasoning":   confidence_reasoning,
        "inference_basis":        inference_basis,
        "inference_count":        len(inferred_lines),
        "raw_output":             raw,
    }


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

# ── Mode selector ─────────────────────────────────────────────────────────────
_mode_options = [
    "🔍 Dual Source — Police + Vehicle System Report",
    "📋 Single Source — DMV / Narrative Only (generates inferred system report)",
]
_mode_sel = st.radio(
    "Input mode",
    _mode_options,
    label_visibility="collapsed",
    horizontal=True,
    key="input_mode",
)
single_source_mode = _mode_sel.startswith("📋")

if single_source_mode:
    st.markdown(
        "<div style='background:#e8f4fd;border-left:4px solid #1565c0;"
        "border-radius:4px;padding:8px 14px;margin:6px 0 12px;font-size:0.84rem;color:#1565c0'>"
        "🤖 <strong>Single-source mode:</strong> Paste only a police report, DMV narrative, or witness account. "
        "The system will <em>infer</em> likely vehicle behavior using traffic logic — "
        "no sensor values will be assumed or hallucinated. All inferences are tagged <strong>[Inferred]</strong>."
        "</div>",
        unsafe_allow_html=True,
    )

col_left, col_right = st.columns(2)

with col_left:
    _police_label = "**🗂 Police / DMV Report**" if single_source_mode else "**🗂 Police Report**"
    st.markdown(_police_label)
    police_text = st.text_area(
        "police_report", label_visibility="collapsed",
        placeholder=(
            "e.g. Officers arrived at the scene at 14:32. The AV struck a pedestrian "
            "in the crosswalk. Driver reported the system gave no warning before impact. "
            "Road conditions were dry and visibility was clear."
        ) if not single_source_mode else (
            "e.g. DMV Report Case #2024-0441: Vehicle collided with pedestrian at intersection of 5th Ave and Main St. "
            "Pedestrian was in crosswalk with walk signal active. Vehicle failed to yield. "
            "No pre-collision braking observed by witnesses. Posted speed limit: 25 mph."
        ),
        height=220, key="police",
    )

with col_right:
    if single_source_mode:
        st.markdown("**🤖 Inferred System Report** *(generated after analysis)*")
        st.markdown(
            "<div style='background:#f5f5f5;border:1px dashed #bdbdbd;border-radius:6px;"
            "height:185px;display:flex;align-items:center;justify-content:center;"
            "color:#9e9e9e;font-size:0.85rem;padding:16px;text-align:center'>"
            "The vehicle system behavior report will be inferred from the narrative above. "
            "It will appear here after you run the investigation."
            "</div>",
            unsafe_allow_html=True,
        )
        vehicle_text = ""
    else:
        st.markdown("**🖥 Vehicle System Report**")
        vehicle_text = st.text_area(
            "vehicle_report", label_visibility="collapsed",
            placeholder=(
                "e.g. System log shows lidar detected obstruction at 2.1s before impact. "
                "Emergency braking was triggered but deceleration was insufficient. "
                "Sensor fusion pipeline flagged a latency spike of 340ms prior to event."
            ),
            height=220, key="vehicle",
        )

if single_source_mode:
    can_run = bool(police_text.strip())
    if not can_run:
        st.caption("Paste a police report, DMV narrative, or witness account to run the analysis.")
else:
    can_run = bool(police_text.strip()) and bool(vehicle_text.strip())
    if not can_run:
        st.caption("Fill in both reports to run the analysis.")

if st.button("🔍 Run Investigation", type="primary", disabled=not can_run):
    client = openai.OpenAI(api_key=api_key)

    # ── Single-source mode: generate inferred vehicle report first ────────────
    inferred_report: dict | None = None
    if single_source_mode:
        with st.spinner("Inferring vehicle system behavior from narrative (traffic logic only)..."):
            try:
                inferred_report = generate_inferred_system_report(client, police_text)
                vehicle_text = inferred_report["inferred_text"]
            except Exception as e:
                st.error(f"Failed to generate inferred system report: {e}")
                st.stop()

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
    # ── AV Stack Layer Analysis ──────────────────────────────────────────────
    stack_layers = analyze_av_stack_layers(final, police_text, vehicle_text)
    if stack_layers.get("derived_root_cause") and stack_layers["derived_root_cause"] != "unknown":
        final["root_cause"] = stack_layers["derived_root_cause"]
    # ── Safety Doctrine (runs after stack analysis, overrides layers when needed) ─
    safety_doctrine = apply_safety_doctrine(final, police_text, vehicle_text, stack_layers)
    # Apply safety doctrine overrides to stack_layers
    if safety_doctrine["overrides"]["perception_to_failure"]:
        stack_layers["perception"]["status"] = "failure"
        if "perception" not in stack_layers.get("failed_layers", []):
            stack_layers.setdefault("failed_layers", []).append("perception")
    if safety_doctrine["overrides"]["control_to_failure"]:
        stack_layers["control"]["status"] = "failure"
        if "control" not in stack_layers.get("failed_layers", []):
            stack_layers.setdefault("failed_layers", []).append("control")
    if safety_doctrine["overrides"]["risk_to_high"]:
        final["risk_level"] = "high"
    # Apply doctrine priority root cause
    if safety_doctrine.get("priority_root_cause"):
        final["root_cause"] = safety_doctrine["priority_root_cause"]
    # ── Contributing Factors (normalizes root_cause to AV layer; extracts context) ─
    cf_result = extract_contributing_factors(final, police_text, vehicle_text, stack_layers, safety_doctrine)
    final["root_cause"] = cf_result["root_cause"]
    final["contributing_factors"] = cf_result["contributing_factors"]
    liability   = compute_liability(final, police_text, vehicle_text, conflict_score, stack_layers, safety_doctrine)
    # Contributing factors reduce confidence (they don't change party)
    if cf_result["contributing_factors"]:
        env_cf  = sum(1 for c in cf_result["contributing_factors"] if c["category"] == "environment")
        hum_cf  = sum(1 for c in cf_result["contributing_factors"] if c["category"] == "human_behavior")
        penalty = min(0.10, env_cf * 0.03 + hum_cf * 0.03)
        liability["confidence"] = round(max(0.05, liability["confidence"] - penalty), 2)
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
        all_policy_rules, validation, stack_layers, safety_doctrine, cf_result,
    )
    causal_chain = build_causal_chain(final, police_text, vehicle_text, stack_layers, safety_doctrine, cf_result)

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
        "safety_doctrine": safety_doctrine,
        "cf_result":        cf_result,
        "inferred_report":  inferred_report,
        "analysis_mode":    "single" if single_source_mode else "dual",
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
    stack_layers    = r.get("stack_layers")
    safety_doctrine = r.get("safety_doctrine")
    cf_result       = r.get("cf_result")
    inferred_report = r.get("inferred_report")
    analysis_mode   = r.get("analysis_mode", "dual")

    FIELDS = ["collision_type", "risk_level", "root_cause", "confidence"]
    LABELS = {
        "collision_type": "Collision Type", "risk_level": "Risk Level",
        "root_cause": "Root Cause", "confidence": "Confidence"
    }
    conflict_fields = {c[1] for c in conflicts}

    # ── INFERRED SYSTEM REPORT (single-source mode only) ─────────────────────
    if analysis_mode == "single" and inferred_report:
        st.divider()
        st.subheader("📋 Inferred System Behavior")

        _inf = inferred_report
        _conf      = _inf.get("confidence", "medium")
        _conf_rsn  = _inf.get("confidence_reasoning", "")
        _inf_basis = _inf.get("inference_basis", [])
        _inf_count = _inf.get("inference_count", 0)
        _inf_text  = _inf.get("inferred_text", "")

        # Confidence badge
        _conf_styles = {
            "high":   ("#1b5e20", "#e8f5e9", "🟢", "High Confidence"),
            "medium": ("#b8520a", "#fff3e0", "🟡", "Medium Confidence"),
            "low":    ("#8B0000", "#ffe4e1", "🔴", "Low Confidence"),
        }
        _cc, _cbg, _cicon, _clabel = _conf_styles.get(_conf, ("#555", "#f5f5f5", "⚪", "Unknown"))

        _inf_col1, _inf_col2 = st.columns([3, 1])
        with _inf_col1:
            st.markdown(
                f"<div style='background:#e8f4fd;border-left:5px solid #1565c0;"
                f"border-radius:6px;padding:10px 16px;margin-bottom:8px'>"
                f"<div style='font-size:0.72rem;font-weight:600;color:#1565c0;letter-spacing:0.05em'>"
                f"INFERRED SYSTEM REPORT — SINGLE-SOURCE MODE</div>"
                f"<div style='font-size:0.88rem;color:#333;margin-top:4px'>"
                f"Generated from narrative using traffic logic only. "
                f"No sensor values assumed. All statements tagged <strong>[Inferred]</strong>. "
                f"Actual system logs may differ from these inferences.</div></div>",
                unsafe_allow_html=True,
            )
        with _inf_col2:
            st.markdown(
                f"<div style='background:{_cbg};border:2px solid {_cc};"
                f"border-radius:8px;padding:10px;text-align:center;margin-bottom:8px'>"
                f"<div style='font-size:1.5rem'>{_cicon}</div>"
                f"<div style='font-size:0.75rem;font-weight:700;color:{_cc}'>{_clabel}</div>"
                f"<div style='font-size:0.68rem;color:{_cc}'>{_inf_count} statements</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if _conf_rsn:
            st.markdown(
                f"<div style='background:#fafafa;border:1px solid #e0e0e0;"
                f"border-radius:4px;padding:8px 12px;font-size:0.82rem;color:#555;margin-bottom:10px'>"
                f"🧠 <strong>Confidence Reasoning:</strong> {_conf_rsn}</div>",
                unsafe_allow_html=True,
            )

        # Render inferred text with [Inferred] tags highlighted
        st.markdown("**Inferred Vehicle System Behavior:**")
        _inf_html_parts: list[str] = []
        for _line in _inf_text.splitlines():
            _stripped = _line.strip()
            if not _stripped:
                continue
            if _stripped.startswith("[Inferred]"):
                _body = _stripped[len("[Inferred]"):].strip()
                _inf_html_parts.append(
                    f"<div style='display:flex;gap:8px;align-items:flex-start;"
                    f"margin-bottom:6px;padding:6px 10px;background:#f0f7ff;"
                    f"border-left:3px solid #1565c0;border-radius:0 4px 4px 0'>"
                    f"<span style='background:#1565c0;color:white;font-size:0.65rem;"
                    f"font-weight:700;padding:2px 6px;border-radius:3px;white-space:nowrap;"
                    f"margin-top:2px'>INFERRED</span>"
                    f"<span style='font-size:0.85rem;color:#333'>{_body}</span></div>"
                )
            else:
                _inf_html_parts.append(
                    f"<div style='font-size:0.84rem;color:#666;padding:4px 10px'>{_stripped}</div>"
                )
        if _inf_html_parts:
            st.markdown(
                "<div style='border:1px solid #e0e0e0;border-radius:6px;padding:10px 8px;background:white'>"
                + "\n".join(_inf_html_parts)
                + "</div>",
                unsafe_allow_html=True,
            )

        # Inference basis expander
        if _inf_basis:
            with st.expander("📐 Traffic Logic Rules Used for Inference"):
                st.markdown(
                    "These traffic law and AV safety principles formed the basis of the inferred system report:"
                )
                for _b in _inf_basis:
                    st.markdown(f"- {_b}")

        # Disclaimer
        st.markdown(
            "<div style='background:#fff9c4;border-left:4px solid #f9a825;"
            "border-radius:4px;padding:8px 12px;font-size:0.8rem;color:#5c4000;margin-top:8px'>"
            "⚠️ <strong>Investigator Notice:</strong> This vehicle system report was <strong>inferred</strong> "
            "from narrative sources using traffic logic only. It does not represent actual system telemetry, "
            "sensor logs, or engineering data. All inferred statements should be treated as hypotheses "
            "pending verification against actual system records."
            "</div>",
            unsafe_allow_html=True,
        )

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

    # ── CONTRIBUTING FACTORS ──────────────────────────────────────────────────
    st.divider()
    st.subheader("🔗 Root Cause & Contributing Factors")

    _cf_list      = final.get("contributing_factors", [])
    _cf_rc        = final.get("root_cause", "unclear")
    _cf_rc_label  = ROOT_CAUSE_LABELS.get(_cf_rc, _cf_rc.replace("_", " ").title())
    _cf_changed   = (cf_result or {}).get("root_cause_changed", False)
    _cf_orig_rc   = (cf_result or {}).get("original_root_cause", _cf_rc)
    _cf_orig_label = ROOT_CAUSE_LABELS.get(_cf_orig_rc, _cf_orig_rc.replace("_", " ").title())

    # Primary root cause banner
    _rc_bg    = "#e3f2fd"
    _rc_color = "#0d47a1"
    _rc_icon  = {"perception": "👁️", "prediction": "🔮", "planning": "🧠",
                  "planning/prediction": "🧠", "control": "🔧"}.get(_cf_rc, "🔍")
    st.markdown(
        f"<div style='background:{_rc_bg};border-left:5px solid {_rc_color};"
        f"border-radius:6px;padding:12px 18px;margin-bottom:10px'>"
        f"<div style='font-size:0.72rem;font-weight:600;color:{_rc_color};letter-spacing:0.05em'>"
        f"PRIMARY ROOT CAUSE (AV SYSTEM LAYER)</div>"
        f"<div style='font-size:1.2rem;font-weight:700;color:{_rc_color};margin:4px 0 2px'>"
        f"{_rc_icon} {_cf_rc_label} Failure</div>"
        f"<div style='font-size:0.82rem;color:#1565c0'>"
        f"Root cause is always an AV system layer — environment and human behavior "
        f"appear as contributing factors only.</div></div>",
        unsafe_allow_html=True,
    )

    # Reclassification notice
    if _cf_changed:
        st.markdown(
            f"<div style='background:#fff8e1;border-left:4px solid #f9a825;"
            f"border-radius:4px;padding:8px 14px;margin-bottom:10px;font-size:0.84rem'>"
            f"🔄 <strong>Root cause reclassified:</strong> The AI initially classified the root cause as "
            f"<strong>{_cf_orig_label}</strong>. Because an AV stack layer failure was detected, "
            f"this has been corrected to <strong>{_cf_rc_label} failure</strong>. "
            f"<em>{_cf_orig_label} has been moved to Contributing Factors below.</em></div>",
            unsafe_allow_html=True,
        )

    # Contributing factors list
    if _cf_list:
        _cf_env_items   = [c for c in _cf_list if c["category"] == "environment"]
        _cf_human_items = [c for c in _cf_list if c["category"] == "human_behavior"]

        _cf_col1, _cf_col2 = st.columns(2) if (_cf_env_items and _cf_human_items) else (st.container(), None)

        def _render_cf_group(container, items: list[dict], title: str, color: str, bg: str) -> None:
            container.markdown(
                f"<div style='font-weight:700;font-size:0.9rem;color:{color};"
                f"margin:8px 0 6px'>{title}</div>",
                unsafe_allow_html=True,
            )
            for item in items:
                container.markdown(
                    f"<div style='background:{bg};border-left:3px solid {color};"
                    f"border-radius:4px;padding:6px 12px;margin-bottom:5px;font-size:0.84rem;color:#333'>"
                    f"{item['icon']} {item['detail']}"
                    f"<span style='font-size:0.7rem;color:{color};margin-left:8px;font-style:italic'>"
                    f"(contributing factor — not primary cause)</span></div>",
                    unsafe_allow_html=True,
                )

        if _cf_env_items and _cf_human_items:
            with _cf_col1:
                _render_cf_group(_cf_col1, _cf_env_items, "🌧️ Environment", "#1565c0", "#e3f2fd")
            with _cf_col2:
                _render_cf_group(_cf_col2, _cf_human_items, "🧑 Human Behavior", "#6a1b9a", "#f3e5f5")
        elif _cf_env_items:
            _render_cf_group(st, _cf_env_items, "🌧️ Environmental Contributing Factors", "#1565c0", "#e3f2fd")
        elif _cf_human_items:
            _render_cf_group(st, _cf_human_items, "🧑 Human Behavior Contributing Factors", "#6a1b9a", "#f3e5f5")

        # Doctrine note
        st.markdown(
            "<div style='background:#fafafa;border:1px solid #e0e0e0;"
            "border-radius:4px;padding:8px 12px;margin-top:10px;font-size:0.8rem;color:#555'>"
            "⚖️ <strong>Investigation Principle:</strong> Contributing factors influence confidence levels "
            "but do <em>not</em> override the primary root cause or change the liable party. "
            "They are recorded for completeness and context.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='background:#f1f8e9;border-left:4px solid #558b2f;"
            "border-radius:4px;padding:10px 14px;font-size:0.85rem;color:#33691e'>"
            "✅ <strong>No contributing factors identified.</strong> "
            "The primary root cause is self-contained — no environmental or human behavior "
            "context was detected that would add secondary influence.</div>",
            unsafe_allow_html=True,
        )

    # ── SAFETY DOCTRINE VIOLATIONS ────────────────────────────────────────────
    st.divider()
    st.subheader("🛡️ Safety Doctrine & Right-of-Way")

    if safety_doctrine:
        _viols = safety_doctrine.get("violations", [])
        _row_viols = safety_doctrine.get("right_of_way_violations", [])
        _av_violated = safety_doctrine.get("av_violated_doctrine", False)

        # Summary banner
        if _av_violated:
            _crit_count = safety_doctrine.get("critical_count", 0)
            _banner_color = "#8B0000" if _crit_count > 0 else "#b8520a"
            _banner_bg    = "#ffe4e1" if _crit_count > 0 else "#fff3e0"
            st.markdown(
                f"<div style='background:{_banner_bg};border-left:5px solid {_banner_color};"
                f"border-radius:6px;padding:10px 16px;margin-bottom:12px'>"
                f"<span style='font-size:1.1rem;font-weight:700;color:{_banner_color}'>"
                f"⛔ {len(_viols)} Doctrine Violation(s) Detected</span>"
                f"<span style='font-size:0.85rem;color:{_banner_color};margin-left:12px'>"
                f"({_crit_count} critical) — AV Safety Doctrine Has Been Violated</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='background:#e8f5e9;border-left:5px solid #2e7d32;"
                "border-radius:6px;padding:10px 16px;margin-bottom:12px'>"
                "<span style='font-size:1rem;font-weight:600;color:#1b5e20'>"
                "✅ No Safety Doctrine Violations Detected</span>"
                "<span style='font-size:0.85rem;color:#388e3c;margin-left:12px'>"
                "AV behavior is consistent with mandated safety principles.</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        # Signal flags summary row
        _flags = [
            ("VRU Involved",       safety_doctrine.get("vru_involved",         False), "🚸", "#e53935"),
            ("Unknown Object",     safety_doctrine.get("unknown_object",        False), "❓", "#f57c00"),
            ("Low-Conf Class",     safety_doctrine.get("low_confidence_class",  False), "🔬", "#fb8c00"),
            ("Continued Motion",   safety_doctrine.get("continued_motion",      False), "🚨", "#c62828"),
            ("Turning-VRU Conflict", safety_doctrine.get("turning_vru_conflict", False), "↩️",  "#6a1b9a"),
        ]
        _flag_cols = st.columns(len(_flags))
        for _fc, (_flabel, _fval, _ficon, _fcolor) in zip(_flag_cols, _flags):
            _fg  = _fcolor if _fval else "#9e9e9e"
            _bg  = "#fff8e1" if _fval else "#f5f5f5"
            _border = _fcolor if _fval else "#e0e0e0"
            _fc.markdown(
                f"<div style='background:{_bg};border:1px solid {_border};"
                f"border-radius:6px;padding:8px 6px;text-align:center'>"
                f"<div style='font-size:1.3rem'>{_ficon}</div>"
                f"<div style='font-size:0.72rem;font-weight:600;color:{_fg}'>{_flabel}</div>"
                f"<div style='font-size:0.9rem;font-weight:700;color:{_fg}'>"
                f"{'YES' if _fval else 'No'}</div></div>",
                unsafe_allow_html=True,
            )

        # Per-violation cards
        if _viols:
            st.markdown(
                "<p style='margin:16px 0 8px 0;font-weight:600;font-size:0.95rem'>"
                "Violation Details</p>",
                unsafe_allow_html=True,
            )
            _sev_colors = {
                "critical": ("#8B0000", "#ffe4e1", "🔴"),
                "major":    ("#b8520a", "#fff3e0", "🟠"),
                "minor":    ("#5c5c00", "#fffff0", "🟡"),
            }
            for _v in _viols:
                _sev = _v.get("severity", "minor")
                _sc, _sbg, _sbullet = _sev_colors.get(_sev, ("#444", "#f9f9f9", "⚪"))
                with st.expander(
                    f"{_v['icon']} {_v['rule']}  —  "
                    f"{_sbullet} {_sev.upper()} · Layer: {_v['layer_affected'].upper()}",
                    expanded=(_sev == "critical"),
                ):
                    st.markdown(
                        f"<div style='background:{_sbg};border-left:4px solid {_sc};"
                        f"border-radius:4px;padding:10px 14px;font-size:0.88rem;color:#333'>"
                        f"{_v['detail']}</div>",
                        unsafe_allow_html=True,
                    )

        # Right-of-way violations
        if _row_viols:
            st.markdown(
                "<p style='margin:14px 0 6px 0;font-weight:600;font-size:0.9rem'>"
                "🚦 Right-of-Way Rules</p>",
                unsafe_allow_html=True,
            )
            for _rv in _row_viols:
                st.markdown(
                    f"<div style='background:#fce4ec;border-left:4px solid #c62828;"
                    f"border-radius:4px;padding:8px 12px;font-size:0.84rem;"
                    f"color:#333;margin-bottom:6px'>{_rv}</div>",
                    unsafe_allow_html=True,
                )

        # Doctrine precedence note
        if _av_violated:
            st.markdown(
                "<div style='background:#f3e5f5;border-left:4px solid #6a1b9a;"
                "border-radius:4px;padding:8px 12px;font-size:0.82rem;"
                "color:#4a148c;margin-top:10px'>"
                "⚖️ <strong>Doctrine Precedence:</strong> AV system failures always supersede "
                "human behavior as root cause. When the AV violated safety doctrine, "
                "human error is at most a <em>contributing factor</em>, never the primary cause."
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("Safety doctrine analysis not available for this result.")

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
        for step_i, item in enumerate(decision_trace, 1):
            is_conclusion = step_i == len(decision_trace)
            step_color = "#d62728" if is_conclusion else "#1f77b4"
            with st.container(border=True):
                col_num, col_body = st.columns([1, 11])
                col_num.markdown(
                    f"<div style='font-size:1.3rem;font-weight:700;color:{step_color};text-align:center'>"
                    f"{item['icon']}<br><small style='font-size:0.7rem'>Step {step_i}</small></div>",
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
