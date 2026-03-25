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
    "perception": "Perception", "planning": "Planning",
    "human": "Human", "environment": "Environment",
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


def compute_liability(final: dict, police_text: str, vehicle_text: str, conflict_score: int) -> dict:
    root_cause = final.get("root_cause", "").lower()
    combined = (police_text + " " + vehicle_text).lower()
    party = "unclear"
    rules_fired = []
    reasoning_parts = []

    av_failed_detect = root_cause == "perception" or any(k in combined for k in [
        "failed to detect", "did not detect", "sensor failure", "missed",
        "lidar failed", "radar failed", "camera failed", "blind spot"
    ])
    av_detected_no_response = root_cause == "planning" or any(k in combined for k in [
        "detected but", "saw but", "identified but", "failed to brake",
        "failed to stop", "insufficient braking", "delayed response",
        "response time", "latency", "planning failure"
    ])
    human_caused = root_cause == "human" or any(k in combined for k in [
        "driver error", "human error", "driver failed", "ran red light",
        "wrong lane", "intoxicated", "distracted driver", "speeding",
        "jaywalking", "darted", "sudden movement", "unpredictable"
    ])
    av_failed_mitigate = any(k in combined for k in [
        "failed to mitigate", "could have avoided", "av failed", "system failed",
        "emergency brake", "emergency braking", "did not respond", "no response"
    ])
    human_unpredictable = any(k in combined for k in [
        "unpredictable", "darted", "sudden", "unexpected", "erratic",
        "jaywalking", "wrong way", "without warning"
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
) -> list[dict]:
    """
    Build a step-by-step reasoning chain from observed facts → liability conclusion.
    Each step now carries an `evidence` list of {source, quote} dicts drawn
    directly from the police and vehicle-system reports.
    Returns a list of {step, label, detail, icon, evidence} dicts.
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

    # ── Step 4 — Sensor / Perception Status ─────────────────────────────────
    perception_fail_kws = ["failed to detect", "did not detect", "sensor failure", "missed",
                           "blind spot", "lidar failed", "radar failed", "camera failed"]
    perception_ok_kws   = ["detected", "lidar detected", "radar detected", "camera detected",
                           "sensor detected", "identified", "saw the", "flagged"]
    perception_fail = any(k in combined for k in perception_fail_kws)
    perception_ok   = any(k in combined for k in perception_ok_kws)
    if perception_fail:
        perc_detail = "Sensor/perception layer **failed to detect** the hazard, indicating a fundamental input failure."
        perc_ev_kws = perception_fail_kws
    elif perception_ok:
        perc_detail = "Sensors **successfully detected** the hazard before impact — perception layer functioned."
        perc_ev_kws = perception_ok_kws
    else:
        perc_detail = "Perception layer status inconclusive from available evidence."
        perc_ev_kws = perception_fail_kws + perception_ok_kws
    trace.append({
        "step": 4, "icon": "👁️",
        "label": "Perception Layer",
        "detail": perc_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, perc_ev_kws),
    })

    # ── Step 5 — Planning & Control Response ────────────────────────────────
    resp_fail_kws = ["failed to brake", "did not brake", "failed to stop", "no response",
                     "failed to respond", "latency", "delayed", "insufficient braking",
                     "planning failure", "did not respond"]
    resp_ok_kws   = ["braked", "brake applied", "emergency brake activated",
                     "decelerated", "responded", "evasive action"]
    response_fail = any(k in combined for k in resp_fail_kws)
    response_ok   = any(k in combined for k in resp_ok_kws)
    if response_fail:
        resp_detail = "Planning/control layer **failed to execute** an adequate response despite available time or data."
        resp_ev_kws = resp_fail_kws
    elif response_ok:
        resp_detail = "System attempted a response (e.g. braking), but execution was **insufficient to prevent impact**."
        resp_ev_kws = resp_ok_kws
    else:
        resp_detail = "Planning/control layer response could not be confirmed from available evidence."
        resp_ev_kws = resp_fail_kws + resp_ok_kws
    trace.append({
        "step": 5, "icon": "🧠",
        "label": "Planning & Control Response",
        "detail": resp_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, resp_ev_kws),
    })

    # ── Step 6 — Root Cause Determination ───────────────────────────────────
    rc_kw_map = {
        "perception":  ["sensor", "lidar", "radar", "camera", "detect", "missed", "blind spot",
                        "failed to detect", "perception"],
        "planning":    ["planning", "response", "brake", "decelerate", "decision", "latency",
                        "insufficient", "failed to stop", "failed to respond"],
        "human":       ["driver", "pedestrian", "cyclist", "jaywalking", "ran red", "speeding",
                        "intoxicated", "darted", "sudden", "wrong lane", "human"],
        "environment": ["rain", "fog", "wet", "visibility", "glare", "ice", "snow",
                        "dark", "night", "lighting", "road debris"],
    }
    rc_detail = {
        "perception":   "Root cause attributed to **perception failure** — system did not adequately sense the environment.",
        "planning":     "Root cause attributed to **planning failure** — system sensed the hazard but chose an inadequate action.",
        "human":        "Root cause attributed to **human behaviour** — driver or third-party actions directly caused or contributed to the incident.",
        "environment":  "Root cause attributed to **environmental factors** — conditions (road, weather, visibility) contributed beyond system design limits.",
    }.get(root_cause, f"Root cause classified as **{root_cause}**.")
    rc_ev_kws = rc_kw_map.get(root_cause, [root_cause])
    trace.append({
        "step": 6, "icon": "🔍",
        "label": "Root Cause Determination",
        "detail": rc_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, rc_ev_kws),
    })

    # ── Step 7 — Risk Level Assessment ──────────────────────────────────────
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
        "step": 7, "icon": "⚠️",
        "label": "Risk Level Assessment",
        "detail": risk_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, risk_kws),
    })

    # ── Step 8 — Policy Rule Overrides ───────────────────────────────────────
    # Evidence: search for the trigger keywords of any fired rules
    policy_ev_kws = ["pedestrian", "drag", "run over", "secondary impact", "hazard detected",
                     "no response", "speed", "alcohol"]
    if all_policy_rules:
        rules_str = "; ".join(all_policy_rules[:3])
        policy_detail = f"The following policy rules modified the raw AI output: {rules_str}"
    else:
        policy_detail = "No policy overrides were triggered — raw AI output accepted as-is."
        policy_ev_kws = []
    trace.append({
        "step": 8, "icon": "📏",
        "label": "Policy Rule Overrides",
        "detail": policy_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, policy_ev_kws) if policy_ev_kws else [],
    })

    # ── Step 9 — Source Conflict Assessment ─────────────────────────────────
    conflict_detail = {
        0: "Sources **fully agree** — no conflict detected. High confidence in merged output.",
        1: "Sources show **minor discrepancies** — confidence reduced by 10%. Human review recommended.",
        2: "Sources show **major conflict** — confidence significantly reduced. Automated decision withheld.",
    }.get(conflict_score, "")
    # Evidence: for conflict, surface quotes from each source about the key contested fields
    conflict_ev_kws = ["speed", "fault", "braked", "warning", "detected", "impact", "cause"]
    trace.append({
        "step": 9, "icon": "⚖️",
        "label": "Source Conflict Assessment",
        "detail": conflict_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, conflict_ev_kws) if conflict_score > 0 else [],
    })

    # ── Step 10 — Liability Rules Matched ────────────────────────────────────
    rules_fired = liability.get("rules_fired", [])
    # Derive evidence keywords from the rule names themselves
    rule_ev_kws: list[str] = []
    for r in rules_fired:
        rule_ev_kws += r.lower().split()
    rule_ev_kws = [w for w in rule_ev_kws if len(w) > 4]   # filter short stop-words
    if rules_fired:
        fired_str = "; ".join(rules_fired)
        rule_detail = f"Triggered: {fired_str}"
    else:
        rule_detail = "No specific liability rules matched — defaulting to unclear."
    trace.append({
        "step": 10, "icon": "📐",
        "label": "Liability Rules Matched",
        "detail": rule_detail,
        "evidence": _evidence_for_step(police_text, vehicle_text, rule_ev_kws) if rule_ev_kws else [],
    })

    # ── Step 11 — Consistency Validation ────────────────────────────────────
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
            # Surface evidence related to the contradiction topics
            val_ev_kws = ["confidence", "liability", "root cause", "risk", "perception",
                          "planning", "human", "unclear"]
        trace.append({
            "step": 11, "icon": val_icon,
            "label": "Consistency Validation",
            "detail": val_detail,
            "evidence": _evidence_for_step(police_text, vehicle_text, val_ev_kws),
        })
    else:
        trace.append({
            "step": 11, "icon": "✅",
            "label": "Consistency Validation",
            "detail": "Consistency check not performed.",
            "evidence": [],
        })

    # ── Step 12 — Liability Conclusion ───────────────────────────────────────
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
        "step": 12, "icon": "🎯",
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


def build_causal_chain(final: dict, police_text: str, vehicle_text: str) -> list[dict]:
    """
    Build a sequence-of-failure causal chain based on root cause and text signals.
    Returns list of {stage, label, description, active, terminal} dicts.
    """
    combined   = (police_text + " " + vehicle_text).lower()
    root_cause = final.get("root_cause", "unknown")
    risk_level = final.get("risk_level", "low")

    perception_ok = any(k in combined for k in [
        "detected", "lidar detected", "radar", "camera detected", "identified", "flagged", "sensor detected"
    ])
    perception_fail = any(k in combined for k in [
        "failed to detect", "did not detect", "missed", "sensor failure", "blind spot", "lidar failed"
    ])
    response_fail = any(k in combined for k in [
        "failed to brake", "did not brake", "failed to stop", "no response", "latency",
        "insufficient braking", "delayed", "planning failure"
    ])
    human_action = any(k in combined for k in [
        "driver", "pedestrian", "cyclist", "jaywalking", "ran red", "speeding",
        "intoxicated", "darted", "sudden", "wrong lane"
    ])
    env_factor = any(k in combined for k in [
        "wet road", "rain", "fog", "low visibility", "glare", "sun", "ice", "snow",
        "poor lighting", "night", "dark", "road debris"
    ])

    stages = []

    # Stage 0 — environment / precondition
    if env_factor:
        stages.append({
            "stage": "Environmental Condition",
            "description": "Adverse environmental conditions present (weather, lighting, road surface) that may have reduced system effectiveness.",
            "active": True, "terminal": False, "icon": "🌧️",
        })
    else:
        stages.append({
            "stage": "Environmental Condition",
            "description": "No significant environmental factors identified — nominal operating conditions assumed.",
            "active": False, "terminal": False, "icon": "🌤️",
        })

    # Stage 1 — human / third party action
    if human_action and root_cause == "human":
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "A human driver, pedestrian, or third party performed an action that initiated or directly contributed to the collision.",
            "active": True, "terminal": False, "icon": "🧑",
        })
    elif human_action:
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "Human presence or action detected in the incident environment — assessed as a contributing but not primary causal factor.",
            "active": True, "terminal": False, "icon": "🧑",
        })
    else:
        stages.append({
            "stage": "Human / Third-Party Action",
            "description": "No significant human causal action identified from available reports.",
            "active": False, "terminal": False, "icon": "🧑",
        })

    # Stage 2 — perception
    if perception_fail:
        stages.append({
            "stage": "Perception Failure",
            "description": "AV sensor stack failed to detect or correctly classify the hazard — the system was 'blind' to the threat.",
            "active": True, "terminal": root_cause == "perception", "icon": "👁️",
        })
    elif perception_ok:
        stages.append({
            "stage": "Perception (Succeeded)",
            "description": "Sensors correctly detected the hazard. Failure occurred downstream in the decision or control pipeline.",
            "active": False, "terminal": False, "icon": "👁️",
        })
    else:
        stages.append({
            "stage": "Perception (Status Unknown)",
            "description": "Insufficient data to confirm whether the perception layer functioned correctly.",
            "active": True, "terminal": False, "icon": "👁️",
        })

    # Stage 3 — planning
    if root_cause in ("planning", "perception") or response_fail:
        is_terminal = root_cause == "planning"
        stages.append({
            "stage": "Planning / Decision Failure",
            "description": (
                "The planning module either received corrupted input (perception failure upstream) or failed to select an adequate manoeuvre despite valid sensor data."
                if root_cause == "perception" else
                "Planning module selected an inadequate response — incorrect trajectory, insufficient deceleration, or wrong avoidance strategy."
            ),
            "active": True, "terminal": is_terminal, "icon": "🧠",
        })
    else:
        stages.append({
            "stage": "Planning / Decision",
            "description": "Planning layer not identified as a primary failure point in this incident.",
            "active": False, "terminal": False, "icon": "🧠",
        })

    # Stage 4 — control
    control_fail = any(k in combined for k in [
        "insufficient braking", "steering failed", "control failure", "actuator",
        "brake failure", "mechanical failure"
    ])
    if control_fail:
        stages.append({
            "stage": "Control / Actuation Failure",
            "description": "The control or actuation layer failed to physically execute the commanded response — braking, steering, or acceleration commands were not properly realized.",
            "active": True, "terminal": True, "icon": "🔧",
        })
    elif response_fail and root_cause != "planning":
        stages.append({
            "stage": "Control / Actuation",
            "description": "Control commands were issued but execution was insufficient to prevent the collision.",
            "active": True, "terminal": False, "icon": "🔧",
        })
    else:
        stages.append({
            "stage": "Control / Actuation",
            "description": "No specific control/actuation failure identified.",
            "active": False, "terminal": False, "icon": "🔧",
        })

    # Stage 5 — collision
    severity_note = {
        "high":   "High-severity impact — injuries, fatalities, or significant property damage reported.",
        "medium": "Medium-severity impact — notable damage or minor injuries.",
        "low":    "Low-severity impact — minor contact or property damage only.",
    }.get(risk_level, "")
    stages.append({
        "stage": "Collision",
        "description": severity_note,
        "active": True, "terminal": True, "icon": "💥",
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
    liability   = compute_liability(final, police_text, vehicle_text, conflict_score)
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
        final, liability, police_text, vehicle_text, conflict_score, all_policy_rules, validation
    )
    causal_chain = build_causal_chain(final, police_text, vehicle_text)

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
