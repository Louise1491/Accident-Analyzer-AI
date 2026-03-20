import streamlit as st
import openai
import json
import os
import copy

st.set_page_config(
    page_title="AV Incident Investigation System",
    page_icon="🚔",
    layout="wide",
)

st.title("🚔 AV Incident Investigation System")
st.caption("Multi-source analysis · Policy rule enforcement · Conflict detection")

api_key = os.environ.get("OPENAI_API_KEY", "")
if not api_key:
    st.error("No OpenAI API key found. Please set the OPENAI_API_KEY secret.")
    st.stop()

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


def compute_conflict(r1: dict, r2: dict) -> tuple[int, list[str]]:
    """Returns conflict score (0-2) and list of conflict descriptions."""
    conflicts = []

    def norm(s: str) -> str:
        return s.strip().lower()

    # collision_type: major if completely different words
    ct1 = norm(r1.get("collision_type", ""))
    ct2 = norm(r2.get("collision_type", ""))
    if ct1 != ct2:
        w1 = set(ct1.split())
        w2 = set(ct2.split())
        overlap = w1 & w2
        if not overlap:
            conflicts.append(("major", "collision_type", ct1, ct2))
        else:
            conflicts.append(("minor", "collision_type", ct1, ct2))

    rc1 = norm(r1.get("root_cause", ""))
    rc2 = norm(r2.get("root_cause", ""))
    if rc1 != rc2:
        conflicts.append(("major", "root_cause", rc1, rc2))

    rl1 = norm(r1.get("risk_level", ""))
    rl2 = norm(r2.get("risk_level", ""))
    if rl1 != rl2:
        diff = abs(RISK_ORDER.get(rl1, 0) - RISK_ORDER.get(rl2, 0))
        severity = "major" if diff > 1 else "minor"
        conflicts.append((severity, "risk_level", rl1, rl2))

    has_major = any(c[0] == "major" for c in conflicts)
    has_minor = any(c[0] == "minor" for c in conflicts)
    score = 2 if has_major else (1 if has_minor else 0)
    return score, conflicts


def risk_badge(risk: str) -> str:
    return {"low": "🟢 Low", "medium": "🟡 Medium", "high": "🔴 High"}.get(risk.lower(), f"⚪ {risk}")


def merge_results(r1: dict, r2: dict, conflict_score: int) -> dict:
    """Merge two results into a final decision, preferring higher risk."""
    merged = {}
    for key in ("collision_type", "root_cause", "risk_level", "reasoning"):
        merged[key] = r1.get(key, r2.get(key, ""))

    # Take the higher risk level
    rl1 = r1.get("risk_level", "low")
    rl2 = r2.get("risk_level", "low")
    merged["risk_level"] = rl1 if RISK_ORDER.get(rl1, 0) >= RISK_ORDER.get(rl2, 0) else rl2

    # Average confidence, then penalize by conflict
    avg_conf = (r1.get("confidence", 0) + r2.get("confidence", 0)) / 2
    penalty = {0: 0.0, 1: 0.1, 2: 0.2}.get(conflict_score, 0)
    merged["confidence"] = max(0.0, round(avg_conf - penalty, 2))

    return merged


# ── INPUT SECTION ──────────────────────────────────────────────────────────────
st.subheader("📋 Incident Reports")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**🗂 Police Report**")
    police_text = st.text_area(
        "police_report",
        label_visibility="collapsed",
        placeholder=(
            "e.g. Officers arrived at the scene at 14:32. The AV struck a pedestrian "
            "in the crosswalk. Driver reported the system gave no warning before impact. "
            "Road conditions were dry and visibility was clear."
        ),
        height=200,
        key="police",
    )

with col_right:
    st.markdown("**🖥 Vehicle System Report**")
    vehicle_text = st.text_area(
        "vehicle_report",
        label_visibility="collapsed",
        placeholder=(
            "e.g. System log shows lidar detected obstruction at 2.1s before impact. "
            "Emergency braking was triggered but deceleration was insufficient. "
            "Sensor fusion pipeline flagged a latency spike of 340ms prior to event."
        ),
        height=200,
        key="vehicle",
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

    # Apply policy rules to each
    police_adj, police_rules = apply_policy_rules(police_raw, police_text)
    vehicle_adj, vehicle_rules = apply_policy_rules(vehicle_raw, vehicle_text)

    # Use policy-adjusted results for conflict + merge
    conflict_score, conflicts = compute_conflict(police_adj, vehicle_adj)
    final = merge_results(police_adj, vehicle_adj, conflict_score)
    final, final_rules = apply_policy_rules(final, police_text + " " + vehicle_text)

    # ── SOURCE COMPARISON ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔎 Source Comparison")

    FIELDS = ["collision_type", "risk_level", "root_cause", "confidence"]
    LABELS = {"collision_type": "Collision Type", "risk_level": "Risk Level",
               "root_cause": "Root Cause", "confidence": "Confidence"}

    conflict_fields = {c[1] for c in conflicts}

    header_cols = st.columns([2, 3, 3, 1])
    header_cols[0].markdown("**Field**")
    header_cols[1].markdown("**🗂 Police Report**")
    header_cols[2].markdown("**🖥 Vehicle Report**")
    header_cols[3].markdown("**Status**")

    for field in FIELDS:
        v1 = police_adj.get(field, "—")
        v2 = vehicle_adj.get(field, "—")

        if field == "risk_level":
            display1 = risk_badge(str(v1))
            display2 = risk_badge(str(v2))
        elif field == "confidence":
            display1 = f"{int(float(v1) * 100)}%"
            display2 = f"{int(float(v2) * 100)}%"
        else:
            display1 = str(v1).capitalize()
            display2 = str(v2).capitalize()

        is_conflict = field in conflict_fields
        severity = next((c[0] for c in conflicts if c[1] == field), None)
        status = ("🔴 Major" if severity == "major" else "🟡 Minor") if is_conflict else "✅ Match"

        row = st.columns([2, 3, 3, 1])
        row[0].markdown(f"**{LABELS[field]}**")
        row[1].markdown(display1)
        row[2].markdown(display2)
        row[3].markdown(status)

    # ── CONFLICT SCORE ──────────────────────────────────────────────────────────
    st.divider()
    score_label = {0: "✅ No Conflict", 1: "🟡 Minor Differences", 2: "🔴 Major Conflict"}
    score_color = {0: "success", 1: "warning", 2: "error"}

    st.subheader(f"Conflict Score: {conflict_score}/2 — {score_label[conflict_score]}")

    if conflicts:
        for severity, field, v1, v2 in conflicts:
            icon = "🔴" if severity == "major" else "🟡"
            st.markdown(f"{icon} **{LABELS.get(field, field)}**: `{v1}` vs `{v2}`")

    # ── POLICY RULE OVERRIDES ───────────────────────────────────────────────────
    all_rules = list(dict.fromkeys(police_rules + vehicle_rules + final_rules))
    if all_rules:
        with st.expander("⚡ Policy Rule Overrides Applied", expanded=True):
            for r in all_rules:
                st.warning(r, icon=None)

    # ── FINAL DECISION ──────────────────────────────────────────────────────────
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
        "Confidence",
        f"{conf_pct}%",
        delta=f"-{int({1: 10, 2: 20}.get(conflict_score, 0))}% conflict penalty" if conflict_score > 0 else None,
        delta_color="inverse",
    )

    st.info(final.get("reasoning", ""))

    # ── RAW AI OUTPUTS ──────────────────────────────────────────────────────────
    st.divider()
    with st.expander("📄 Raw AI Outputs"):
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**🗂 Police Report (AI)**")
            st.json(police_raw)
        with rc2:
            st.markdown("**🖥 Vehicle Report (AI)**")
            st.json(vehicle_raw)
