import streamlit as st
import openai
import json
import os
import copy

st.set_page_config(page_title="AV Incident Analyzer", page_icon="🚗", layout="centered")

st.title("🚗 AV Incident Analyzer")
st.caption("Safety Decision Support System — AI analysis + policy rule enforcement")

api_key = os.environ.get("OPENAI_API_KEY", "")

if not api_key:
    st.error("No OpenAI API key found. Please set the OPENAI_API_KEY secret.")
    st.stop()

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


def apply_policy_rules(ai_result: dict, description: str) -> tuple[dict, list[str]]:
    """Apply rule-based overrides on top of AI output. Returns adjusted result and list of triggered rules."""
    result = copy.deepcopy(ai_result)
    triggered = []

    collision_type = result.get("collision_type", "").lower()
    root_cause = result.get("root_cause", "").lower()
    risk = result.get("risk_level", "low")
    desc_lower = description.lower()

    # Rule 1: Pedestrian involvement → minimum "medium"
    if "pedestrian" in collision_type or "pedestrian" in desc_lower:
        if RISK_ORDER.get(risk, 0) < RISK_ORDER["medium"]:
            result["risk_level"] = "medium"
            triggered.append("Pedestrian involvement detected — risk level raised to at least **medium**.")

    # Rule 2: Dragging, run over, or secondary impact → force "high"
    severe_keywords = ["drag", "run over", "secondary impact"]
    for kw in severe_keywords:
        if kw in desc_lower:
            if RISK_ORDER.get(result["risk_level"], 0) < RISK_ORDER["high"]:
                result["risk_level"] = "high"
                triggered.append(f'Keyword "{kw}" detected — risk level escalated to **high**.')
            break

    # Rule 3: Hazard detected but no response → root_cause must be "planning"
    hazard_detected = any(p in desc_lower for p in [
        "detected", "sensor", "lidar", "radar", "camera", "saw", "identified"
    ])
    no_response = any(p in desc_lower for p in [
        "failed to brake", "did not brake", "no braking", "failed to stop",
        "did not stop", "failed to respond", "no response", "did not respond",
        "failed to avoid", "did not avoid"
    ])
    if hazard_detected and no_response and root_cause not in ("planning", "control"):
        result["root_cause"] = "planning"
        triggered.append(
            "Hazard was detected but system failed to respond — root cause overridden to **planning**."
        )

    return result, triggered


def risk_badge(risk: str) -> str:
    return {"low": "🟢 Low", "medium": "🟡 Medium", "high": "🔴 High"}.get(risk, f"⚪ {risk}")


incident_text = st.text_area(
    "Incident Description",
    placeholder=(
        "e.g. The autonomous vehicle was traveling at 35 mph on a wet road when the "
        "lidar sensors detected a pedestrian crossing but failed to brake in time."
    ),
    height=160,
)

if st.button("Analyze Incident", type="primary", disabled=not incident_text.strip()):
    with st.spinner("Running AI analysis..."):
        try:
            client = openai.OpenAI(api_key=api_key)

            system_prompt = (
                "You are an expert in autonomous vehicle safety analysis. "
                "Given an incident description, return ONLY a valid JSON object with these exact fields:\n"
                "- collision_type (string): brief label for the type of collision\n"
                "- risk_level (string): one of 'low', 'medium', 'high'\n"
                "- root_cause (string): one of 'perception', 'planning', 'human', 'environment'\n"
                "- confidence (number): a value between 0 and 1\n"
                "- reasoning (string): 1-2 sentences explaining the analysis\n\n"
                "Return ONLY the JSON object, no markdown, no explanation."
            )

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": incident_text.strip()},
                ],
                temperature=0.2,
            )

            raw = response.choices[0].message.content.strip()
            ai_result = json.loads(raw)

        except json.JSONDecodeError:
            st.error("The model returned an unexpected format. Please try again.")
            st.code(raw, language="text")
            st.stop()
        except openai.AuthenticationError:
            st.error("Invalid OpenAI API key. Please check your OPENAI_API_KEY secret.")
            st.stop()
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.stop()

    # Apply policy rules
    final_result, triggered_rules = apply_policy_rules(ai_result, incident_text)
    rules_fired = len(triggered_rules) > 0

    st.divider()

    # ── FINAL DECISION ──────────────────────────────────────────────────────────
    if rules_fired:
        st.subheader("✅ Final Decision  ·  Policy-Adjusted")
        for msg in triggered_rules:
            st.warning(f"⚡ Rule override — {msg}", icon=None)
    else:
        st.subheader("✅ Final Decision  ·  AI Output Accepted")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Collision Type", final_result.get("collision_type", "—"))
    col2.metric("Risk Level", risk_badge(final_result.get("risk_level", "—")))
    col3.metric("Root Cause", final_result.get("root_cause", "—").capitalize())
    col4.metric("Confidence", f"{int(final_result.get('confidence', 0) * 100)}%")

    st.info(final_result.get("reasoning", "No reasoning provided."))

    # ── AI ORIGINAL OUTPUT ──────────────────────────────────────────────────────
    st.divider()
    with st.expander("🤖 Raw AI Output (before policy rules)", expanded=rules_fired):
        if rules_fired:
            changes = []
            if ai_result.get("risk_level") != final_result.get("risk_level"):
                changes.append(
                    f"Risk level: **{risk_badge(ai_result['risk_level'])}** → **{risk_badge(final_result['risk_level'])}**"
                )
            if ai_result.get("root_cause") != final_result.get("root_cause"):
                changes.append(
                    f"Root cause: **{ai_result['root_cause']}** → **{final_result['root_cause']}**"
                )
            if changes:
                st.caption("Fields overridden by policy rules:")
                for c in changes:
                    st.markdown(f"- {c}")

        col1b, col2b, col3b, col4b = st.columns(4)
        col1b.metric("Collision Type", ai_result.get("collision_type", "—"))
        col2b.metric("Risk Level", risk_badge(ai_result.get("risk_level", "—")))
        col3b.metric("Root Cause", ai_result.get("root_cause", "—").capitalize())
        col4b.metric("Confidence", f"{int(ai_result.get('confidence', 0) * 100)}%")

        st.json(ai_result)
