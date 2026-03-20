import streamlit as st
import openai
import json
import os

st.set_page_config(page_title="AV Incident Analyzer", page_icon="🚗", layout="centered")

st.title("🚗 AV Incident Analyzer")
st.markdown("Paste an autonomous vehicle accident description below to get a structured AI analysis.")

api_key = os.environ.get("OPENAI_API_KEY", "")

if not api_key:
    st.error("No OpenAI API key found. Please set the OPENAI_API_KEY secret.")
    st.stop()

incident_text = st.text_area(
    "Incident Description",
    placeholder="e.g. The autonomous vehicle was traveling at 35 mph on a wet road when the lidar sensors failed to detect a stationary truck ahead. The vehicle did not brake in time and rear-ended the truck at low speed.",
    height=180,
)

if st.button("Analyze Incident", type="primary", disabled=not incident_text.strip()):
    with st.spinner("Analyzing incident..."):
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
            result = json.loads(raw)

            st.success("Analysis complete!")
            st.subheader("Analysis Result")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Collision Type", result.get("collision_type", "—"))
                st.metric("Root Cause", result.get("root_cause", "—").capitalize())
            with col2:
                risk = result.get("risk_level", "—")
                risk_color = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(risk, "⚪")
                st.metric("Risk Level", f"{risk_color} {risk.capitalize()}")
                confidence_pct = int(result.get("confidence", 0) * 100)
                st.metric("Confidence", f"{confidence_pct}%")

            st.subheader("Reasoning")
            st.info(result.get("reasoning", "No reasoning provided."))

            st.subheader("Raw JSON Output")
            st.json(result)

        except json.JSONDecodeError:
            st.error("The model returned an unexpected format. Please try again.")
            st.code(raw, language="text")
        except openai.AuthenticationError:
            st.error("Invalid OpenAI API key. Please check your OPENAI_API_KEY secret.")
        except Exception as e:
            st.error(f"An error occurred: {e}")
