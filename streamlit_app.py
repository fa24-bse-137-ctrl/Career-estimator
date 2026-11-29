# streamlit_app.py - Student Career Success Predictor (Streamlit web app)
# Technique: feature encoding + scaling in a pipeline -> machine learning models (placement, salary, employability, career field).
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Career Success Predictor", page_icon="🎓", layout="wide")
HERE = Path(__file__).parent

LABELS = {
    "Age": "Age", "Attendance_Percentage": "Attendance %", "Study_Hours_Per_Week": "Study hours / week",
    "CGPA": "CGPA (0-4)", "Programming_Skill": "Programming skill (1-10)", "Projects_Completed": "Projects completed",
    "Certifications": "Certifications", "Hackathons": "Hackathons", "Internships": "Internships",
    "Resume_Score": "Resume score (0-100)", "Communication_Skills": "Communication (1-10)", "Teamwork": "Teamwork (1-10)",
    "Problem_Solving": "Problem solving (1-10)", "Interview_Score": "Interview score (0-100)",
}
ORDER = {"University_Year": ["Freshman", "Sophomore", "Junior", "Senior"],
         "Academic_Performance": ["Poor", "Average", "Good", "Excellent"],
         "English_Proficiency": ["Basic", "Intermediate", "Advanced"]}
# "what-if" levers: (input, change, text)
LEVERS = [("Projects_Completed", 2, "Complete 2 more projects"), ("Internships", 1, "Do 1 more internship"),
          ("Certifications", 1, "Earn 1 more certification"), ("Hackathons", 2, "Join 2 more hackathons"),
          ("Interview_Score", 8, "Raise interview score by 8 points"), ("Resume_Score", 5, "Improve resume score by 5 points"),
          ("Programming_Skill", 1, "Level up programming skill by 1"), ("Problem_Solving", 1, "Improve problem solving by 1"),
          ("Communication_Skills", 1, "Improve communication by 1"), ("CGPA", 0.2, "Raise CGPA by 0.2"),
          ("GitHub_Profile", "Yes", "Build a GitHub profile"), ("LinkedIn_Profile", "Yes", "Create a LinkedIn profile"),
          ("Leadership_Experience", "Yes", "Take a leadership role")]
PRESETS = {"Average student": {}, "Strong student": dict(CGPA=3.7, Programming_Skill=9, Projects_Completed=12, Internships=5, Resume_Score=100,
                                                      Interview_Score=92, Problem_Solving=9, Communication_Skills=10, Certifications=4),
           "Weak student": dict(CGPA=2.2, Programming_Skill=4, Projects_Completed=2, Internships=1, Resume_Score=60,
                                Interview_Score=45, Problem_Solving=4, Communication_Skills=5, Certifications=0)}


@st.cache_resource(show_spinner="Loading the models...")
def load():
    models = {k: joblib.load(HERE / f"{k}_model.joblib") for k in ["placement", "salary", "employability", "field"]}
    return models, json.load(open(HERE / "model_info.json"))


def run(models, info, row):
    X = pd.DataFrame([row])[info["feature_order"]]
    p = float(models["placement"].predict_proba(X)[0, 1])
    sal = float(models["salary"].predict(X)[0])
    emp = float(models["employability"].predict(X)[0])
    fp = models["field"].predict_proba(X)[0]
    allowed = info["major_fields"].get(row["Major"])
    fields = [(c, q) for c, q in zip(models["field"].classes_, fp) if not allowed or c in allowed]
    tot = sum(q for _, q in fields) or 1
    fields = sorted(((c, q / tot * 100) for c, q in fields), key=lambda t: -t[1])
    return p, sal, emp, fields


def what_if(models, info, row, p):
    tips = []
    for f, d, label in LEVERS:
        r2 = dict(row)
        if isinstance(d, str):
            if row[f] == d:
                continue
            r2[f] = d
        else:
            r2[f] = min(info["numeric"][f][1], row[f] + d)
            if r2[f] == row[f]:
                continue
        gain = float(models["placement"].predict_proba(pd.DataFrame([r2])[info["feature_order"]])[0, 1]) - p
        if gain > 0.002:
            tips.append((label, gain * 100))
    return sorted(tips, key=lambda t: -t[1])[:4]


def main():
    models, info = load()
    st.title("🎓 Career Success Predictor")
    st.write("Enter a student profile. The models estimate the **chance of placement**, the **starting salary**, "
             "the **employability score** and the **likely career field**.")

    with st.sidebar:
        st.header("About")
        st.write("Feature encoding + scaling, then machine learning models trained on "
                 f"{info['n_students']:,} student records.")
        st.caption(f"Placement model: {info['model_name']}  \nAccuracy {info['placement']['accuracy']*100:.1f}% "
                   f"(always guessing 'Placed' gives {info['placement']['baseline_accuracy']*100:.1f}%), ROC-AUC {info['placement']['roc_auc']:.2f}.")
        st.warning("Salary and career field are only rough hints: in this dataset they are weakly predictable "
                   f"(salary R² {info['salary']['r2']:.2f}, typical error ≈ ${info['salary']['mae_usd']:,.0f}). "
                   "Results are statistical estimates, not guarantees.")
        st.caption("Nothing you enter is stored.")
        preset = st.selectbox("Load an example profile", list(PRESETS))

    # numbers and choices of the form (defaults = dataset medians, overridden by the chosen example)
    ranges = info["numeric"]
    tab_pred, tab_data, tab_model = st.tabs(["Predict", "Dataset insights", "Model details"])
    with tab_pred:
        with st.form("profile"):
            st.subheader("Student profile")
            row, cols = {}, st.columns(4)
            for i, c in enumerate(info["num"]):
                lo, hi, med = ranges[c]
                val = PRESETS[preset].get(c, med)
                with cols[i % 4]:
                    if c == "CGPA":
                        row[c] = st.number_input(LABELS[c], 0.0, 4.0, float(val), 0.01, key=f"{preset}-{c}")
                    else:
                        row[c] = float(st.number_input(LABELS[c], 0, int(max(hi, 10)), int(val), 1, key=f"{preset}-{c}"))
            for i, c in enumerate(info["cat"]):
                opts = ORDER.get(c, info["categorical"][c])
                default = {"Major": "Computer Science", "GitHub_Profile": "Yes", "LinkedIn_Profile": "Yes", "English_Proficiency": "Advanced",
                           "Academic_Performance": "Average", "University_Year": "Junior", "Leadership_Experience": "No"}.get(c, opts[0])
                with cols[(len(info["num"]) + i) % 4]:
                    row[c] = st.selectbox(c.replace("_", " "), opts, index=opts.index(default), key=f"{preset}-{c}")
            go = st.form_submit_button("Predict", type="primary")
        if go:
            p, sal, emp, fields = run(models, info, row)
            outlook = "High" if p >= .8 else "Moderate" if p >= .55 else "Low"
            st.subheader("Results")
            a, b, c3 = st.columns(3)
            a.metric("Placement probability", f"{p*100:.1f}%", f"{outlook} outlook", delta_color="off")
            b.metric("Estimated salary if placed", f"${round(sal/100)*100:,}")
            c3.metric("Employability score", f"{emp:.1f}")
            st.progress(min(int(p * 100), 100))
            if p < 0.60:
                st.warning("Low-to-moderate confidence: this profile sits near the boundary between placed and not placed.")
            l, r = st.columns(2)
            with l:
                st.markdown("**Likely career fields** (fields that fit the major)")
                st.bar_chart(pd.DataFrame(fields[:3], columns=["Field", "Probability (%)"]).set_index("Field"), horizontal=True)
            with r:
                st.markdown("**Best ways to improve** (change in placement chance)")
                tips = what_if(models, info, row, p)
                if tips:
                    for label, gain in tips:
                        st.write(f"• {label}: **+{gain:.1f} points**")
                else:
                    st.write("This profile is already strong: no single change moves the chance much.")

    with tab_data:
        c1, c2, c3 = st.columns(3)
        c1.metric("Students", f"{info['n_students']:,}")
        c2.metric("Placement rate", f"{info['placement_rate']*100:.1f}%")
        c3.metric("Average salary (placed)", f"${info['avg_salary_placed']:,.0f}")
        l, r = st.columns(2)
        l.markdown("**Placement rate by major**"); l.bar_chart(pd.Series(info["by_major"], name="Placement rate"), horizontal=True)
        r.markdown("**Placement rate by number of internships**"); r.bar_chart(pd.Series(info["by_internships"], name="Placement rate"))
        st.markdown("**Average starting salary by career field (USD)**")
        st.bar_chart(pd.Series(info["salary_by_field"], name="Average salary"), horizontal=True)

    with tab_model:
        st.markdown("**What the placement model relies on most** (drop in ROC-AUC when the input is shuffled)")
        st.bar_chart(pd.Series(info["top_inputs"], name="AUC drop"), horizontal=True)
        st.markdown(f"""
| Prediction | Hold-out result |
|---|---|
| Placement ({info['model_name']}) | {info['placement']['accuracy']*100:.1f}% accuracy, F1 {info['placement']['f1']:.2f}, ROC-AUC {info['placement']['roc_auc']:.2f} |
| Employability score | R² {info['employability']['r2']:.3f}, error ≈ {info['employability']['mae']:.1f} points |
| Starting salary | R² {info['salary']['r2']:.2f}, error ≈ ${info['salary']['mae_usd']:,.0f} |
| Career field | {info['field']['accuracy']*100:.0f}% accuracy (near-random among the 2-3 fields of each major) |

The data looks synthetic, so real-world accuracy may differ.
""")


main()
