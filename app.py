
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Titanic | Beyond the Voyage",
    page_icon="🚢",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071827, #102f42);
    color: #f4f7fa;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    padding-top: 20px;
}

.subtitle {
    text-align: center;
    color: #9fc8d2;
    font-size: 17px;
    margin-bottom: 30px;
}

.section-title {
    color: #55d6c2;
    font-size: 23px;
    font-weight: 700;
}

.result-card {
    background: #12394b;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #55d6c2;
    text-align: center;
}

.footer {
    text-align: center;
    color: #9fc8d2;
    padding: 25px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

# ---------------- WEBSITE HEADER ----------------

st.markdown(
    '<div class="main-title">TITANIC: BEYOND THE VOYAGE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Explore the past through the power of Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("""
### 🚢 Welcome aboard!

Discover how passenger details influence survival predictions.
Enter the passenger information below and let our Machine Learning
model estimate the survival probability.
""")

# ---------------- PASSENGER INPUTS ----------------

st.markdown(
    '<p class="section-title">Passenger Information</p>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3],
        format_func=lambda x: f"Class {x}"
    )

    sex = st.radio(
        "Gender",
        ["Female", "Male"],
        horizontal=True
    )

with col2:
    age = st.slider(
        "Passenger Age",
        min_value=1,
        max_value=80,
        value=25
    )

    fare = st.slider(
        "Ticket Fare (£)",
        min_value=0.0,
        max_value=500.0,
        value=30.0,
        step=1.0
    )

st.divider()

# ---------------- PREDICTION ----------------

if st.button("⚓ Predict Survival Probability", use_container_width=True):

    try:
        model = load_model()

        passenger = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        probability = model.predict_proba(passenger)[0][1]
        percentage = probability * 100

        st.markdown("## Prediction Result")

        st.progress(float(probability))

        st.markdown(
            f"""
            <div class="result-card">
                <h3 style="color:#9fc8d2;">
                    Estimated Survival Probability
                </h3>
                <h1 style="color:#55d6c2;font-size:48px;">
                    {percentage:.1f}%
                </h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        if percentage >= 50:
            st.success("The model estimates a higher chance of survival.")
        else:
            st.info("The model estimates a lower chance of survival.")

        st.caption(
            "This is a prediction from a Decision Tree model, "
            "not a guarantee of an actual historical outcome."
        )

    except FileNotFoundError:
        st.error("Model file not found. Please check that model.joblib is in the project folder.")

    except Exception as error:
        st.error(f"Something went wrong: {error}")

# ---------------- ABOUT THE MODEL ----------------

st.divider()

st.markdown("### About This Project")

st.write("""
This interactive application uses a Decision Tree Classifier
trained on the Titanic passenger dataset.

**Technology used:** Python, Pandas, Scikit-Learn, Joblib and Streamlit.

The model considers passenger class, gender, age and ticket fare.
""")

st.warning(
    "Educational project only. Predictions are estimates and "
    "should not be treated as historical facts."
)

st.markdown(
    '<div class="footer">Titanic – Beyond the Voyage | A Machine Learning Project</div>',
    unsafe_allow_html=True
)
