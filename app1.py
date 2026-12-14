import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# LOAD DATASET
# -----------------------------
data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

data = data[['EmployeeNumber','JobSatisfaction','WorkLifeBalance',
             'MonthlyIncome','YearsAtCompany','PerformanceRating','Attrition']]

# -----------------------------
# ENCODE ATTRITION
# -----------------------------
label = LabelEncoder()
data['Attrition'] = label.fit_transform(data['Attrition'])

# -----------------------------
# CORRELATION → WEIGHTS
# -----------------------------
corr_matrix = data.corr()

weights = abs(corr_matrix['Attrition'])
weights = weights.drop('Attrition')
weights = weights / weights.sum()

# -----------------------------
# NORMALIZATION
# -----------------------------
max_years = data['YearsAtCompany'].max()

data['job_norm'] = data['JobSatisfaction'] / 4
data['wlb_norm'] = data['WorkLifeBalance'] / 4
data['income_norm'] = data['MonthlyIncome'] / data['MonthlyIncome'].max()
data['exp_norm'] = data['YearsAtCompany'] / max_years

# -----------------------------
# PERFORMANCE SCORE
# -----------------------------
data['PerformanceScore'] = (
    weights['PerformanceRating'] * data['PerformanceRating'] +
    weights['JobSatisfaction'] * data['JobSatisfaction'] +
    weights['WorkLifeBalance'] * data['WorkLifeBalance'] +
    weights['YearsAtCompany'] * data['exp_norm']
)

def performance_category(score):
    if score >= data['PerformanceScore'].quantile(0.75):
        return "Best Performer"
    elif score >= data['PerformanceScore'].quantile(0.40):
        return "Medium Performer"
    else:
        return "Worst Performer"

data['PerformanceCategory'] = data['PerformanceScore'].apply(performance_category)

# -----------------------------
# RISK SCORE
# -----------------------------
data['RiskScore'] = (
    weights['JobSatisfaction'] * (1 - data['job_norm']) +
    weights['WorkLifeBalance'] * (1 - data['wlb_norm']) +
    weights['MonthlyIncome'] * (1 - data['income_norm']) +
    weights['YearsAtCompany'] * (1 - data['exp_norm'])
)

def risk_level(score):
    if score > data['RiskScore'].quantile(0.75):
        return "High Risk"
    elif score >= data['RiskScore'].quantile(0.40):
        return "Medium Risk"
    else:
        return "Low Risk"

data['RiskLevel'] = data['RiskScore'].apply(risk_level)

# -----------------------------
# ML MODEL
# -----------------------------
features = data[['JobSatisfaction','MonthlyIncome',
                 'YearsAtCompany','WorkLifeBalance','PerformanceRating']]

target = data['Attrition']

X_train,X_test,y_train,y_test = train_test_split(
    features,target,test_size=0.2,random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(layout="wide")

st.title("💼 Employee Performance & Attrition Prediction System")

st.sidebar.header("Enter Employee Details")

emp_id = st.sidebar.number_input("Employee ID", min_value=1)
job_sat = st.sidebar.slider("Job Satisfaction (1-4)", 1, 4)
wlb = st.sidebar.slider("Work Life Balance (1-4)", 1, 4)
income = st.sidebar.number_input("Monthly Income")
years = st.sidebar.slider("Years at Company", 0, 40)
perf_rating = st.sidebar.slider("Performance Rating (1-4)", 1, 4)

if st.sidebar.button("Analyze"):

    # Normalize inputs
    job_norm = job_sat / 4
    wlb_norm = wlb / 4
    income_norm = income / data['MonthlyIncome'].max()
    exp_norm = years / max_years

    # Performance Score
    performance = (
        weights['PerformanceRating'] * perf_rating +
        weights['JobSatisfaction'] * job_sat +
        weights['WorkLifeBalance'] * wlb +
        weights['YearsAtCompany'] * exp_norm
    )

    # Risk Score
    risk = (
        weights['JobSatisfaction'] * (1 - job_norm) +
        weights['WorkLifeBalance'] * (1 - wlb_norm) +
        weights['MonthlyIncome'] * (1 - income_norm) +
        weights['YearsAtCompany'] * (1 - exp_norm)
    )

    # Category
    perf_cat = performance_category(performance)
    risk_cat = risk_level(risk)

    # ML Prediction
    pred = model.predict([[job_sat, income, years, wlb, perf_rating]])[0]

    if pred == 1:
        decision = "⚠️ Will Leave"
    else:
        decision = "✅ Will Stay"

    # -----------------------------
    # DISPLAY OUTPUT
    # -----------------------------
    st.subheader("📊 Results")

    st.write(f"**Employee ID:** {emp_id}")
    st.success(f"Performance Score: {round(performance,3)}")
    st.info(f"Performance Category: {perf_cat}")

    st.progress(int(risk * 100))
    st.warning(f"Risk Score: {round(risk,3)}")
    st.write(f"Risk Level: {risk_cat}")

    if pred == 1:
        st.error(decision)
    else:
        st.success(decision)

    # -----------------------------
    # BAR GRAPH
    # -----------------------------
    st.subheader("📉 Performance Breakdown")

    chart_data = pd.DataFrame({
        "Factor": ["JobSatisfaction","WorkLifeBalance","Income","Experience"],
        "Value": [job_sat, wlb, income/10000, years]
    })

    st.bar_chart(chart_data.set_index("Factor"))

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("👩‍💻 Hackathon Project | Data-Driven Employee Analytics")
