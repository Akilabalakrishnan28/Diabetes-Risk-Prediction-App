import os
import sqlite3
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

from ml_predictor import predict_diabetes_ml, ML_AVAILABLE

DB_NAME = "patients.db"


def get_conn():
    return sqlite3.connect(DB_NAME)


def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            dob TEXT,
            age INTEGER,
            gender TEXT,
            mobile TEXT,
            email TEXT,
            glucose REAL,
            blood_pressure REAL,
            skin_thickness REAL,
            insulin REAL,
            weight REAL,
            height REAL,
            bmi REAL,
            diabetes_pedigree REAL,
            haemoglobin REAL,
            cholesterol REAL,
            remarks TEXT,
            risk_level TEXT,
            risk_score REAL,
            ml_risk_level TEXT,
            ml_probability REAL,
            created_at TEXT,
            updated_at TEXT,
            health_improvement TEXT,
            doctor_verified TEXT,
            reminder_date TEXT,
            reminder_active TEXT
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS diabetes_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            mobile TEXT,
            visit_date TEXT,
            glucose REAL,
            risk_level TEXT,
            remarks TEXT
        )
        """
    )
    conn.commit()

    # Lightweight migration: add ML columns if upgrading from an older DB
    # that doesn't have them yet, so existing records aren't lost.
    existing_cols = [row[1] for row in c.execute("PRAGMA table_info(patients)").fetchall()]
    if "ml_risk_level" not in existing_cols:
        c.execute("ALTER TABLE patients ADD COLUMN ml_risk_level TEXT")
    if "ml_probability" not in existing_cols:
        c.execute("ALTER TABLE patients ADD COLUMN ml_probability REAL")
    conn.commit()
    conn.close()


def calculate_age(dob):
    try:
        d = pd.to_datetime(dob).date()
        today = datetime.now().date()
        return today.year - d.year - ((today.month, today.day) < (d.month, d.day))
    except Exception:
        return 0


def calculate_bmi(weight, height):
    try:
        if weight and height and float(weight) > 0 and float(height) > 0:
            h = float(height) / 100.0
            return round(float(weight) / (h * h), 1)
    except Exception:
        pass
    return None


def check_email(email):
    return bool(email and "@" in email and "." in email)


def validate_data(name, dob, email, mobile, glucose, hb, chol):
    errors = []
    if not name or not str(name).strip():
        errors.append("Name is required.")
    if not dob:
        errors.append("Date of Birth is required.")
    else:
        try:
            if pd.to_datetime(dob).date() > datetime.now().date():
                errors.append("Date of Birth cannot be in the future.")
        except Exception:
            errors.append("Date of Birth is invalid.")
    if not check_email(email):
        errors.append("Valid email is required.")
    if not mobile or len(str(mobile)) < 10:
        errors.append("Valid mobile number is required.")
    for fname, val in [("Glucose", glucose), ("Haemoglobin", hb), ("Cholesterol", chol)]:
        if val is None or float(val) <= 0:
            errors.append(f"{fname} must be a positive number.")
    return errors


def predict_diabetes(glucose, bp, bmi, pedigree, hb, chol, age, gender):
    """Rule-based clinical scoring (kept for transparency/explainability)."""
    score = 0
    notes = []

    if glucose and glucose > 0:
        if glucose >= 126:
            score += 4
            notes.append(f"Glucose high: {glucose}")
        elif glucose >= 100:
            score += 2
            notes.append(f"Glucose borderline: {glucose}")
        else:
            notes.append(f"Glucose normal: {glucose}")

    if bmi and bmi > 0:
        if bmi >= 30:
            score += 2
            notes.append(f"BMI obese: {bmi}")
        elif bmi >= 25:
            score += 1
            notes.append(f"BMI overweight: {bmi}")
        else:
            notes.append(f"BMI normal: {bmi}")

    if bp and bp > 0 and bp >= 140:
        score += 1
        notes.append(f"BP high: {bp}")

    if pedigree and pedigree > 0 and pedigree >= 0.5:
        score += 1
        notes.append(f"Family history high: {pedigree}")

    if hb and hb > 0 and hb < 12:
        score += 1
        notes.append(f"Hb low: {hb}")

    if chol and chol > 0 and chol >= 200:
        score += 1
        notes.append(f"Cholesterol high: {chol}")

    if age and age >= 45:
        score += 1
        notes.append(f"Age factor: {age}")

    if gender:
        notes.append(f"Gender: {gender}")

    if score >= 6:
        risk = "HIGH"
        remark = "High diabetes risk. Consult a doctor and consider HbA1c testing."
    elif score >= 3:
        risk = "MODERATE"
        remark = "Moderate diabetes risk. Monitor diet, exercise, and follow up."
    else:
        risk = "LOW"
        remark = "Low diabetes risk. Continue healthy lifestyle."

    if notes:
        remark += " | " + "; ".join(notes)
    return remark, risk, score


def combined_prediction(glucose, bp, bmi, pedigree, hb, chol, age, gender):
    """
    Runs BOTH the rule-based engine and the trained ML model, and combines
    them into a single remark for the patient record. This satisfies the
    task's "AI/ML API Integration" requirement using a custom-trained
    model (see train_model.py / ml_predictor.py) while keeping the
    original explainable rule-based logic visible too.

    Returns: (remarks, risk_level, risk_score, ml_risk_level, ml_probability)
    """
    rule_remark, rule_risk, rule_score = predict_diabetes(
        glucose, bp, bmi, pedigree, hb, chol, age, gender
    )

    ml_risk_level = None
    ml_probability = None

    if ML_AVAILABLE:
        try:
            ml_remark, ml_risk_level, ml_probability = predict_diabetes_ml(
                glucose, bp, bmi, pedigree, age
            )
            combined_remark = rule_remark + " || " + ml_remark
        except Exception as e:
            combined_remark = rule_remark + f" || ML model unavailable ({e})"
    else:
        combined_remark = (
            rule_remark
            + " || ML model not loaded. Run train_model.py to enable ML-based prediction."
        )

    # IMPORTANT: "risk_level" stays tied to the rule-based score so it never
    # contradicts the rule-based portion of the remark text. The ML model's
    # own risk label is returned separately as ml_risk_level — both are
    # shown side by side in the UI/PDF rather than collapsed into one
    # "winner," since the two methods can legitimately disagree and that
    # disagreement is itself useful information for a reviewing doctor.
    return combined_remark, rule_risk, rule_score, ml_risk_level, ml_probability


def add_patient(data):
    conn = get_conn()
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute(
        """
        INSERT INTO patients (
            name, dob, age, gender, mobile, email, glucose, blood_pressure, skin_thickness,
            insulin, weight, height, bmi, diabetes_pedigree, haemoglobin, cholesterol,
            remarks, risk_level, risk_score, ml_risk_level, ml_probability, created_at, updated_at,
            health_improvement, doctor_verified, reminder_date, reminder_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["name"], data["dob"], data["age"], data["gender"], data["mobile"], data["email"],
            data["glucose"], data["blood_pressure"], data["skin_thickness"], data["insulin"],
            data["weight"], data["height"], data["bmi"], data["diabetes_pedigree"], data["haemoglobin"],
            data["cholesterol"], data["remarks"], data["risk_level"], data["risk_score"],
            data.get("ml_risk_level"), data.get("ml_probability"), now, now,
            data["health_improvement"], data["doctor_verified"], data["reminder_date"], data["reminder_active"]
        ),
    )
    pid = c.lastrowid
    c.execute(
        """
        INSERT INTO diabetes_history (patient_id, mobile, visit_date, glucose, risk_level, remarks)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (pid, data["mobile"], now, data["glucose"], data["risk_level"], data["remarks"]),
    )
    conn.commit()
    conn.close()


def update_patient(pid, data):
    conn = get_conn()
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute(
        """
        UPDATE patients SET
            name=?, dob=?, age=?, gender=?, mobile=?, email=?, glucose=?, blood_pressure=?, skin_thickness=?,
            insulin=?, weight=?, height=?, bmi=?, diabetes_pedigree=?, haemoglobin=?, cholesterol=?,
            remarks=?, risk_level=?, risk_score=?, ml_risk_level=?, ml_probability=?, updated_at=?,
            health_improvement=?, doctor_verified=?, reminder_date=?, reminder_active=?
        WHERE id=?
        """,
        (
            data["name"], data["dob"], data["age"], data["gender"], data["mobile"], data["email"],
            data["glucose"], data["blood_pressure"], data["skin_thickness"], data["insulin"], data["weight"],
            data["height"], data["bmi"], data["diabetes_pedigree"], data["haemoglobin"], data["cholesterol"],
            data["remarks"], data["risk_level"], data["risk_score"], data.get("ml_risk_level"),
            data.get("ml_probability"), now, data["health_improvement"],
            data["doctor_verified"], data["reminder_date"], data["reminder_active"], pid
        ),
    )
    c.execute(
        """
        INSERT INTO diabetes_history (patient_id, mobile, visit_date, glucose, risk_level, remarks)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (pid, data["mobile"], now, data["glucose"], data["risk_level"], data["remarks"]),
    )
    conn.commit()
    conn.close()


def delete_patient(pid):
    conn = get_conn()
    c = conn.cursor()
    c.execute("DELETE FROM diabetes_history WHERE patient_id=?", (pid,))
    c.execute("DELETE FROM patients WHERE id=?", (pid,))
    conn.commit()
    conn.close()


def update_verification(pid, status):
    conn = get_conn()
    c = conn.cursor()
    c.execute("UPDATE patients SET doctor_verified=? WHERE id=?", (status, pid))
    conn.commit()
    conn.close()


def update_reminder(pid, date_value, active):
    conn = get_conn()
    c = conn.cursor()
    c.execute("UPDATE patients SET reminder_date=?, reminder_active=? WHERE id=?", (date_value, active, pid))
    conn.commit()
    conn.close()


def get_all_patients():
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM patients ORDER BY id DESC", conn)
    conn.close()
    return df


def get_patient_history(mobile):
    conn = get_conn()
    q = """
        SELECT visit_date, glucose, risk_level, remarks
        FROM diabetes_history
        WHERE mobile = ?
          AND date(visit_date) >= date('now', '-6 months')
        ORDER BY date(visit_date) ASC, id ASC
    """
    df = pd.read_sql_query(q, conn, params=(str(mobile),))
    conn.close()
    return df


def export_excel(df):
    os.makedirs("output", exist_ok=True)
    filename = "output/patient_records.xlsx"
    df.to_excel(filename, index=False)
    return filename


def generate_pdf(patient):
    os.makedirs("output", exist_ok=True)
    filename = f"output/report_{str(patient['name']).replace(' ', '_')}_{patient['id']}.pdf"
    c = canvas.Canvas(filename, pagesize=(612, 792))

    def line(y, text, size=11, color=colors.black):
        c.setFillColor(color)
        c.setFont("Helvetica", size)
        c.drawString(50, y, text)

    line(760, "HEALTH PREDICTION REPORT", 18, HexColor("#2E86AB"))
    line(735, f"Name: {patient['name']}")
    line(715, f"Age: {patient['age']} | Gender: {patient['gender']}")
    line(695, f"Mobile: {patient['mobile']} | Email: {patient['email']}")
    line(670, "TEST RESULTS", 13, HexColor("#2E86AB"))
    line(650, f"Glucose: {patient['glucose']}")
    line(630, f"Haemoglobin: {patient['haemoglobin']}")
    line(610, f"Cholesterol: {patient['cholesterol']}")
    line(590, f"BMI: {patient['bmi']}")
    line(565, "PREDICTION", 13, HexColor("#2E86AB"))
    line(545, f"Risk Level (Rule-based): {patient['risk_level']}")
    line(525, f"Risk Score: {patient['risk_score']}")
    ml_prob = patient.get("ml_probability")
    if ml_prob is not None:
        ml_risk_label = patient.get("ml_risk_level") or "-"
        line(508, f"Risk Level (ML Model): {ml_risk_label} | Probability: {float(ml_prob):.0%}")
    line(490, f"Remarks: {str(patient['remarks'])[:95]}")
    line(460, f"Report Date: {datetime.now().strftime('%d %b %Y')}")
    line(440, "AI-generated report. Consult a doctor for medical advice.", 9, colors.red)
    c.save()
    return filename


def create_chart(row):
    if row.empty:
        return None
    r = row.iloc[0]
    chart_data = pd.DataFrame(
        {
            "Metric": ["Glucose", "Haemoglobin", "Cholesterol", "BMI", "Blood Pressure"],
            "Value": [
                float(r["glucose"] or 0),
                float(r["haemoglobin"] or 0),
                float(r["cholesterol"] or 0),
                float(r["bmi"] or 0),
                float(r["blood_pressure"] or 0),
            ],
        }
    )
    fig = px.bar(chart_data, x="Metric", y="Value", title="Patient Health Values", text="Value")
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_title="Value", xaxis_title="")
    return fig


init_db()
st.set_page_config(page_title="Diabetes Risk Prediction App", page_icon=" 🔵 ", layout="wide")
st.title(" 🔵  Diabetes Risk Prediction App")
st.caption("Clinic workflow with patient data entry, prediction, verification, reminders, and reports.")

if not ML_AVAILABLE:
    st.sidebar.warning("ML model not found. Run `python train_model.py` once to enable ML-based prediction.")

menu = st.sidebar.radio(
    "Menu",
    ["Home", "Add Patient", "View Patients", "History Graph", "Doctor Verification", "Reminders", "Reports", "Export Excel"],
)

patients_df = get_all_patients()

if menu == "Home":
    st.subheader("Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Patients", len(patients_df))
    with c2:
        st.metric("High Risk", int((patients_df["risk_level"] == "HIGH").sum()) if not patients_df.empty else 0)
    with c3:
        st.metric("Pending Verification", int((patients_df["doctor_verified"] == "Pending").sum()) if not patients_df.empty else 0)
    with c4:
        st.metric("Pending Reminders", int((patients_df["reminder_active"] == "Yes").sum()) if not patients_df.empty else 0)

    st.markdown("---")
    st.write("Use the sidebar to add patients, review records, generate reports, and manage workflow.")

    if not patients_df.empty:
        summary = patients_df["risk_level"].value_counts().reset_index()
        summary.columns = ["Risk Level", "Count"]
        st.plotly_chart(px.bar(summary, x="Risk Level", y="Count", title="Risk Level Summary"), use_container_width=True)

elif menu == "Add Patient":
    st.subheader("Add New Patient")
    st.info("Mandatory fields: Full Name, Date of Birth, Email Address, Mobile Number, Glucose, Haemoglobin, Cholesterol.")

    with st.form("add_form"):
        st.markdown("### Mandatory Fields")
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Full Name *")
            dob = st.date_input("Date of Birth *", value=datetime(1990, 1, 1), min_value=datetime(1900, 1, 1), max_value=datetime.now().date())
            email = st.text_input("Email Address *")
            mobile = st.text_input("Mobile Number *")

        with col2:
            glucose = st.number_input("Glucose *", min_value=0.0, value=0.0, step=1.0)
            hb = st.number_input("Haemoglobin *", min_value=0.0, value=0.0, step=0.1)
            chol = st.number_input("Cholesterol *", min_value=0.0, value=0.0, step=1.0)

        st.markdown("### Optional Fields")
        opt1, opt2, opt3 = st.columns(3)

        with opt1:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            weight = st.number_input("Weight (kg)", min_value=0.0, value=0.0, step=0.5)
            height = st.number_input("Height (cm)", min_value=0.0, value=0.0, step=1.0)

        with opt2:
            bp = st.number_input("Blood Pressure", min_value=0.0, value=0.0, step=1.0)
            pedigree = st.number_input("Diabetes Pedigree / Family History", min_value=0.0, value=0.0, step=0.1)
            insulin = st.number_input("Insulin", min_value=0.0, value=0.0, step=1.0)

        with opt3:
            notes = st.text_area("Remarks / Notes")
            health_improvement = st.selectbox("Health Improvement", ["New Entry", "✅ Improved", "➡️ Same", "❌ Not Improved"])
            doctor_verified = st.selectbox("Doctor Verification", ["Pending", "Verified", "Rejected"])

        submitted = st.form_submit_button("Save Patient")

    if submitted:
        errors = validate_data(name, dob, email, mobile, glucose, hb, chol)
        if errors:
            for e in errors:
                st.error(e)
        else:
            age = calculate_age(dob)
            bmi = calculate_bmi(weight, height)
            remarks, risk_level, risk_score, ml_risk_level, ml_probability = combined_prediction(
                glucose, bp, bmi, pedigree, hb, chol, age, gender
            )
            if notes:
                remarks = remarks + " | Notes: " + notes

            data = {
                "name": name.strip(),
                "dob": str(pd.to_datetime(dob).date()),
                "age": age,
                "gender": gender,
                "mobile": str(mobile),
                "email": email.strip(),
                "glucose": float(glucose),
                "blood_pressure": float(bp),
                "skin_thickness": None,
                "insulin": float(insulin),
                "weight": float(weight) if weight else None,
                "height": float(height) if height else None,
                "bmi": bmi,
                "diabetes_pedigree": float(pedigree),
                "haemoglobin": float(hb),
                "cholesterol": float(chol),
                "remarks": remarks,
                "risk_level": risk_level,
                "risk_score": risk_score,
                "ml_risk_level": ml_risk_level,
                "ml_probability": ml_probability,
                "health_improvement": health_improvement,
                "doctor_verified": doctor_verified,
                "reminder_date": "",
                "reminder_active": "No",
            }

            add_patient(data)
            st.success("Patient saved successfully.")
            st.write(f"Risk Level (Rule-based): {risk_level}  |  Score: {risk_score}")
            if ml_probability is not None:
                st.write(f"Risk Level (ML Model): {ml_risk_level}  |  Probability: {ml_probability:.0%}")
            st.write(f"Remarks: {remarks}")
            if bmi:
                st.info(f"Auto BMI: {bmi}")

            latest = get_all_patients().iloc[0].to_dict()
            pdf_file = generate_pdf(latest)
            with open(pdf_file, "rb") as f:
                st.download_button("Download PDF Report", f, file_name=os.path.basename(pdf_file), mime="application/pdf")

elif menu == "View Patients":
    st.subheader("Patient Dashboard")
    search = st.text_input("Search by name or mobile")
    risk_filter = st.multiselect("Filter by risk level", ["HIGH", "MODERATE", "LOW"], default=["HIGH", "MODERATE", "LOW"])

    df = patients_df.copy()
    if search and not df.empty:
        df = df[
            df["name"].astype(str).str.contains(search, case=False, na=False)
            | df["mobile"].astype(str).str.contains(search, na=False)
        ]
    if not df.empty:
        df = df[df["risk_level"].isin(risk_filter)] if risk_filter else df.iloc[0:0]

    if df.empty:
        st.warning("No matching patients found.")
    else:
        show_cols = [
            "id", "name", "age", "gender", "mobile", "email", "glucose", "haemoglobin",
            "cholesterol", "bmi", "risk_level", "ml_risk_level", "ml_probability",
            "doctor_verified", "reminder_active", "created_at", "updated_at"
        ]
        display_df = df[show_cols].rename(columns={
            "risk_level": "risk_level_rules",
            "ml_risk_level": "risk_level_ml",
            "ml_probability": "ml_probability",
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Avg Glucose", f"{df['glucose'].mean():.1f}")
        with c2:
            st.metric("Avg BMI", f"{df['bmi'].mean():.1f}" if df["bmi"].notna().any() else "0.0")
        with c3:
            st.metric("Total", len(df))
        with c4:
            st.metric("High Risk", int((df["risk_level"] == "HIGH").sum()))

        risk_counts = df["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["Risk Level", "Count"]
        st.plotly_chart(px.bar(risk_counts, x="Risk Level", y="Count", title="Risk Level Distribution"), use_container_width=True)

        st.markdown("### Quick Actions")
        pid = st.selectbox("Select patient ID", df["id"].tolist())
        p = df[df["id"] == pid].iloc[0].to_dict()

        with st.expander("Update selected patient"):
            with st.form("update_form"):
                u1, u2 = st.columns(2)
                with u1:
                    up_name = st.text_input("Full Name", value=str(p["name"]))
                    up_dob = st.date_input("Date of Birth", value=pd.to_datetime(p["dob"]).date(), min_value=datetime(1900, 1, 1), max_value=datetime.now().date())
                    up_email = st.text_input("Email Address", value=str(p["email"]))
                    up_mobile = st.text_input("Mobile Number", value=str(p["mobile"]))
                    up_gender = st.selectbox(
                        "Gender",
                        ["Male", "Female", "Other"],
                        index=["Male", "Female", "Other"].index(p["gender"]) if p["gender"] in ["Male", "Female", "Other"] else 0,
                    )
                with u2:
                    up_glucose = st.number_input("Glucose", value=float(p["glucose"] or 0.0), min_value=0.0, step=1.0)
                    up_hb = st.number_input("Haemoglobin", value=float(p["haemoglobin"] or 0.0), min_value=0.0, step=0.1)
                    up_chol = st.number_input("Cholesterol", value=float(p["cholesterol"] or 0.0), min_value=0.0, step=1.0)
                    up_bp = st.number_input("Blood Pressure", value=float(p["blood_pressure"] or 0.0), min_value=0.0, step=1.0)
                    up_weight = st.number_input("Weight (kg)", value=float(p["weight"] or 0.0), min_value=0.0, step=0.5)
                    up_height = st.number_input("Height (cm)", value=float(p["height"] or 0.0), min_value=0.0, step=1.0)
                    up_pedigree = st.number_input("Family History", value=float(p["diabetes_pedigree"] or 0.0), min_value=0.0, step=0.1)
                    up_insulin = st.number_input("Insulin", value=float(p["insulin"] or 0.0), min_value=0.0, step=1.0)
                up_notes = st.text_area("Remarks / Notes", value=str(p["remarks"]))
                up_improve = st.selectbox(
                    "Health Improvement",
                    ["New Entry", "✅ Improved", "➡️ Same", "❌ Not Improved"],
                    index=["New Entry", "✅ Improved", "➡️ Same", "❌ Not Improved"].index(p["health_improvement"])
                    if p["health_improvement"] in ["New Entry", "✅ Improved", "➡️ Same", "❌ Not Improved"]
                    else 0,
                )
                up_verify = st.selectbox(
                    "Doctor Verification",
                    ["Pending", "Verified", "Rejected"],
                    index=["Pending", "Verified", "Rejected"].index(p["doctor_verified"]) if p["doctor_verified"] in ["Pending", "Verified", "Rejected"] else 0,
                )
                save_update = st.form_submit_button("Update Patient")

            if save_update:
                errors = validate_data(up_name, up_dob, up_email, up_mobile, up_glucose, up_hb, up_chol)
                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    up_age = calculate_age(up_dob)
                    up_bmi = calculate_bmi(up_weight, up_height)
                    up_remarks, up_risk, up_score, up_ml_risk, up_ml_prob = combined_prediction(
                        up_glucose, up_bp, up_bmi, up_pedigree, up_hb, up_chol, up_age, up_gender
                    )
                    if up_notes:
                        up_remarks = up_remarks + " | Notes: " + up_notes
                    update_patient(
                        pid,
                        {
                            "name": up_name.strip(),
                            "dob": str(pd.to_datetime(up_dob).date()),
                            "age": up_age,
                            "gender": up_gender,
                            "mobile": str(up_mobile),
                            "email": up_email.strip(),
                            "glucose": float(up_glucose),
                            "blood_pressure": float(up_bp),
                            "skin_thickness": None,
                            "insulin": float(up_insulin),
                            "weight": float(up_weight) if up_weight else None,
                            "height": float(up_height) if up_height else None,
                            "bmi": up_bmi,
                            "diabetes_pedigree": float(up_pedigree),
                            "haemoglobin": float(up_hb),
                            "cholesterol": float(up_chol),
                            "remarks": up_remarks,
                            "risk_level": up_risk,
                            "risk_score": up_score,
                            "ml_risk_level": up_ml_risk,
                            "ml_probability": up_ml_prob,
                            "health_improvement": up_improve,
                            "doctor_verified": up_verify,
                            "reminder_date": p.get("reminder_date", ""),
                            "reminder_active": p.get("reminder_active", "No"),
                        },
                    )
                    st.success("Patient updated successfully.")
                    st.rerun()

        with st.expander("Delete selected patient"):
            if st.button(f"Delete ID {pid}", type="primary"):
                delete_patient(pid)
                st.success("Patient deleted successfully.")
                st.rerun()

        st.markdown("### Simple Chart")
        st.plotly_chart(create_chart(pd.DataFrame([p])), use_container_width=True)

elif menu == "History Graph":
    st.subheader("6-Month Diabetes History")
    mobile = st.text_input("Enter mobile number")
    if mobile:
        hist = get_patient_history(mobile)
        if hist.empty:
            st.warning("No glucose history found in the last 6 months.")
        else:
            hist["visit_date"] = pd.to_datetime(hist["visit_date"], errors="coerce")
            st.dataframe(hist, use_container_width=True, hide_index=True)

            fig = px.line(hist, x="visit_date", y="glucose", markers=True, title="Glucose Trend - Last 6 Months")
            fig.update_layout(xaxis_title="Visit Date", yaxis_title="Glucose")
            st.plotly_chart(fig, use_container_width=True)

            latest = hist.iloc[-1]
            st.info(f"Latest risk level: {latest['risk_level']}")

elif menu == "Doctor Verification":
    st.subheader("Doctor Verification Workflow")
    if patients_df.empty:
        st.info("No records available.")
    else:
        pending = patients_df[patients_df["doctor_verified"] == "Pending"]
        if pending.empty:
            st.success("No pending records.")
        else:
            for _, row in pending.iterrows():
                st.write(f"**{row['name']}** | Mobile: {row['mobile']} | Risk: {row['risk_level']} | Glucose: {row['glucose']}")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button(f"Verify {row['id']}", key=f"ver_{row['id']}"):
                        update_verification(row["id"], "Verified")
                        st.success("Verified.")
                        st.rerun()
                with c2:
                    if st.button(f"Reject {row['id']}", key=f"rej_{row['id']}"):
                        update_verification(row["id"], "Rejected")
                        st.error("Rejected.")
                        st.rerun()

elif menu == "Reminders":
    st.subheader("Reminder Workflow")
    if patients_df.empty:
        st.info("No patients found.")
    else:
        pid = st.selectbox("Select patient ID", patients_df["id"].tolist())
        row = patients_df[patients_df["id"] == pid].iloc[0]
        st.write(f"Patient: {row['name']} | Mobile: {row['mobile']}")
        reminder_date = st.date_input("Reminder date", value=(datetime.now() + timedelta(days=30)).date())
        active = st.radio("Active", ["Yes", "No"], horizontal=True)
        if st.button("Save Reminder"):
            update_reminder(pid, str(reminder_date), active)
            st.success("Reminder saved.")
            st.rerun()

elif menu == "Reports":
    st.subheader("Reports")
    if patients_df.empty:
        st.info("No records to export.")
    else:
        pid = st.selectbox("Select patient for PDF", patients_df["id"].tolist())
        row = patients_df[patients_df["id"] == pid].iloc[0].to_dict()
        pdf_file = generate_pdf(row)
        with open(pdf_file, "rb") as f:
            st.download_button("Download PDF", f, file_name=os.path.basename(pdf_file), mime="application/pdf")
        st.caption("PDF uses the selected patient record.")

elif menu == "Export Excel":
    st.subheader("Export Excel")
    if patients_df.empty:
        st.info("No records to export.")
    else:
        excel_file = export_excel(patients_df)
        with open(excel_file, "rb") as f:
            st.download_button(
                "Download Excel",
                f,
                file_name=os.path.basename(excel_file),
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

st.markdown("---")
st.caption("Health Prediction App | Streamlit + SQLite + ML Model + PDF + Excel + Workflow tools")
