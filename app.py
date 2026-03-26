from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import joblib
import pandas as pd

app = Flask(__name__)
app.secret_key = "group25secretkey"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
db = SQLAlchemy(app)

model = joblib.load("customer_model.pkl")
print("✅ Model loaded!")

# ─────────────────────────────────────────
# DATABASE TABLES
# ─────────────────────────────────────────
class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

class Prediction(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(100), nullable=False)
    name       = db.Column(db.String(100), nullable=False)
    gender     = db.Column(db.String(10),  nullable=False)
    age        = db.Column(db.Integer,     nullable=False)
    income     = db.Column(db.Float,       nullable=False)
    spending   = db.Column(db.Float,       nullable=False)
    result     = db.Column(db.String(50),  nullable=False)
    date       = db.Column(db.String(50),  nullable=False)

with app.app_context():
    db.create_all()
    print("✅ Database ready!")

# ─────────────────────────────────────────
# ROUTE 1 — Login & Register Page
# ─────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        action   = request.form["action"]
        username = request.form["username"]
        password = request.form["password"]

        if action == "register":
            existing = User.query.filter_by(username=username).first()
            if existing:
                error = "Username already exists!"
            else:
                hashed = generate_password_hash(password)
                new_user = User(username=username, password=hashed)
                db.session.add(new_user)
                db.session.commit()
                session["user"] = username
                return redirect(url_for("predict"))

        elif action == "login":
            user = User.query.filter_by(username=username).first()
            if user and check_password_hash(user.password, password):
                session["user"] = username
                return redirect(url_for("predict"))
            else:
                error = "Wrong username or password!"

    return render_template("login.html", error=error)

# ─────────────────────────────────────────
# ROUTE 2 — Logout
# ─────────────────────────────────────────
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ─────────────────────────────────────────
# ROUTE 3 — Prediction Page
# ─────────────────────────────────────────
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    prediction = None
    emoji      = None
    cname      = None

    if request.method == "POST":
        cname    = request.form["name"]
        gender   = int(request.form["gender"])
        age      = int(request.form["age"])
        income   = float(request.form["income"])
        spending = float(request.form["spending"])

        data = pd.DataFrame([[gender, age, income, spending]],
            columns=["Gender","Age",
                     "Annual Income (k$)",
                     "Spending Score (1-100)"])

        result = model.predict(data)[0]

        emoji_map = {
            "High-Value":   "💰",
            "Loyal":        "✅",
            "Churn Risk":   "⚠️",
            "Low Spender":  "📉",
            "New Customer": "🆕"
        }
        emoji      = emoji_map.get(result, "🔮")
        prediction = result

        # Save to database
        gender_str = "Male" if gender == 0 else "Female"
        new_pred = Prediction(
            username = session["user"],
            name     = cname,
            gender   = gender_str,
            age      = age,
            income   = income,
            spending = spending,
            result   = result,
            date     = datetime.now().strftime("%d-%m-%Y %H:%M")
        )
        db.session.add(new_pred)
        db.session.commit()
        print(f"✅ Saved to database: {result}")

    return render_template("index.html",
                           prediction=prediction,
                           emoji=emoji,
                           name=cname,
                           user=session["user"])

# ─────────────────────────────────────────
# ROUTE 4 — History Page
# ─────────────────────────────────────────
@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))
    predictions = Prediction.query.order_by(
                  Prediction.id.desc()).all()
    return render_template("history.html",
                           predictions=predictions,
                           user=session["user"])

# ─────────────────────────────────────────
# ROUTE 5 — Dashboard Page
# ─────────────────────────────────────────
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    predictions = Prediction.query.all()
    total = len(predictions)

    counts = {
        "High-Value":   0,
        "Loyal":        0,
        "Churn Risk":   0,
        "Low Spender":  0,
        "New Customer": 0
    }
    for p in predictions:
        if p.result in counts:
            counts[p.result] += 1

    return render_template("dashboard.html",
                           counts=counts,
                           total=total,
                           user=session["user"])

# ─────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)