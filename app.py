from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load ML files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Scam keywords
fake_keywords = [
    "registration fee",
    "pay fee",
    "earn money fast",
    "no interview",
    "work from home",
    "limited seats",
    "confirm your seat",
    "earn 50000",
    "instant joining"
]

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    risk = ""
    message = ""

    if request.method == "POST":
        job = request.form["job"]
        email = request.form["email"]
        link = request.form["link"]

        # ML prediction
        text = vectorizer.transform([job])
        prediction = model.predict(text)[0]
        probability = model.predict_proba(text)[0][1] * 100

        # Rule-based fake keyword check
        keyword_hit = any(word in job.lower() for word in fake_keywords)

        # Final decision
        if prediction == 1 or keyword_hit:
            result = "❌ Fake Job Detected"
            risk = max(round(probability, 2), 85)
            message = "This posting contains suspicious scam patterns."
        else:
            result = "✅ Likely Real Job"
            risk = round(probability, 2)
            message = "This posting appears genuine based on trained Kaggle data."

        # Email validation
        if "gmail" in email.lower() or "yahoo" in email.lower() or "outlook" in email.lower():
            message += " Free email domain detected, please verify carefully."

        # Website validation
        if link and not link.startswith("http"):
            message += " Website link format may be invalid."

    return render_template(
        "index.html",
        result=result,
        risk=risk,
        message=message
    )

if __name__ == "__main__":
    app.run(debug=True)






