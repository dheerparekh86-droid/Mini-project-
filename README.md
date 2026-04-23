# 📧 Email Classifier — ML Web App

A web-based email classification system built with **Flask** and **scikit-learn**. Classifies emails into 4 categories: **Academic**, **Personal**, **Promotions**, and **Spam** using a Multinomial Naive Bayes model with TF-IDF vectorisation.

---

## 🚀 Live Demo

> Deploy link will appear here after Render deployment.

---

## 📁 Project Structure

```
email-classifier-web/
├── app.py                        # Flask backend
├── email_classifier_nb_final.pkl # Trained ML model
├── requirements.txt
├── Procfile                      # For Render / Heroku
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/main.js
```

---

## 🛠️ Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/email-classifier-web.git
cd email-classifier-web

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Open `http://localhost:5000` in your browser.

---

## ☁️ Deploy to Render (Free)

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Set the following:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Environment:** Python 3
5. Click **Deploy** — your app will be live in ~2 minutes!

---

## 🧠 Model Details

| Component      | Detail                          |
|----------------|---------------------------------|
| Algorithm      | Multinomial Naive Bayes         |
| Features       | TF-IDF (unigrams + bigrams)     |
| Max features   | 12,000                          |
| Train/test     | 80/20 split (stratified)        |
| Accuracy       | ~87–92%                         |
| Classes        | Academic, Personal, Promotions, Spam |

---

## 📊 Dataset Sources

- **Enron Email Dataset** → Academic & Personal
- **SMS Spam Collection** → Personal
- **SpamAssassin** → Spam
- **Generated templates** → Promotions
- ~500 samples per class (balanced)

---

## 📄 License

MIT — free to use and modify.
