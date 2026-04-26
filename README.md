# 🔍 Aspect-Based Sentiment Analysis (ABSA)
### Amazon Fine Food Reviews · Python · Streamlit · NLP

---

## 📌 What is ABSA?

Normal sentiment analysis gives **one overall score** for a review.  
ABSA goes deeper — it detects **specific aspects** (taste, price, packaging, etc.) and gives a **separate sentiment** for each one.

**Example:**
> *"The coffee taste is amazing but the packaging was completely crushed and the price is way too high."*

| Aspect | Sentiment | Score |
|--------|-----------|-------|
| Taste | ✅ Positive | +0.82 |
| Packaging | ❌ Negative | −0.74 |
| Price | ❌ Negative | −0.61 |

---

## 📦 Dataset

**Amazon Fine Food Reviews** — 568,454 reviews from Amazon.com

🔗 Download: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

After downloading, place `Reviews.csv` in the project folder.

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Reviews.csv in this folder

# 3. Run the app
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 🧠 How It Works

### Aspects Tracked
| Aspect | Keywords |
|--------|----------|
| Taste | flavor, delicious, bland, aroma, sweet... |
| Quality | fresh, expired, organic, authentic... |
| Packaging | box, damaged, crushed, sealed... |
| Price | expensive, affordable, worth, overpriced... |
| Shipping | delivery, fast, slow, delayed... |
| Texture | crunchy, smooth, soggy, chewy... |

### Pipeline
```
Review Text
    ↓
Sentence Splitting
    ↓
Aspect Keyword Detection
    ↓
Context Window Extraction (±15 words)
    ↓
VADER Lexicon Scoring
    ↓
Negation Handling (not, never, don't...)
    ↓
Aspect → Sentiment Label
```

### Sentiment Thresholds
- Score > +0.05 → **Positive**
- Score < −0.05 → **Negative**  
- Otherwise → **Neutral**

---

## 📱 App Pages

| Page | Description |
|------|-------------|
| 📊 Dashboard | Overview stats, sentiment pie chart, rating distribution, aspect chart |
| 📝 Analyze a Review | Paste any text → get aspect sentiments + radar chart |
| 🗂️ Browse Dataset | Filter and explore the full dataset |

---

## 🗂️ Project Structure

```
absa_github/
├── app.py              ← Main Streamlit app
├── requirements.txt    ← Dependencies
├── .gitignore          ← Excludes Reviews.csv from Git
└── README.md           ← This file
```

---

## 📚 References

- Hutto & Gilbert, *VADER: A Parsimonious Rule-based Model for Sentiment Analysis*, AAAI 2014
- Pontiki et al., *SemEval-2014 Task 4: Aspect Based Sentiment Analysis*
- J. McAuley & J. Leskovec, *From Amateurs to Connoisseurs*, WWW 2013

---

## 👤 Author

**Aditya Singh**  
B.Tech CSE | NLP Mini Project
