"""
Aspect-Based Sentiment Analysis (ABSA)
Dataset : Amazon Fine Food Reviews (Reviews.csv)
Author  : Aditya Singh
"""

import pandas as pd
import re
import math
from collections import defaultdict

# ─────────────────────────────────────────
# 1. VADER-LITE SENTIMENT SCORER
# ─────────────────────────────────────────

LEXICON = {
    "amazing": 3.1, "wonderful": 3.0, "excellent": 3.2, "fantastic": 3.1,
    "great": 2.8, "good": 2.0, "delicious": 3.3, "tasty": 2.9, "yummy": 2.7,
    "fresh": 2.5, "love": 3.0, "perfect": 3.2, "best": 3.0, "awesome": 3.1,
    "nice": 1.8, "smooth": 2.0, "rich": 2.2, "flavorful": 2.8, "fast": 1.8,
    "affordable": 2.2, "worth": 1.8, "healthy": 2.3, "natural": 2.0,
    "recommend": 2.3, "satisfied": 2.4, "crispy": 2.1, "enjoyed": 2.5,
    "terrible": -3.2, "horrible": -3.3, "awful": -3.1, "disgusting": -3.4,
    "bad": -2.5, "poor": -2.3, "disappointing": -2.8, "worst": -3.2,
    "nasty": -3.0, "gross": -2.9, "stale": -2.6, "bland": -2.2,
    "tasteless": -2.5, "soggy": -2.3, "rotten": -3.0, "spoiled": -3.1,
    "expired": -2.9, "slow": -1.8, "late": -1.7, "damaged": -2.3,
    "crushed": -2.4, "expensive": -1.5, "overpriced": -2.3, "waste": -2.5,
    "dry": -1.8, "bitter": -2.0, "burnt": -2.4, "artificial": -1.9,
    "fake": -2.5, "hate": -3.0, "dislike": -2.2, "cheap": -1.8,
}

NEGATORS = {"not", "no", "never", "don't", "doesn't", "didn't",
            "isn't", "wasn't", "won't", "can't", "nothing"}

def vader_score(text):
    tokens = re.findall(r"[a-z']+", text.lower())
    scores = []
    i = 0
    while i < len(tokens):
        word = tokens[i]
        if word in NEGATORS and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt in LEXICON:
                scores.append(-LEXICON[nxt] * 0.7)
                i += 2
                continue
        if word in LEXICON:
            scores.append(LEXICON[word])
        i += 1
    if not scores:
        return 0.0
    s = sum(scores)
    return round(s / math.sqrt(s ** 2 + 15), 4)

def sentiment_label(score):
    if score > 0.05:  return "Positive"
    if score < -0.05: return "Negative"
    return "Neutral"

# ─────────────────────────────────────────
# 2. ASPECT KEYWORDS
# ─────────────────────────────────────────

ASPECTS = {
    "taste"    : ["taste", "flavor", "delicious", "yummy", "bland", "sweet",
                  "bitter", "sour", "spicy", "aroma", "smell", "fresh", "stale"],
    "quality"  : ["quality", "fresh", "expired", "authentic", "organic",
                  "natural", "ingredients", "pure", "premium"],
    "packaging": ["packaging", "package", "box", "bag", "sealed", "damaged",
                  "crushed", "broken", "container", "wrapper"],
    "price"    : ["price", "cost", "expensive", "cheap", "affordable",
                  "worth", "value", "money", "overpriced"],
    "shipping" : ["shipping", "delivery", "arrived", "shipped", "fast",
                  "slow", "delayed", "late", "quick"],
    "texture"  : ["texture", "crunchy", "crispy", "smooth", "soft",
                  "hard", "chewy", "soggy", "mushy", "creamy"],
}

# ─────────────────────────────────────────
# 3. DETECT ASPECTS IN A REVIEW
# ─────────────────────────────────────────

def detect_aspects(text):
    text_lower = text.lower()
    tokens     = text_lower.split()
    results    = {}

    for aspect, keywords in ASPECTS.items():
        for kw in keywords:
            if re.search(r'\b' + kw + r'\b', text_lower):
                # grab ±15 words around the keyword as context
                for j, tok in enumerate(tokens):
                    if kw in tok:
                        start   = max(0, j - 15)
                        end     = min(len(tokens), j + 15)
                        context = " ".join(tokens[start:end])
                        score   = vader_score(context)
                        if aspect not in results:
                            results[aspect] = score
                        break
    return results

# ─────────────────────────────────────────
# 4. ANALYZE ONE REVIEW
# ─────────────────────────────────────────

def analyze_review(text):
    overall  = vader_score(text)
    aspects  = detect_aspects(text)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    print("\n" + "="*65)
    print("REVIEW TEXT:")
    print(text[:300] + ("..." if len(text) > 300 else ""))
    print("-"*65)
    print(f"OVERALL SENTIMENT : {sentiment_label(overall)}  (score: {overall:+.3f})")
    print("-"*65)

    if aspects:
        print("ASPECT-LEVEL SENTIMENTS:")
        for asp, score in aspects.items():
            label = sentiment_label(score)
            bar   = "█" * int(abs(score) * 10)
            sign  = "+" if score >= 0 else "-"
            print(f"  {asp:<12} {label:<10}  {sign}{bar}  ({score:+.3f})")
    else:
        print("  No specific aspects detected.")

    print("-"*65)
    print("SENTENCE BREAKDOWN:")
    for i, sent in enumerate(sentences, 1):
        if len(sent.strip()) > 5:
            s = vader_score(sent)
            print(f"  S{i}: [{sentiment_label(s):8}] ({s:+.3f})  {sent[:80]}")
    print("="*65)

# ─────────────────────────────────────────
# 5. ANALYZE DATASET (Reviews.csv)
# ─────────────────────────────────────────

def analyze_dataset(csv_path="Reviews.csv", n=500):
    print(f"\nLoading {n} reviews from {csv_path} ...")
    df = pd.read_csv(csv_path, nrows=n)[["Score", "Summary", "Text"]].dropna()
    df["Text"]      = df["Text"].astype(str)
    df["compound"]  = df["Text"].apply(lambda x: vader_score(x[:400]))
    df["sentiment"] = df["compound"].apply(sentiment_label)

    # ── Overall stats ──
    print("\n" + "="*65)
    print("DATASET SUMMARY")
    print("="*65)
    print(f"  Total reviews   : {len(df)}")
    print(f"  Positive        : {(df.sentiment=='Positive').sum()}")
    print(f"  Negative        : {(df.sentiment=='Negative').sum()}")
    print(f"  Neutral         : {(df.sentiment=='Neutral').sum()}")
    print(f"  Average rating  : {df.Score.mean():.2f} stars")

    # ── Per-rating sentiment breakdown ──
    print("\nSENTIMENT BY STAR RATING:")
    print(f"  {'Stars':<8} {'Positive':>10} {'Negative':>10} {'Neutral':>10} {'Avg Score':>10}")
    print("  " + "-"*50)
    for star in [1, 2, 3, 4, 5]:
        sub = df[df.Score == star]
        if len(sub) == 0:
            continue
        pos = (sub.sentiment == "Positive").sum()
        neg = (sub.sentiment == "Negative").sum()
        neu = (sub.sentiment == "Neutral").sum()
        avg = sub.compound.mean()
        print(f"  {star} star{'s' if star>1 else ' '}   {pos:>10} {neg:>10} {neu:>10} {avg:>+10.3f}")

    # ── Aspect analysis on a sample ──
    print("\nASPECT SENTIMENT ACROSS 200 REVIEWS:")
    print(f"  {'Aspect':<14} {'Positive':>10} {'Negative':>10} {'Neutral':>10}")
    print("  " + "-"*46)

    sample = df.sample(min(200, len(df)), random_state=42)
    aspect_counts = defaultdict(lambda: {"Positive": 0, "Negative": 0, "Neutral": 0})

    for _, row in sample.iterrows():
        found = detect_aspects(row["Text"][:400])
        for asp, score in found.items():
            aspect_counts[asp][sentiment_label(score)] += 1

    for asp in ASPECTS:
        c = aspect_counts[asp]
        print(f"  {asp:<14} {c['Positive']:>10} {c['Negative']:>10} {c['Neutral']:>10}")

    print("="*65)
    return df

# ─────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":

    # ── Analyze the dataset ──
    df = analyze_dataset("Reviews.csv", n=500)

    # ── Show 3 individual review analyses ──
    print("\n\nINDIVIDUAL REVIEW EXAMPLES")
    for _, row in df.sample(3, random_state=7).iterrows():
        analyze_review(row["Text"])

    # ── Interactive mode ──
    print("\n\nTRY YOUR OWN REVIEW")
    print("Type a review and press Enter (or type 'quit' to exit):\n")
    while True:
        user_input = input(">> ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Done.")
            break
        if user_input:
            analyze_review(user_input)
