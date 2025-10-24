import streamlit as st
import requests
from bs4 import BeautifulSoup
from transformers import pipeline
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Initialize sentiment analysis model
try:
    sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
except Exception as e:
    st.error(f"Error loading sentiment model: {str(e)}")
    sentiment_analyzer = None

# Function to scrape product data (with static fallback and manual input)
def scrape_product_data(url, manual_reviews=None, manual_rating=None):
    if manual_reviews:
        reviews = [r.strip() for r in manual_reviews.split("\n") if r.strip()]  # Filter empty reviews
        rating = float(manual_rating) if manual_rating and 0 <= float(manual_rating) <= 5.0 else 4.0  # Validate rating
        reviews_count = len(reviews)
        return {"reviews": reviews, "rating": rating, "reviews_count": reviews_count}
    
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Attempt to extract reviews (Amazon example - needs real class names)
        reviews = []
        review_elements = soup.find_all('div', class_=['review-text', 'a-expander-content'])
        for element in review_elements[:5]:
            reviews.append(element.get_text(strip=True)[:200])
        
        rating = float(soup.find('span', class_='a-icon-alt')['alt'].split()[0]) if soup.find('span', class_='a-icon-alt') else 0.0
        reviews_count = len(reviews) if reviews else 0
        
        if not reviews:
            st.warning("No reviews scraped, using sample data.")
            reviews = ["Excellent quality!", "Works great!", "Average performance"]
            rating = 4.2
            reviews_count = 3
        return {"reviews": reviews, "rating": rating, "reviews_count": reviews_count}
    except Exception as e:
        st.warning(f"Scraping failed, using sample data: {str(e)}")
        return {"reviews": ["Excellent quality!", "Works great!", "Average performance"], "rating": 4.2, "reviews_count": 3}

# Function to analyze sentiment with adjusted logic
def analyze_sentiment(reviews):
    if not sentiment_analyzer:
        return [{"label": "NEUTRAL", "score": 0.5}] * len(reviews)
    sentiments = sentiment_analyzer(reviews)
    # Adjust "Average" to NEUTRAL if detected
    for i, sentiment in enumerate(sentiments):
        if "average" in reviews[i].lower():
            sentiments[i] = {"label": "NEUTRAL", "score": 0.5}
    return sentiments

# Function to calculate trust score
def calculate_trust_score(sentiment_data, reviews_count, rating):
    if not sentiment_data or reviews_count == 0:
        return 0
    
    sentiment_score = sum(1 if s['label'] == 'POSITIVE' else -1 if s['label'] == 'NEGATIVE' else 0 for s in sentiment_data) / len(sentiment_data)
    # Adjusted weights: Sentiment (50), Rating (15), Reviews (5), Max: 165
    base_score = (sentiment_score * 50) + (rating * 15) + (min(reviews_count, 10) * 5)
    max_possible = (1 * 50) + (5.0 * 15) + (10 * 5)  # Max: 50 + 75 + 50 = 175
    trust_score = (base_score / max_possible) * 100
    return round(max(0, min(100, trust_score)))

# Streamlit App
st.title("🤖 AI Product Trust & Sentiment Analyzer")
st.markdown("Analyze any product link for trust and sentiment! (e.g., Amazon/Daraz)")

# User Input
url = st.text_input("Enter Product URL:")
manual_reviews = st.text_area("Or enter reviews manually (one per line):")
manual_rating = st.number_input("Enter rating (0.0 to 5.0, optional):", min_value=0.0, max_value=5.0, value=4.0)

if url or manual_reviews:
    st.write("Analyzing...")
    if manual_reviews:
        product_data = scrape_product_data(url, manual_reviews=manual_reviews, manual_rating=manual_rating)
    else:
        product_data = scrape_product_data(url)
    reviews = product_data["reviews"]
    rating = product_data["rating"]
    reviews_count = product_data["reviews_count"]
    
    # Analyze Sentiment
    sentiments = analyze_sentiment(reviews)
    st.write("Sentiment Analysis:", sentiments)
    
    # Calculate Trust
    trust_score = calculate_trust_score(sentiments, reviews_count, rating)
    st.write("Trust Score:", trust_score, "%")
    
    # Recommendation
    if trust_score >= 70:
        st.success("✅ Trusted Product - Buy!")
    elif trust_score >= 40:
        st.warning("⚠️ Be Cautious")
    else:
        st.error("🚫 Likely Fraudulent - Avoid!")

    st.write("Reviews:", reviews)
    st.write("Rating Used:", rating)