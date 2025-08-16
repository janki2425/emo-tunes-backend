import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download only first time
nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()

def detect_mood(text):
    """
    Very simple sentiment-based mood detection.
    Returns: 'happy', 'sad', or 'neutral'
    """
    score = sia.polarity_scores(text)['compound']
    if score > 0.2:
        return "happy"
    elif score < -0.2:
        return "sad"
    else:
        return "neutral"
