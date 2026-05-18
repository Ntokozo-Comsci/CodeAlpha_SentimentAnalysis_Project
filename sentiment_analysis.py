import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# Load dataset
df = pd.read_csv("../datasets/IMDB Dataset.csv")

# Display first rows
print("\nFIRST 5 ROWS")
print(df.head())

# Display dataset info
print("\nDATASET INFO")
print(df.info())

# Analyze first 10 reviews
print("\nSAMPLE SENTIMENT ANALYSIS\n")

for review in df['review'].head(10):

    analysis = TextBlob(str(review))

    polarity = analysis.sentiment.polarity

    if polarity > 0:
        sentiment = "Positive"

    elif polarity < 0:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    print("Review:")
    print(review[:200])
    print("Sentiment:", sentiment)
    print("-" * 50)

# Analyze all reviews
sentiments = []

for review in df['review']:

    analysis = TextBlob(str(review))

    polarity = analysis.sentiment.polarity

    if polarity > 0:
        sentiments.append("Positive")

    elif polarity < 0:
        sentiments.append("Negative")

    else:
        sentiments.append("Neutral")

# Add results to dataframe
df['Predicted_Sentiment'] = sentiments

# Count sentiment results
print("\nSENTIMENT COUNTS")
print(df['Predicted_Sentiment'].value_counts())

# Create charts folder if needed
import os

if not os.path.exists("charts"):
    os.makedirs("charts")

# Plot sentiment counts
plt.figure(figsize=(8,5))

df['Predicted_Sentiment'].value_counts().plot(kind='bar')

plt.title("Sentiment Analysis Results")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.savefig("charts/sentiment_results.png")

print("\nSentiment graph saved successfully!")
