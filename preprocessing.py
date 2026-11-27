import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download English stopwords
nltk.download("stopwords")

# Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("\n--- ORIGINAL DATASET ---")
print(df.head())
print("\nDataset shape:", df.shape)

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Remove missing values and duplicate records
df.dropna(subset=["label", "message"], inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# Encode labels: ham = 0, spam = 1
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Initialize preprocessing tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Apply text preprocessing
df["cleaned_message"] = df["message"].apply(clean_text)

# Save cleaned dataset
df.to_csv("dataset/cleaned_sms.csv", index=False)

print("\n--- CLEANED DATASET ---")
print(df.head(10))

print("\nFinal dataset shape:", df.shape)
print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nPreprocessing completed successfully!")
print("Cleaned dataset saved at: dataset/cleaned_sms.csv")
