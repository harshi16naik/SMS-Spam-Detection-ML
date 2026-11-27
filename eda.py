import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

# Create results folder
os.makedirs("results", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_sms.csv")

# Set plot style
sns.set_theme(style="whitegrid")

# Convert labels into readable names
df["category"] = df["label"].map({0: "Ham", 1: "Spam"})

# Calculate message length
df["message_length"] = df["message"].astype(str).apply(len)

# 1. Spam vs Ham count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="category")
plt.title("Spam vs Ham Message Count")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.savefig("results/spam_ham_count.png")
plt.show()

# 2. Spam vs Ham percentage
print("\n--- MESSAGE DISTRIBUTION ---")
print(df["category"].value_counts())
print("\nPercentage distribution:")
print(df["category"].value_counts(normalize=True) * 100)

# 3. Message length distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="message_length",
    hue="category",
    bins=40,
    kde=True
)
plt.title("SMS Message Length Distribution")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/message_length.png")
plt.show()

# 4. Most frequent words in spam
spam_words = " ".join(
    df[df["label"] == 1]["cleaned_message"].fillna("")
).split()

spam_common = Counter(spam_words).most_common(15)

spam_df = pd.DataFrame(spam_common, columns=["Word", "Frequency"])

plt.figure(figsize=(9, 5))
sns.barplot(data=spam_df, x="Frequency", y="Word")
plt.title("Top 15 Frequent Words in Spam Messages")
plt.tight_layout()
plt.savefig("results/spam_words.png")
plt.show()

# 5. Most frequent words in ham
ham_words = " ".join(
    df[df["label"] == 0]["cleaned_message"].fillna("")
).split()

ham_common = Counter(ham_words).most_common(15)

ham_df = pd.DataFrame(ham_common, columns=["Word", "Frequency"])

plt.figure(figsize=(9, 5))
sns.barplot(data=ham_df, x="Frequency", y="Word")
plt.title("Top 15 Frequent Words in Ham Messages")
plt.tight_layout()
plt.savefig("results/ham_words.png")
plt.show()

print("\nEDA completed successfully!")
print("Graphs saved inside the results folder.")
