
import pandas as pd

# Billing tickets
billing = [
    "refund not received",
    "charged twice for order",
    "wrong invoice amount",
    "payment failed",
    "subscription charged again",
    "need invoice copy",
    "wrong tax amount",
    "update payment method",
    "late fee charged",
    "card charged after cancellation",
    "billing address incorrect",
    "duplicate payment refund",
    "monthly plan price changed",
    "payment receipt missing",
    "wrong currency on invoice"
]

# Technical tickets
technical = [
    "app crashes on dashboard",
    "website loading slowly",
    "error 500 while saving",
    "unable to upload file",
    "mobile app keeps freezing",
    "server error on password reset",
    "checkout page not responding",
    "API request timeout",
    "cannot download report",
    "browser shows blank screen",
    "notification service not working",
    "database connection error",
    "file export failed"
]

# Account tickets
account = [
    "locked out of account",
    "change registered email",
    "deactivate my account",
    "cannot login with password",
    "update phone number",
    "create new user account",
    "verification code not received",
    "reset my username",
    "account access suspended",
    "merge two user profiles"
]

# Create a list to store tickets
records = []

ticket_id = 1

# Add Billing tickets
for ticket in billing:
    records.append({
        "ticket_id": ticket_id,
        "text": ticket,
        "category": "Billing"
    })
    ticket_id += 1

# Add Technical tickets
for ticket in technical:
    records.append({
        "ticket_id": ticket_id,
        "text": ticket,
        "category": "Technical"
    })
    ticket_id += 1

# Add Account tickets
for ticket in account:
    records.append({
        "ticket_id": ticket_id,
        "text": ticket,
        "category": "Account"
    })
    ticket_id += 1

# Convert into DataFrame
df = pd.DataFrame(records)

print(df)
print("\nTotal tickets:", len(df))



# Add inconsistent casing
df.loc[0, "text"] = "REFUND NOT RECEIVED"
df.loc[1, "text"] = "Charged Twice For Order"
df.loc[15, "text"] = "APP CRASHES ON DASHBOARD"

df.loc[0, "category"] = "BILLING"
df.loc[15, "category"] = "TECHNICAL"

# Add 5 duplicate tickets
duplicates = df.iloc[[0, 4, 16, 29, 35]].copy()

# Give new ticket IDs
duplicates["ticket_id"] = range(39, 44)

# Add duplicates to original data
df = pd.concat([df, duplicates], ignore_index=True)

# Add 3 rows with 5 missing values
missing_data = pd.DataFrame([
    {
        "ticket_id": 44,
        "text": None,
        "category": None
    },
    {
        "ticket_id": 45,
        "text": None,
        "category": "Billing"
    },
    {
        "ticket_id": None,
        "text": "Need help with my account",
        "category": None
    }
])

df = pd.concat([df, missing_data], ignore_index=True)

# Save raw data
df.to_csv("tickets_raw.csv", index=False)

print("\nRaw CSV created successfully!")
print("Total rows:", len(df))
print("Missing values:", df.isnull().sum().sum())



# Step 6: Audit the raw data

import pandas as pd

# Read the CSV file
df = pd.read_csv("tickets_raw.csv")

print("\n--- DATA AUDIT ---")

# Total rows
print("Total rows:", len(df))

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Missing percentage
print("\nMissing percentage:")
print((df.isnull().mean() * 100).round(2))

# Duplicate tickets
print("\nDuplicate tickets:")
print(df.duplicated(subset=["text", "category"]).sum())

# Category balance
print("\nCategory balance:")
print(df["category"].value_counts(dropna=False))



# Step 7: Clean the data

# Store before-cleaning details
before_rows = len(df)
before_missing = df.isnull().sum().sum()
before_duplicates = df.duplicated(
    subset=["text", "category"]
).sum()

# Remove rows where text or category is missing
df = df.dropna(subset=["text", "category"]).copy()

# Standardise ticket text
df["text"] = df["text"].str.strip().str.lower()

# Standardise category names
df["category"] = df["category"].str.strip().str.title()

# Remove duplicate tickets
df = df.drop_duplicates(
    subset=["text", "category"]
).copy()

# Store after-cleaning details
after_rows = len(df)
after_missing = df.isnull().sum().sum()
after_duplicates = df.duplicated(
    subset=["text", "category"]
).sum()

# Create before and after summary
summary = pd.DataFrame({
    "Before Cleaning": [
        before_rows,
        before_missing,
        before_duplicates
    ],
    "After Cleaning": [
        after_rows,
        after_missing,
        after_duplicates
    ]
}, index=["Rows", "Missing Values", "Duplicates"])

print("\n--- BEFORE AND AFTER CLEANING ---")
print(summary)

# Save cleaned data
df.to_csv("tickets_clean.csv", index=False)

print("\nCleaned CSV created successfully!")
print("Final rows:", len(df))



# Step 8: Split data into training and testing sets

from sklearn.model_selection import train_test_split

# Input data and target category
X = df["text"]
y = df["category"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n--- TRAINING AND TESTING DATA ---")

print("Total tickets:", len(df))
print("Training tickets:", len(X_train))
print("Testing tickets:", len(X_test))


# Step 9: Baseline model

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

# Create baseline model
baseline = DummyClassifier(strategy="most_frequent")

# Train the model
baseline.fit(X_train.to_frame(), y_train)

# Predict test categories
baseline_predictions = baseline.predict(X_test.to_frame())

# Calculate accuracy
baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("\n--- BASELINE MODEL ---")
print("Most common category:", baseline.classes_[0])
print("Baseline accuracy:", round(baseline_accuracy, 2))



# Step 10: TF-IDF + Logistic Regression

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Convert ticket text into numerical features
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train_tfidf, y_train)

# Predict ticket categories
model_predictions = model.predict(X_test_tfidf)

# Calculate accuracy and macro F1
model_accuracy = accuracy_score(y_test, model_predictions)
model_f1 = f1_score(y_test, model_predictions, average="macro")

print("\n--- TF-IDF + LOGISTIC REGRESSION ---")
print("Model accuracy:", round(model_accuracy, 2))
print("Macro F1 score:", round(model_f1, 2))

# Confusion matrix
labels = ["Account", "Billing", "Technical"]

cm = confusion_matrix(
    y_test,
    model_predictions,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)
print("Label order:", labels)



# Step 11: Find misclassified tickets

results = pd.DataFrame({
    "Ticket Text": X_test.values,
    "Actual Category": y_test.values,
    "Predicted Category": model_predictions
})

# Select tickets where prediction is incorrect
misclassified = results[
    results["Actual Category"] != results["Predicted Category"]
]

print("\n--- MISCLASSIFIED TICKETS ---")
print(misclassified.to_string(index=False))

print("\nTotal misclassified tickets:", len(misclassified))



# Step 12: KMeans clustering

from sklearn.cluster import KMeans

# Convert all cleaned ticket text into TF-IDF vectors
all_tfidf = vectorizer.transform(df["text"])

# Create 3 clusters
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Group tickets without using category labels
df["cluster"] = kmeans.fit_predict(all_tfidf)

# Compare clusters with actual categories
print("\n--- KMEANS CLUSTER COMPARISON ---")

comparison = pd.crosstab(
    df["cluster"],
    df["category"]
)

print(comparison)
