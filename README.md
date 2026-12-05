# Ex 12 - Implementation of SVM For Spam Mail Detection

## AIM:

To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import required modules from `sklearn.feature_extraction.text`, `sklearn.model_selection`, `sklearn.svm`, and `sklearn.metrics`.
2. Prepare a labeled email dataset with text messages (`X`) and binary spam labels (`y`: `1` for Spam, `0` for Ham / Not Spam).
3. Convert the text messages into numerical feature vectors using `TfidfVectorizer` (or `CountVectorizer`) and split the dataset into training and testing sets (e.g., 75% training and 25% testing).
4. Initialize a Support Vector Machine classifier (`SVC(kernel="linear", C=1.0)`), fit it on the training features, predict labels on the test set, and evaluate using accuracy, confusion matrix, and classification report.

## Program:

```python
"""
Program to implement the SVM For Spam Mail Detection.
Developed by:
RegisterNumber:
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Sample email dataset (0 = Ham / Not Spam, 1 = Spam)
emails = [
    "Win a free iPhone now! Click here to claim your prize",
    "Hi team, are we still meeting at 3 PM for the project review?",
    "URGENT: Your bank account has been suspended. Verify details immediately",
    "Can you send me the notes from today's lecture?",
    "Congratulations! You won a $1000 lottery cash reward today",
    "Lunch at the cafeteria around 12:30?",
    "Get cheap meds online with 80% discount, limited offer!",
    "Please find attached the lab report for tomorrow's submission",
    "Exclusive deal: Buy one get one free on all luxury watches",
    "Let's catch up over coffee this weekend",
    "Claim your free gift card now by replying with your email",
    "Reminder: Team sync call rescheduled to tomorrow morning",
]

labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

# Split dataset into training (75%) and testing (25%) sets
X_train_text, X_test_text, y_train, y_test = train_test_split(
    emails, labels, test_size=0.25, random_state=42, stratify=labels
)

# Convert text messages to TF-IDF features
vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Initialize and train SVM classifier
svm_model = SVC(kernel="linear", C=1.0, random_state=42)
svm_model.fit(X_train, y_train)

# Predict on test set
y_pred = svm_model.predict(X_test)

# Evaluate performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(
    "\nClassification Report:\n",
    classification_report(y_test, y_pred, target_names=["Ham", "Spam"]),
)

# Predict on new emails
new_emails = [
    "Free cash bonus! Claim your reward link now",
    "Hey, did you push the latest commit to GitHub?",
]
new_features = vectorizer.transform(new_emails)
new_preds = svm_model.predict(new_features)

print("\nNew Email Predictions:")
for mail, pred in zip(new_emails, new_preds):
    status = "Spam" if pred == 1 else "Ham"
    print(f"- \"{mail}\" -> {status}")

```

## Output:

<img width="601" height="485" alt="image" src="https://github.com/user-attachments/assets/50a118e5-c20d-4387-bd3b-af5d0d081db3" />


## Result:

Thus the program to implement the SVM For Spam Mail Detection is written and verified using Python programming.
