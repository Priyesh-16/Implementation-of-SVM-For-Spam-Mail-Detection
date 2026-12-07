# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Load the dataset using pandas.

2. Convert text messages into numbers using TF-IDF Vectorizer.

3. Split the data into training and testing sets.

4. Train the Support Vector Machine model.

5. Evaluate the result using a Confusion Matrix.

## Program:

### Program to implement the SVM For Spam Mail Detection..
### Developed by: PRIYESH S
### RegisterNumber:  212224040256
```
# 1. Import Required Libraries
import os
import urllib.request
import zipfile
import chardet
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Download Dataset if not present
file_path = "spam.csv"

if not os.path.exists(file_path):
    print(f"'{file_path}' not found. Downloading the SMS Spam Collection dataset...")
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = "sms_spam_collection.zip"
    
    # Download the zip file
    urllib.request.urlretrieve(url, zip_path)
    
    # Extract the SMSSpamCollection file and convert it to CSV format
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("extracted_spam")
    
    # The UCI dataset is tab-separated, we load it and save it as spam.csv with the expected headers
    df_temp = pd.read_csv("extracted_spam/SMSSpamCollection", sep='\t', names=['v1', 'v2'], encoding='utf-8')
    df_temp.to_csv(file_path, index=False)
    print("Dataset downloaded and prepared successfully!")

# 3. Detect File Encoding
with open(file_path, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

print("Detected Encoding:", result)

# 4. Load Dataset
data = pd.read_csv(file_path, encoding=result['encoding'])

# 5. Basic Data Exploration
print(data.head())
print(data.info())
print(data.isnull().sum())

# 6. Visualization: Spam vs Ham Distribution
plt.figure(figsize=(5,4))
sns.countplot(x=data['v1'])
plt.title("Distribution of Spam and Ham Messages")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()

# 7. Message Length Visualization
data['msg_length'] = data['v2'].apply(len)

plt.figure(figsize=(6,4))
sns.histplot(data=data, x='msg_length', hue='v1', bins=50, kde=True)
plt.title("Message Length Distribution (Spam vs Ham)")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.show()

# 8. Feature and Target Selection
x = data['v2'].values     # messages
y = data['v1'].values     # labels

# 9. Train-Test Split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

# 10. Text Vectorization (Bag of Words)
cv = CountVectorizer()
x_train_vec = cv.fit_transform(x_train)
x_test_vec = cv.transform(x_test)

# 11. Initialize and Train SVM
svc = SVC(kernel='linear')
svc.fit(x_train_vec, y_train)

# 12. Prediction
y_pred = svc.predict(x_test_vec)

# 13. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 14. Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title("Confusion Matrix – SVM Spam Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()
```

## Output:
<img width="722" height="357" alt="image" src="https://github.com/user-attachments/assets/ac7a8048-387b-40eb-9bda-f6db31f63471" />

<img width="940" height="760" alt="image" src="https://github.com/user-attachments/assets/17bb84e3-b5cb-43d1-b228-4ab4c3748cd7" />

<img width="782" height="543" alt="image" src="https://github.com/user-attachments/assets/eb3208fa-5baf-4e21-90bf-a7acd7b1562e" />



## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
