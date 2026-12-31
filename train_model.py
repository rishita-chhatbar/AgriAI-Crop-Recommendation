import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

os.makedirs('models', exist_ok=True)

# Excel file load karein
df = pd.read_excel('Crop Recommendation Dataset.xlsx')
df.columns = df.columns.str.strip()

# Exact 4 features aur target column
X = df[['Temperature', 'Humidity', 'pH', 'Rainfall']]
y = df['Label']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy Check
preds = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")

# Joblib se model save karein
joblib.dump(model, 'models/crop_model.joblib')
print("Success! Model 'models/crop_model.joblib' mein save ho gaya hai.")
