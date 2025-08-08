from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import pandas as pd
import pickle
import json

# Load model
with open("models/random_forest_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Load test data
test_data = pd.read_csv("data/interim/test_bow.csv")
x_test = test_data.drop(columns=['sentiment']).values
y_test = test_data['sentiment'].values

# Predict
y_pred = model.predict(x_test)

# Get class labels from model
model_classes = model.classes_
y_proba = model.predict_proba(x_test)

# Handle binary and multiclass roc_auc safely
if len(model_classes) > 2:
    y_test_bin = label_binarize(y_test, classes=model_classes)
    roc_auc = roc_auc_score(y_test_bin, y_proba, multi_class='ovr', average='weighted')
else:
    y_test_bin = label_binarize(y_test, classes=model_classes).ravel()
    roc_auc = roc_auc_score(y_test_bin, y_proba[:, 1])  # Only use proba for class 1

# Compute metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')

# Save metrics
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "roc_auc": roc_auc,
}

with open("reports/evaluation_metrics.json", "w") as metrics_file:
    json.dump(metrics, metrics_file, indent=4)
