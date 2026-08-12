import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
import numpy as np

# Dictionary to store accuracy metrics
accuracy_summary = {
    "Model": [],
    "Overall Accuracy (%)": [],
    "Stationary Accuracy (%)": [],
    "Walking Accuracy (%)": [],
    "Driving Accuracy (%)": []
}
confusion_matrix_labels = ["Stationary", "Walking", "Driving"]

def MLModel():
    global ml_cm
    pima = pd.read_csv("GPS datasetcsv.csv")
    feature_cols = ['latitude', 'longitude', 'elevation', 'speed']
    X = pima[feature_cols]
    y = pima.TransportMethod

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

    # Train the Decision Tree Classifier
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Store Confusion Matrix and Labels for later display
    ml_cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 3])

    # Calculate overall accuracy
    overall_accuracy = accuracy_score(y_test, y_pred) * 100

    # Calculate individual class accuracies
    stationary_mask = (y_test == 0)
    walking_mask = (y_test == 1)
    driving_mask = (y_test == 3)
    stationary_accuracy = accuracy_score(y_test[stationary_mask], y_pred[stationary_mask]) * 100
    walking_accuracy = accuracy_score(y_test[walking_mask], y_pred[walking_mask]) * 100
    driving_accuracy = accuracy_score(y_test[driving_mask], y_pred[driving_mask]) * 100

    # Print metrics & Store in summary dictionary
    print(f"\nDecision Tree Accuracy: {overall_accuracy:.2f}%")
    print(f"Stationary Accuracy: {stationary_accuracy:.2f}%")
    print(f"Walking Accuracy: {walking_accuracy:.2f}%")
    print(f"Driving Accuracy: {driving_accuracy:.2f}%")
    accuracy_summary["Model"].append("Decision Tree")
    accuracy_summary["Overall Accuracy (%)"].append(overall_accuracy)
    accuracy_summary["Stationary Accuracy (%)"].append(stationary_accuracy)
    accuracy_summary["Walking Accuracy (%)"].append(walking_accuracy)
    accuracy_summary["Driving Accuracy (%)"].append(driving_accuracy)

def CNN():
    global cnn_cm
    pima = pd.read_csv("GPS datasetcsv.csv")
    feature_cols = ['latitude', 'longitude', 'elevation', 'speed']
    X = pima[feature_cols]
    y = pima['TransportMethod']  # 0 = Stationary, 1 = Walking, 3 = Driving

    y = y.replace({3: 2})  # Replace 3 for 2 as no data using this value.

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)
    X_train_flattened = X_train.values.reshape(len(X_train), 4)
    X_test_flattened = X_test.values.reshape(len(X_test), 4)

    model = keras.Sequential([
        keras.layers.Dense(10, input_shape=(4,), activation='sigmoid'),
        keras.layers.Dense(3, activation='softmax')  # 3 output classes
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Train the model
    model.fit(X_train_flattened, y_train, epochs=35)

    # Predict classes for test data
    y_pred = model.predict(X_test_flattened).argmax(axis=1)

    # Restore original labels for confusion matrix
    y_test = y_test.reset_index(drop=True).replace({2: 3})  # Reset index and replace `2` back to `3`
    y_pred = pd.Series(y_pred).replace({2: 3})

    # Create boolean masks
    stationary_mask = (y_test == 0)
    walking_mask = (y_test == 1)
    driving_mask = (y_test == 3)

    # Calculate individual class accuracies
    stationary_accuracy = accuracy_score(y_test[stationary_mask], y_pred[stationary_mask]) * 100
    walking_accuracy = accuracy_score(y_test[walking_mask], y_pred[walking_mask]) * 100
    driving_accuracy = accuracy_score(y_test[driving_mask], y_pred[driving_mask]) * 100

    # Store Confusion Matrix and Labels for later display
    cnn_cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 3])

    # Calculate overall accuracy
    overall_accuracy = accuracy_score(y_test, y_pred) * 100

    # Print metrics & Store in summary dictionary
    print(f"\nNeural Network Accuracy: {overall_accuracy:.2f}%")
    print(f"Stationary Accuracy: {stationary_accuracy:.2f}%")
    print(f"Walking Accuracy: {walking_accuracy:.2f}%")
    print(f"Driving Accuracy: {driving_accuracy:.2f}%")
    accuracy_summary["Model"].append("Convolutional Neural Network")
    accuracy_summary["Overall Accuracy (%)"].append(overall_accuracy)
    accuracy_summary["Stationary Accuracy (%)"].append(stationary_accuracy)
    accuracy_summary["Walking Accuracy (%)"].append(walking_accuracy)
    accuracy_summary["Driving Accuracy (%)"].append(driving_accuracy)

print("\nMachine Learning Model:\n")
MLModel()
print("\nNeural Network Model:\n")
CNN()

# Generate a summary table
summary_table = pd.DataFrame(accuracy_summary)
print("\nSummary Table:")
print(summary_table.to_string(index=False))

# Display both confusion matrices at the end
plt.figure(figsize=(12, 6))

# ML Model Confusion Matrix
plt.subplot(1, 2, 1)
disp_ml = ConfusionMatrixDisplay(confusion_matrix=ml_cm, display_labels=confusion_matrix_labels)
disp_ml.plot(cmap='Blues', ax=plt.gca())
plt.title("Decision Tree Confusion Matrix")

# CNN Model Confusion Matrix
plt.subplot(1, 2, 2)
disp_cnn = ConfusionMatrixDisplay(confusion_matrix=cnn_cm, display_labels=confusion_matrix_labels)
disp_cnn.plot(cmap='Blues', ax=plt.gca())
plt.title("CNN Confusion Matrix")

plt.tight_layout()
plt.show()