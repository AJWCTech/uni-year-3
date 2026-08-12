# Import required libraries
import pandas as pd # Manipulation and analysis of data
from sklearn.tree import DecisionTreeClassifier # Scikit-learn decision tree model
from sklearn.model_selection import train_test_split # Split dataset into training and testing
from sklearn import metrics # Model evalusation metrics
from sklearn.preprocessing import LabelEncoder # Label encoding and feature scaling

import tensorflow as tf # Deep learning library
import numpy as np # Import NumPy
from tensorflow import keras # Build and train neural networks

# Defined function MLModel to implement Decision tree model
def MLModel():
    column_names = ['latitude', 'longitude', 'elevation', 'speed', 'TransportMethod'] # Define column names for dataset
    pima = pd.read_csv("GPS datasetcsv.csv", names=column_names) # Read dataset from CSV file
    feature_cols = ['latitude', 'longitude', 'elevation', 'speed'] # Define feature columns
    
    # Extract feature x and target y
    X = pima[feature_cols]
    y = pima.TransportMethod

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1) # Split data into 70% training and 30% testing

    clf = DecisionTreeClassifier() # Initialise decision tree classifier
    clf = clf.fit(X_train, y_train) # Train decision tree model on data

    y_pred = clf.predict(X_test) # Predict target values for testing data

    print("Decision Tree Accuracy: ", metrics.accuracy_score(y_test, y_pred), "%") # Print accuracy of decision tree

# Define convolutional neural network function
def CNN():
    column_names = ['latitude', 'longitude', 'elevation', 'speed', 'TransportMethod'] # Define column names for dataset
    pima = pd.read_csv("GPS datasetcsv.csv", names=column_names) # Read dataset from CSV file
    feature_cols = ['latitude', 'longitude', 'elevation', 'speed'] # Define feature columns

    # Extract feature x and target y
    X = pima[feature_cols]
    y = pima.TransportMethod

    # Encode the 'TransportMethod' column using LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y)  
    # This will transform string labels into numerical labels.

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1) # Split data into 70% training and 30% testing

    # Flatten data for Dense layers
    X_train_flattened = X_train.values.reshape(len(X_train), 4)
    X_test_flattened = X_test.values.reshape(len(X_test), 4)
    
    # y_train and y_test are now numerical labels due to LabelEncoder
    # Define a sequential model using Keras
    model = keras.Sequential([
        keras.layers.Input(shape=(4,)), # Input layer that specifies shape of input data
        keras.layers.Dense(10, activation='sigmoid'), # Each neuron will have a value between 1 and 0
    ])
    # Compile model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(X_train_flattened, y_train, epochs=10) # Train model on data for 10 epochs
    _, test_acc = model.evaluate(X_test_flattened, y_test) # Evaluate model of data
    print("CNN Neural Network Accuracy:", test_acc, "%") # Print accuracy
  
print("Machine Learning Model:\n")
MLModel() # Call function
CNN() # Call function