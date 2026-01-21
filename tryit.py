import sys
import io
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
import numpy as np
import os
import joblib

# Change the default encoding to UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Step 1: Data Preprocessing
# Load the dataset
df = pd.read_csv('Dataset.csv')

# Drop any unnamed or irrelevant columns
df = df.drop(columns=[col for col in df.columns if 'Unnamed' in col or '#NAME?' in col])

# Convert columns to numeric, coercing errors to NaN
numeric_columns = ['Temp_Min', 'Temp_Max', 'Pressure_Min', 'Pressure_Max', 'Performance', 'Selectivity']
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill NaN values in numeric columns with the mean of the column
df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

# Combine Temp_Min and Temp_Max into a single Temp column
df['Temp'] = (df['Temp_Min'] + df['Temp_Max']) / 2

# Combine Pressure_Min and Pressure_Max into a single Pressure column
df['Pressure'] = (df['Pressure_Min'] + df['Pressure_Max']) / 2

# Filter for the best catalyst for each reaction + condition set
# This ensures the model learns the optimal catalyst and removes conflicting labels
print(f"Original dataset size: {len(df)}")
# We sort by Performance then Selectivity descending to pick the best
df = df.sort_values(by=['Performance', 'Selectivity'], ascending=False)
df = df.drop_duplicates(subset=['Reactant_1', 'Reactant_2', 'Product', 'Temp', 'Pressure'])
print(f"Filtered dataset size (best catalysts only): {len(df)}")

# Define features and target
# REMOVE Performance, Selectivity, and Catalyst_Type from features as they are not available at inference
X = df[['Reactant_1', 'Reactant_2', 'Product', 'Temp', 'Pressure']]
y = df['Best_Catalyst']

# Fill missing values in categorical columns with 'missing'
categorical_columns = X.select_dtypes(include=['object']).columns
X = X.copy()
X[categorical_columns] = X[categorical_columns].fillna('missing')

# Encode the target variable (y) into numeric labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
joblib.dump(label_encoder, 'label_encoder.joblib')

# Identify categorical and numeric columns for preprocessing
numeric_features = ['Temp', 'Pressure']
categorical_features = ['Reactant_1', 'Reactant_2', 'Product']

# Create a preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist'), categorical_features)
    ])

# Apply preprocessing
X_preprocessed = preprocessor.fit_transform(X)
joblib.dump(preprocessor, 'preprocessor.joblib')

# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_preprocessed, y_encoded, test_size=0.2, random_state=42)

# Step 2: Model Design
from model import CatalystOptimizer

# Define the model
input_size = X_train.shape[1]
hidden_size = 128 # Increased from 64
output_size = len(label_encoder.classes_)
model = CatalystOptimizer(input_size, hidden_size, output_size)

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Step 3: Training
# Convert data to PyTorch tensors
X_train_tensor = torch.tensor(X_train.toarray(), dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_val_tensor = torch.tensor(X_val.toarray(), dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

# Training loop
num_epochs = 200 # Increased from 100
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        val_loss = criterion(val_outputs, y_val_tensor)

        # Calculate accuracy
        _, predicted = torch.max(val_outputs, 1)
        correct = (predicted == y_val_tensor).sum().item()
        accuracy = correct / y_val_tensor.size(0)

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}, Val Acc: {accuracy:.4f}')

# Save the trained model
model_save_path = 'catalyst_optimizer_model.pth'
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to {model_save_path}")

# Step 4: Inference
def predict_catalyst(reactant_1, reactant_2, product, temp=None, pressure=None):
    # Load the saved model and preprocessors
    loaded_label_encoder = joblib.load('label_encoder.joblib')
    loaded_preprocessor = joblib.load('preprocessor.joblib')

    input_size = X_train.shape[1] # Use the same as training
    output_size = len(loaded_label_encoder.classes_)
    model = CatalystOptimizer(input_size, hidden_size, output_size)
    model.load_state_dict(torch.load(model_save_path))
    model.eval()

    # Create a DataFrame with the input data
    input_data = pd.DataFrame({
        'Reactant_1': [reactant_1],
        'Reactant_2': [reactant_2],
        'Product': [product],
        'Temp': [temp if temp is not None else df['Temp'].mean()],
        'Pressure': [pressure if pressure is not None else df['Pressure'].mean()]
    })

    # Apply preprocessing
    input_data_preprocessed = loaded_preprocessor.transform(input_data)

    # Convert to tensor
    input_tensor = torch.tensor(input_data_preprocessed.toarray(), dtype=torch.float32)

    # Make prediction
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)

    # Decode the predicted label back to the original catalyst name
    predicted_catalyst = loaded_label_encoder.inverse_transform([predicted.item()])[0]

    # Check if notes are available for the predicted catalyst in the original dataset
    note = df[df['Best_Catalyst'] == predicted_catalyst]['Notes'].values
    note = note[0] if len(note) > 0 else "No specific note available."

    return {
        'Optimal Catalyst': predicted_catalyst,
        'Note': note
    }

# Main program
if __name__ == "__main__":
    # Test prediction
    print("\nTesting prediction with sample input...")
    sample_res = predict_catalyst("H2", "Ethylene", "Ethane", 25.0, 1.0)
    print(sample_res)
