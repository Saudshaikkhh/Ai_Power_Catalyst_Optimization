import sys
import io
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import os
import joblib

# Change the default encoding to UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    # Drop any unnamed or irrelevant columns
    df = df.drop(columns=[col for col in df.columns if 'Unnamed' in col or '#NAME?' in col])

    # Convert columns to numeric
    numeric_columns = ['Temp_Min', 'Temp_Max', 'Pressure_Min', 'Pressure_Max', 'Performance', 'Selectivity']
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Fill NaN values
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

    # Calculate average Temp and Pressure
    df['Temp'] = (df['Temp_Min'] + df['Temp_Max']) / 2
    df['Pressure'] = (df['Pressure_Min'] + df['Pressure_Max']) / 2

    # Drop min/max columns
    df = df.drop(columns=['Temp_Min', 'Temp_Max', 'Pressure_Min', 'Pressure_Max'])

    # Fill missing values in categorical columns
    categorical_columns = df.select_dtypes(include=['object']).columns
    df[categorical_columns] = df[categorical_columns].fillna('missing')

    # Filter for the best catalyst per reaction to remove noise/conflicts
    # We define "best" as highest Performance, then highest Selectivity
    input_cols = ['Reactant_1', 'Reactant_2', 'Product', 'Temp', 'Pressure']
    df = df.sort_values(by=['Performance', 'Selectivity'], ascending=False)
    df_best = df.drop_duplicates(subset=input_cols).copy()

    print(f"Original dataset size: {len(df)}")
    print(f"Cleaned dataset size (best catalyst per reaction): {len(df_best)}")

    return df_best, df # Return both cleaned and original for notes lookup

# Step 1: Data Preprocessing
df_best, df_original = load_and_clean_data('Dataset.csv')

# Define features and target
# REMOVE LEAKAGE: Catalyst_Type, Performance, Selectivity are NOT known at prediction time
X = df_best[['Reactant_1', 'Reactant_2', 'Product', 'Temp', 'Pressure']]
y = df_best['Best_Catalyst']

# Encode the target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Preprocessing for features
categorical_cols = ['Reactant_1', 'Reactant_2', 'Product']
numeric_cols = ['Temp', 'Pressure']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])

# Apply preprocessing
X_preprocessed = preprocessor.fit_transform(X).astype(np.float32)

# Split data - using a smaller validation set to keep more for training
X_train, X_val, y_train, y_val = train_test_split(X_preprocessed, y_encoded, test_size=0.05, random_state=42)

# Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

# Create DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Step 2: Model Design
class CatalystOptimizer(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(CatalystOptimizer, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, output_size)
        )

    def forward(self, x):
        return self.network(x)

input_size = X_train.shape[1]
hidden_size = 1024
output_size = len(label_encoder.classes_)
model = CatalystOptimizer(input_size, hidden_size, output_size)

# Loss and optimizer
# Use label smoothing to handle potentially noisy/conflicting labels
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

# Step 3: Training
num_epochs = 500
best_val_acc = 0
patience = 50 # More patience for small dataset
no_improve = 0

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        val_loss = criterion(val_outputs, y_val_tensor)
        _, predicted = torch.max(val_outputs, 1)
        val_acc = (predicted == y_val_tensor).sum().item() / y_val_tensor.size(0)

        train_outputs = model(X_train_tensor)
        _, train_predicted = torch.max(train_outputs, 1)
        train_acc = (train_predicted == y_train_tensor).sum().item() / y_train_tensor.size(0)

    scheduler.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'catalyst_optimizer_model.pth')
        no_improve = 0
    else:
        no_improve += 1

    if no_improve >= patience:
        print("Early stopping")
        break

# Save preprocessor and label encoder
joblib.dump(preprocessor, 'preprocessor.joblib')
joblib.dump(label_encoder, 'label_encoder.joblib')
# Also save the original dataframe for notes lookup in serving
df_original.to_csv('cleaned_dataset_with_notes.csv', index=False)

print(f"Best Validation Accuracy: {best_val_acc:.4f}")

# Step 4: Inference
def predict_catalyst(reactant_1, reactant_2, product, temp=None, pressure=None):
    # This is for internal testing in this script
    model = CatalystOptimizer(input_size, hidden_size, output_size)
    model.load_state_dict(torch.load('catalyst_optimizer_model.pth'))
    model.eval()

    input_data = pd.DataFrame({
        'Reactant_1': [reactant_1],
        'Reactant_2': [reactant_2],
        'Product': [product],
        'Temp': [temp if temp is not None else df_best['Temp'].mean()],
        'Pressure': [pressure if pressure is not None else df_best['Pressure'].mean()]
    })

    input_data_preprocessed = preprocessor.transform(input_data)
    if hasattr(input_data_preprocessed, 'toarray'):
        input_data_preprocessed = input_data_preprocessed.toarray()
    input_tensor = torch.tensor(input_data_preprocessed, dtype=torch.float32)

    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)

    predicted_catalyst = label_encoder.inverse_transform([predicted.item()])[0]

    # Get notes from original dataset
    note_matches = df_original[df_original['Best_Catalyst'] == predicted_catalyst]['Notes'].values
    note = note_matches[0] if len(note_matches) > 0 else "No specific note available."

    return {
        'Optimal Catalyst': predicted_catalyst,
        'Note': note
    }

if __name__ == "__main__":
    # Test prediction
    print("\nTesting prediction...")
    # Using the first row of df_best as test
    row = df_best.iloc[0]
    print(f"Input: {row['Reactant_1']}, {row['Reactant_2']}, {row['Product']}, {row['Temp']}, {row['Pressure']}")
    print(f"Expected: {row['Best_Catalyst']}")
    res = predict_catalyst(row['Reactant_1'], row['Reactant_2'], row['Product'], row['Temp'], row['Pressure'])
    print(f"Predicted: {res['Optimal Catalyst']}")
