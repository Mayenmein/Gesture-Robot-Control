import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import glob

import random

def set_seed(seed=42):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # If using GPU
    np.random.seed(seed)
    random.seed(seed)
    # This ensures that the CUDA convolution algorithms are deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Call the function before you do anything else
set_seed(42)


# 1. Custom Dataset Class
class GestureDataset(Dataset):
    def __init__(self, csv_files):
        data_list = []
        labels = []
        
        for file in csv_files:
            df = pd.read_csv(file)
            label = file.split('/')[-1].replace('.csv', '')
            data_list.append(df.values)
            labels.extend([label] * len(df))
            
        self.X = np.vstack(data_list).astype(np.float32)
        self.y_labels = labels
        
        # Encode labels (fist=0, palm=1, point=2)
        self.encoder = LabelEncoder()
        self.y = self.encoder.fit_transform(self.y_labels)
        
    def __len__(self): return len(self.X)
    
    def __getitem__(self, idx):
        # Normalization: Make all points relative to the wrist (first 3 coords)
        landmarks = self.X[idx].reshape(-1, 3)
        wrist = landmarks[0]
        normalized_landmarks = (landmarks - wrist).flatten()
        
        return torch.tensor(normalized_landmarks), torch.tensor(self.y[idx], dtype=torch.long)

# 2. Define the Neural Network Architecture
class GestureNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(GestureNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

# 3. Training Setup
files = glob.glob("data/raw/*.csv")
dataset = GestureDataset(files)
train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2)

train_loader = DataLoader(dataset, batch_size=16, sampler=torch.utils.data.SubsetRandomSampler(train_idx))
val_loader = DataLoader(dataset, batch_size=16, sampler=torch.utils.data.SubsetRandomSampler(val_idx))

model = GestureNet(input_size=63, num_classes=len(dataset.encoder.classes_))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training Loop
print("Starting training...")
for epoch in range(50):
    model.train()
    total_loss = 0
    correct_train = 0
    total_train = 0
    
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        # Calculate training accuracy
        _, predicted = torch.max(outputs.data, 1)
        total_train += batch_y.size(0)
        correct_train += (predicted == batch_y).sum().item()
    
    # Validation phase
    model.eval()
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            total_val += batch_y.size(0)
            correct_val += (predicted == batch_y).sum().item()
    
    train_accuracy = correct_train / total_train
    val_accuracy = correct_val / total_val
    
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/50, Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_accuracy:.4f}, Val Acc: {val_accuracy:.4f}")

# 5. Save Model
torch.save(model.state_dict(), "models/gesture_model.pth")
import pickle
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(dataset.encoder, f)
print("Model and Encoder saved!")