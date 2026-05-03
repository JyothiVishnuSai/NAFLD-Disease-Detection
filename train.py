import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from models.architecture import get_model

# Constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 10
LR = 0.001
WEIGHTS_PATH = r"C:\Users\jvsti\Downloads\resnet50-11ad3fa6 (1).pth"

class NAFLDDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform
        self.features = ['Age', 'Gender(Female=1,Male=2)', 'BMI', 'Waist_cm', 'ALT', 'AST', 
                         'Glucose', 'Cholesterol', 'LDL', 'HDL', 'Triglycerides']
        self.target = 'Liver Grade( Normal=0, Benign=1, Malignant=2)'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load Image
        image = Image.open(row['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # Load Clinical
        clinical = torch.tensor(row[self.features].values.astype('float32'))
        
        # Load Label
        label = torch.tensor(row[self.target], dtype=torch.long)
        
        return image, clinical, label

def train():
    # 1. Loading data
    df = pd.read_csv('processed_dataset.csv')
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Liver Grade( Normal=0, Benign=1, Malignant=2)'])
    
    # 2. Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 3. DataLoaders
    train_ds = NAFLDDataset(train_df, train_transform)
    val_ds = NAFLDDataset(val_df, val_transform)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    # 4. Initialize Model
    model = get_model().to(DEVICE)
    
    # Load ResNet weights if available (partial load)
    if os.path.exists(WEIGHTS_PATH):
        print(f"Loading weights from {WEIGHTS_PATH}...")
        state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        # Filter out weights that don't match (like final FC)
        model_dict = model.resnet.state_dict()
        state_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
        model.resnet.load_state_dict(state_dict, strict=False)
    
    # 5. Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 6. Training Loop
    print("Training started...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, clinical, labels in train_loader:
            images, clinical, labels = images.to(DEVICE), clinical.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images, clinical)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(train_loader):.4f}")
        
    # 7. Save Model
    torch.save(model.state_dict(), 'models/hybrid_nafld_best.pth')
    print("Model saved to models/hybrid_nafld_best.pth")

if __name__ == "__main__":
    train()
