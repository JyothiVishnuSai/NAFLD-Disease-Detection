import torch
import torch.nn as nn
from torchvision import models

class HybridNAFLDModel(nn.Module):
    def __init__(self, num_clinical_features, num_classes=3):
        super(HybridNAFLDModel, self).__init__()
        
        # 1. Image Branch (ResNet50)
        self.resnet = models.resnet50(pretrained=False) # We will load local weights if needed
        # Remove the last fully connected layer
        self.image_feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        
        # 2. Clinical Branch (MLP)
        self.clinical_branch = nn.Sequential(
            nn.Linear(num_clinical_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 3. Fusion Layer
        self.fusion = nn.Sequential(
            nn.Linear(self.image_feature_dim + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, image, clinical_data):
        # Extract image features
        img_features = self.resnet(image) # [Batch, 2048]
        
        # Extract clinical features
        clin_features = self.clinical_branch(clinical_data) # [Batch, 32]
        
        # Concatenate
        combined = torch.cat((img_features, clin_features), dim=1)
        
        # Final Classification
        logits = self.fusion(combined)
        return logits

def get_model(num_clinical=11, num_classes=3):
    return HybridNAFLDModel(num_clinical, num_classes)
