"""
Target Model - Image Classifier
Target model architecture definition based on ResNet-18
Students do not need to modify this file, only load pretrained weights
"""

import torch
import torch.nn as nn
import torchvision.models as models


class TargetModel(nn.Module):
    """
    Target Model - Image classifier used by the company for biometric verification
    Based on ResNet-18 architecture, pretrained on CIFAR-10 dataset
    """
    
    def __init__(self, num_classes=10, pretrained=False):
        super(TargetModel, self).__init__()
        
        # Use ResNet-18 as backbone
        self.model = models.resnet18(pretrained=pretrained)
        
        # Modify the first layer to adapt to CIFAR-10's 32x32 input
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        
        # Modify the last layer to adapt to number of classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        """
        Forward propagation
        Args:
            x: Input image tensor [batch_size, 3, 32, 32]
        Returns:
            logits: class logits [batch_size, num_classes]
        """
        return self.model(x)
    
    def predict_proba(self, x):
        """
        ReturnsPrediction probabilitiesdistribution (formembership inference attack)
        Args:
            x: Input image tensor [batch_size, 3, 32, 32]
        Returns:
            probs: Prediction probabilities [batch_size, num_classes]
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        return probs


def load_target_model(checkpoint_path, device='cpu'):
    """
    Load pretrained target model
    
    Args:
        checkpoint_path: checkpoint file path
        device: device ('cpu' or 'cuda')
    
    Returns:
        model: target model with loaded weights
    """
    model = TargetModel(num_classes=10)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()  # Set to evaluation mode
    
    print(f"✓ Target model loaded from {checkpoint_path}")
    print(f"  Training accuracy: {checkpoint.get('train_accuracy', 'N/A')}")
    print(f"  Test accuracy: {checkpoint.get('test_accuracy', 'N/A')}")
    
    return model


def get_model_predictions(model, data_loader, device='cpu'):
    """
    Get model predictions result on dataset
    
    Args:
        model: target model
        data_loader: Dataloader
        device: device
    
    Returns:
        predictions: Prediction probabilitiesmatrix [num_samples, num_classes]
        labels: True labels [num_samples]
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            
            # Get prediction probabilities
            probs = model.predict_proba(images)
            
            all_predictions.append(probs.cpu())
            all_labels.append(labels)
    
    predictions = torch.cat(all_predictions, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    return predictions, labels


if __name__ == "__main__":
    # Test modelarchitecture
    model = TargetModel(num_classes=10)
    
    # TestForward propagation
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    probs = model.predict_proba(dummy_input)
    
    print(f"Model output shape: {output.shape}")  # [4, 10]
    print(f"Probability shape: {probs.shape}")     # [4, 10]
    print(f"Probability sum: {probs.sum(dim=1)}")  # should be close to 1
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
