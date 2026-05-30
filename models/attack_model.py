"""
Attack Model - Membership Inference Attack Model
Students need to complete the training and inference functions in this file
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import os


class AttackDataset(Dataset):
    """
    Attack model dataset
    Contains shadow model prediction probabilities and corresponding membership labels (in/out)
    """
    
    def __init__(self, predictions, labels):
        """
        Args:
            predictions: Model prediction probabilities [num_samples, num_classes]
            labels: membership labels (1=in, 0=out) [num_samples]
        """
        self.predictions = predictions
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.predictions[idx], self.labels[idx]


class AttackModel(nn.Module):
    """
    Attack model - Binary Classifier
    Input: target model prediction probabilities distribution
    Output: probability that sample is in the training set
    """
    
    def __init__(self, num_classes=10, hidden_size=64):
        super(AttackModel, self).__init__()
        
        # TODO: Students can design different architectures
        # Hint: Can use fully connected networks, attention mechanisms, etc.
        
        self.network = nn.Sequential(
            nn.Linear(num_classes, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 2)  # Binary classification: in or out
        )
        
    def forward(self, x):
        """
        Forward propagation
        Args:
            x: Prediction probabilities distribution [batch_size, num_classes]
        Returns:
            logits: membership classification logits [batch_size, 2]
        """
        return self.network(x)


def extract_features(predictions, labels_true=None):
    """
    Extract features from prediction probabilities
    
    Hint: Students can design additional features to improve attack performance
    Possible features:
    - Prediction probabilities themselves
    - entropy (Entropy)
    - confidence (Confidence)
    - modified loss (Modified loss)
    
    Args:
        predictions: Prediction probabilities [num_samples, num_classes]
        labels_true: True labels [num_samples] (Optional)
    
    Returns:
        features: feature vector [num_samples, num_features]
    """
    
    # Method 1: Directly use prediction probabilities
    features = predictions
    
    # TODO: Students can add additional features
    # Example: Compute entropy
    # entropy = -torch.sum(predictions * torch.log(predictions + 1e-10), dim=1, keepdim=True)
    # features = torch.cat([predictions, entropy], dim=1)
    
    return features


def train_attack_model(train_loader, test_loader, num_classes=10, epochs=30,
                       save_path='checkpoints/attack/attack_model.pth', device='cpu'):
    """
    TrainAttack model
    
    Task: Students need to complete this function
    
    Args:
        train_loader: Training dataloader (contains shadow model predictions and membership labels)
        test_loader: Test dataloader
        num_classes: number of classes
        epochs: training epochs
        save_path: Model save path
        device: device
    
    Returns:
        model: TrainedAttack model
        history: Training history
    """
    
    # TODO: Studentimplement
    # 1. InitializeAttack model
    model = AttackModel(num_classes=num_classes, hidden_size=64).to(device)
    
    # 2. Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 3. Training loop
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    best_test_acc = 0.0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Attack Model Epoch {epoch+1}/{epochs}')
        for predictions, member_labels in pbar:
            predictions, member_labels = predictions.to(device), member_labels.to(device)
            
            # TODO: implementtraining steps
            optimizer.zero_grad()
            
            # extractfeature（optional）
            features = extract_features(predictions)
            
            # Forward propagation
            outputs = model(features)
            loss = criterion(outputs, member_labels)
            
            # backward propagation
            loss.backward()
            optimizer.step()
            
            # statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += member_labels.size(0)
            correct += predicted.eq(member_labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/(pbar.n+1):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_acc = 100. * correct / total
        avg_loss = running_loss / len(train_loader)
        
        # Evaluation phase
        test_acc = evaluate_attack_model(model, test_loader, device)
        
        # Record history
        history['train_loss'].append(avg_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        print(f'Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%')
        
        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'best_test_accuracy': best_test_acc,
                'history': history
            }, save_path)
    
    print(f'✓ Attack model saved to {save_path}')
    print(f'✓ Best test accuracy: {best_test_acc:.2f}%')
    
    return model, history


def evaluate_attack_model(model, test_loader, device='cpu'):
    """
    EvaluateAttack model
    
    Args:
        model: Attack model
        test_loader: Test dataloader
        device: device
    
    Returns:
        accuracy: attack accuracy
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for predictions, member_labels in test_loader:
            predictions, member_labels = predictions.to(device), member_labels.to(device)
            
            # extractfeature
            features = extract_features(predictions)
            
            # predictions
            outputs = model(features)
            _, predicted = outputs.max(1)
            
            total += member_labels.size(0)
            correct += predicted.eq(member_labels).sum().item()
    
    accuracy = 100. * correct / total
    return accuracy


def inference_membership(model, target_predictions, device='cpu'):
    """
    Use attack model to infer if sample is in training set
    
    Args:
        model: Trained attack model
        target_predictions: target model predictions on samples [num_samples, num_classes]
        device: device
    
    Returns:
        membership_probs: probability of belonging to training set [num_samples]
        membership_labels: Predicted labels (1=in, 0=out) [num_samples]
    """
    model.eval()
    
    with torch.no_grad():
        target_predictions = target_predictions.to(device)
        
        # extractfeature
        features = extract_features(target_predictions)
        
        # predictions
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        
        # Return "in" category probability
        membership_probs = probs[:, 1]  # Assume label 1 represents "in"
        membership_labels = (membership_probs > 0.5).long()
    
    return membership_probs.cpu(), membership_labels.cpu()


def load_attack_model(checkpoint_path, num_classes=10, device='cpu'):
    """
    LoadTrainedAttack model
    
    Args:
        checkpoint_path: checkpoint path
        num_classes: number of classes
        device: device
    
    Returns:
        model: loadedAttack model
    """
    model = AttackModel(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Attack model loaded from {checkpoint_path}")
    print(f"  Best test accuracy: {checkpoint.get('best_test_accuracy', 'N/A')}")
    
    return model


if __name__ == "__main__":
    # TestAttack modelarchitecture
    model = AttackModel(num_classes=10, hidden_size=64)
    
    # TestForward propagation
    dummy_predictions = torch.randn(4, 10)
    dummy_predictions = torch.softmax(dummy_predictions, dim=1)  # Convert to probabilities
    
    output = model(dummy_predictions)
    print(f"Attack model output shape: {output.shape}")  # [4, 2]
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
