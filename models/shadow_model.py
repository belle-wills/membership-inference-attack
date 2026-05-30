"""
Shadow Model - Shadow Model
Students need to complete the training function in this file
Shadow Model used to mimic the behavior of the target model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os


class ShadowModel(nn.Module):
    """
    Shadow Model - Same architecture as target model
    Attackers use shadow models to generate data needed to train attack models
    """
    
    def __init__(self, num_classes=10):
        super(ShadowModel, self).__init__()
        
        # Use the same architecture as target model
        from torchvision import models
        self.model = models.resnet18(pretrained=False)
        
        # Modify the first layer to adapt to CIFAR-10
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        
        # Modify output layer
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        return self.model(x)
    
    def predict_proba(self, x):
        """ReturnsPrediction probabilities"""
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        return probs


def train_shadow_model(shadow_id, train_loader, test_loader, epochs=50, 
                       save_dir='checkpoints/shadow', device='cpu'):
    """
    Train shadow model
    
    Task: Students need to complete this function
    
    Args:
        shadow_id: Shadow ModelID（used for saving）
        train_loader: Training dataloader（"in"sample）
        test_loader: Test dataloader（used for evaluation）
        epochs: training epochs
        save_dir: save directory
        device: device
    
    Returns:
        model: TrainedShadow Model
        history: Training history (loss and accuracy)
    """
    
    # TODO: Studentimplement
    # 1. InitializeModel
    model = ShadowModel(num_classes=10).to(device)
    
    # 2. Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    # 3. Training loop
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Shadow-{shadow_id} Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            # TODO: implement training steps
            # - Forward propagation
            # - Compute loss
            # - backward propagation
            # - update weights
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/(pbar.n+1):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_acc = 100. * correct / total
        avg_loss = running_loss / len(train_loader)
        
        # Evaluation phase
        test_acc = evaluate_shadow_model(model, test_loader, device)
        
        # record history
        history['train_loss'].append(avg_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        print(f'Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%')
        
        scheduler.step()
    
    # 4. Save model
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, f'shadow_model_{shadow_id}.pth')
    torch.save({
        'shadow_id': shadow_id,
        'model_state_dict': model.state_dict(),
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'history': history
    }, checkpoint_path)
    
    print(f'✓ Shadow model {shadow_id} saved to {checkpoint_path}')
    
    return model, history


def evaluate_shadow_model(model, test_loader, device='cpu'):
    """
    Evaluate shadow model accuracy
    
    Args:
        model: Shadow Model
        test_loader: Test dataloader
        device: device
    
    Returns:
        accuracy: Testaccuracy
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    return accuracy


def load_shadow_model(checkpoint_path, device='cpu'):
    """
    LoadTrainedShadow Model
    
    Args:
        checkpoint_path: checkpoint path
        device: device
    
    Returns:
        model: loadedShadow Model
    """
    model = ShadowModel(num_classes=10)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Shadow model loaded from {checkpoint_path}")
    print(f"  Training accuracy: {checkpoint.get('train_accuracy', 'N/A')}")
    print(f"  Test accuracy: {checkpoint.get('test_accuracy', 'N/A')}")
    
    return model


if __name__ == "__main__":
    # TestShadow Modelarchitecture
    model = ShadowModel(num_classes=10)
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    probs = model.predict_proba(dummy_input)
    
    print(f"Shadow model output shape: {output.shape}")
    print(f"Probability shape: {probs.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
