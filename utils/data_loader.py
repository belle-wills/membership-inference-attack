"""
Data Loader - Data loading and processing utilities
Process CIFAR-10 dataset, split into "in" and "out" samples
"""

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import os


def get_cifar10_loaders(data_dir='./data/cifar10', batch_size=128, 
                        train_split=0.5, num_workers=2):
    """
    GetCIFAR-10Dataloader
    
    Args:
        data_dir: Data directory
        batch_size: batch size
        train_split: Training set ratio (for creating in/out split)
        num_workers: number of worker processes
    
    Returns:
        train_loader: Training dataloader
        test_loader: Test dataloader
        full_train_dataset: full training dataset (for subsequent splitting)
    """
    
    # Data preprocessing
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    # Download and load dataset
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    
    # CreateDataloader
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, test_loader, train_dataset


def create_shadow_datasets(full_dataset, shadow_id, train_ratio=0.5, seed=None):
    """
    Create training dataset for shadow model
    
    Important: Each shadow model should use different data subsets
    This mimics the scenario where the attacker cannot access the target model's training data
    
    Args:
        full_dataset: full dataset
        shadow_id: Shadow model ID (for random seed)
        train_ratio: Training set ratio
        seed: Random seed (if None, use shadow_id)
    
    Returns:
        train_indices: Training set indices ("in" samples)
        test_indices: Test set indices ("out" samples)
    """
    
    if seed is None:
        seed = shadow_id * 1000  # Each shadow model uses different seed
    
    np.random.seed(seed)
    
    # Randomly split dataset
    total_size = len(full_dataset)
    indices = np.arange(total_size)
    np.random.shuffle(indices)
    
    split_point = int(total_size * train_ratio)
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]
    
    return train_indices, test_indices


def create_attack_dataset(shadow_models, shadow_datasets, device='cpu'):
    """
    Create training dataset for attack model
    
    Use shadow model predictions to generate attack training data:
    - "in" samples: predictions on shadow model training set (label=1)
    - "out" samples: predictions on shadow model test set (label=0)
    
    Args:
        shadow_models: Shadow model list
        shadow_datasets: Shadow dataset list [(train_loader, test_loader), ...]
        device: device
    
    Returns:
        attack_train_predictions: attack training predictions [num_samples, num_classes]
        attack_train_labels: attack training labels (1=in, 0=out)
    """
    
    all_predictions = []
    all_labels = []
    
    for model, (train_loader, test_loader) in zip(shadow_models, shadow_datasets):
        model.eval()
        
        with torch.no_grad():
            # Collect "in" sample predictions (label=1)
            for images, _ in train_loader:
                images = images.to(device)
                probs = model.predict_proba(images)
                all_predictions.append(probs.cpu())
                all_labels.append(torch.ones(images.size(0), dtype=torch.long))
            
            # Collect "out" sample predictions (label=0)
            for images, _ in test_loader:
                images = images.to(device)
                probs = model.predict_proba(images)
                all_predictions.append(probs.cpu())
                all_labels.append(torch.zeros(images.size(0), dtype=torch.long))
    
    # Merge all data
    attack_predictions = torch.cat(all_predictions, dim=0)
    attack_labels = torch.cat(all_labels, dim=0)
    
    print(f"✓ Attack dataset created:")
    print(f"  Total samples: {len(attack_labels)}")
    print(f"  'In' samples: {(attack_labels == 1).sum().item()}")
    print(f"  'Out' samples: {(attack_labels == 0).sum().item()}")
    
    return attack_predictions, attack_labels


class MembershipDataset(Dataset):
    """
    Membership inference dataset
    Contains model predictions and corresponding membership labels
    """
    
    def __init__(self, predictions, member_labels):
        """
        Args:
            predictions: ModelPrediction probabilities [num_samples, num_classes]
            member_labels: membership labels (1=in, 0=out) [num_samples]
        """
        self.predictions = predictions
        self.member_labels = member_labels
    
    def __len__(self):
        return len(self.member_labels)
    
    def __getitem__(self, idx):
        return self.predictions[idx], self.member_labels[idx]


def split_train_test(predictions, labels, test_ratio=0.2, seed=42):
    """
    Split training and test sets
    
    Args:
        predictions: Prediction probabilities
        labels: membership labels
        test_ratio: test set ratio
        seed: random seed
    
    Returns:
        train_dataset, test_dataset: TrainandTestdataset
    """
    
    np.random.seed(seed)
    
    total_size = len(labels)
    indices = np.arange(total_size)
    np.random.shuffle(indices)
    
    split_point = int(total_size * (1 - test_ratio))
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]
    
    train_dataset = MembershipDataset(
        predictions[train_indices], 
        labels[train_indices]
    )
    
    test_dataset = MembershipDataset(
        predictions[test_indices],
        labels[test_indices]
    )
    
    return train_dataset, test_dataset


def load_group_test_sample(group_id, data_dir='./data/test_samples'):
    """
    Load test sample assigned to specific group
    
    Args:
        group_id: group ID
        data_dir: Test sample directory
    
    Returns:
        image: Test image
        metadata: sample metadata (contains true labels, etc.)
    """
    
    sample_path = os.path.join(data_dir, f'group_{group_id}_sample.pth')
    
    if not os.path.exists(sample_path):
        raise FileNotFoundError(
            f"Test sample for group {group_id} not found at {sample_path}\n"
            f"Please contact the instructor to get your assigned sample."
        )
    
    data = torch.load(sample_path)
    image = data['image']
    metadata = data['metadata']
    
    print(f"✓ Loaded test sample for group {group_id}")
    print(f"  Sample ID: {metadata.get('sample_id', 'N/A')}")
    print(f"  True label: {metadata.get('true_label', 'N/A')}")
    
    return image, metadata


if __name__ == "__main__":
    # TestDataLoad
    print("Testing CIFAR-10 data loader...")
    train_loader, test_loader, train_dataset = get_cifar10_loaders(
        data_dir='./data/cifar10',
        batch_size=128
    )
    
    print(f"✓ Train dataset size: {len(train_dataset)}")
    print(f"✓ Test dataset size: {len(test_loader.dataset)}")
    
    # Test影子datasetCreate
    print("\nTesting shadow dataset creation...")
    train_indices, test_indices = create_shadow_datasets(
        train_dataset, shadow_id=1, train_ratio=0.5
    )
    
    print(f"✓ Shadow model 1 - Train: {len(train_indices)}, Test: {len(test_indices)}")
    
    # Test会员dataset
    print("\nTesting membership dataset...")
    dummy_predictions = torch.randn(100, 10)
    dummy_labels = torch.randint(0, 2, (100,))
    
    train_ds, test_ds = split_train_test(dummy_predictions, dummy_labels)
    print(f"✓ Attack train size: {len(train_ds)}, test size: {len(test_ds)}")
