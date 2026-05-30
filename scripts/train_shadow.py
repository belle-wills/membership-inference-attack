"""
Train shadow model script
Usage: python scripts/train_shadow.py --shadow_id 1 --epochs 50
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from torch.utils.data import DataLoader, Subset

from models.shadow_model import train_shadow_model
from utils.data_loader import get_cifar10_loaders, create_shadow_datasets


def main():
    parser = argparse.ArgumentParser(description='Train Shadow Models for Membership Inference Attack')
    
    parser.add_argument('--shadow_id', type=int, required=True,
                        help='Shadow model ID (e.g., 1, 2, 3...)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training (default: 128)')
    parser.add_argument('--train_ratio', type=float, default=0.5,
                        help='Ratio of data to use for training (default: 0.5)')
    parser.add_argument('--data_dir', type=str, default='./data/cifar10',
                        help='Directory for CIFAR-10 data')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/shadow',
                        help='Directory to save shadow model checkpoints')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of data loading workers (default: 2)')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print("="*60)
    print(f"TRAINING SHADOW MODEL {args.shadow_id}")
    print("="*60)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Train ratio: {args.train_ratio}")
    print("="*60 + "\n")
    
    # Load full dataset
    print("Loading CIFAR-10 dataset...")
    _, _, full_train_dataset = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create data split for this shadow model
    print(f"\nCreating data split for shadow model {args.shadow_id}...")
    train_indices, test_indices = create_shadow_datasets(
        full_train_dataset, 
        shadow_id=args.shadow_id,
        train_ratio=args.train_ratio
    )
    
    print(f"  Training samples ('in'): {len(train_indices)}")
    print(f"  Testing samples ('out'): {len(test_indices)}")
    
    # Create data subset
    train_subset = Subset(full_train_dataset, train_indices)
    test_subset = Subset(full_train_dataset, test_indices)
    
    # Create dataloader
    train_loader = DataLoader(
        train_subset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda')
    )
    
    test_loader = DataLoader(
        test_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda')
    )
    
    # Train shadow model
    print(f"\nTraining shadow model {args.shadow_id}...\n")
    model, history = train_shadow_model(
        shadow_id=args.shadow_id,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        save_dir=args.save_dir,
        device=device
    )
    
    # Print final results
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"Final Training Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"Final Test Accuracy: {history['test_acc'][-1]:.2f}%")
    print(f"Model saved to: {os.path.join(args.save_dir, f'shadow_model_{args.shadow_id}.pth')}")
    print("="*60)


if __name__ == '__main__':
    main()
