"""
Train attack model script
Usage: python scripts/train_attack.py --num_shadows 3
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from torch.utils.data import DataLoader, Subset
import glob

from models.shadow_model import load_shadow_model
from models.attack_model import train_attack_model
from utils.data_loader import (get_cifar10_loaders, create_shadow_datasets, 
                                create_attack_dataset, split_train_test)


def main():
    parser = argparse.ArgumentParser(description='Train Attack Model for Membership Inference')
    
    parser.add_argument('--num_shadows', type=int, default=3,
                        help='Number of shadow models to use (default: 3)')
    parser.add_argument('--shadow_dir', type=str, default='./checkpoints/shadow',
                        help='Directory containing shadow model checkpoints')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs (default: 30)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for training (default: 256)')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                        help='Ratio of data to use for testing (default: 0.2)')
    parser.add_argument('--data_dir', type=str, default='./data/cifar10',
                        help='Directory for CIFAR-10 data')
    parser.add_argument('--save_path', type=str, default='./checkpoints/attack/attack_model.pth',
                        help='Path to save attack model checkpoint')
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
    print("TRAINING ATTACK MODEL")
    print("="*60)
    print(f"Device: {device}")
    print(f"Number of shadow models: {args.num_shadows}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print("="*60 + "\n")
    
    # Find shadow model checkpoints
    shadow_checkpoints = sorted(glob.glob(os.path.join(args.shadow_dir, 'shadow_model_*.pth')))
    
    if len(shadow_checkpoints) == 0:
        print(f"ERROR: No shadow model checkpoints found in {args.shadow_dir}")
        print("Please train shadow models first using train_shadow.py")
        return
    
    if len(shadow_checkpoints) < args.num_shadows:
        print(f"WARNING: Found only {len(shadow_checkpoints)} shadow models, but requested {args.num_shadows}")
        print(f"Using all available shadow models: {len(shadow_checkpoints)}")
        args.num_shadows = len(shadow_checkpoints)
    
    shadow_checkpoints = shadow_checkpoints[:args.num_shadows]
    
    print(f"Found {len(shadow_checkpoints)} shadow model(s):")
    for i, ckpt in enumerate(shadow_checkpoints, 1):
        print(f"  {i}. {os.path.basename(ckpt)}")
    
    # Load shadow models
    print("\nLoading shadow models...")
    shadow_models = []
    for ckpt in shadow_checkpoints:
        model = load_shadow_model(ckpt, device=device)
        shadow_models.append(model)
    
    # Load full dataset
    print("\nLoading CIFAR-10 dataset...")
    _, _, full_train_dataset = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create dataloader for each shadow model
    print("\nCreating shadow datasets...")
    shadow_datasets = []
    for shadow_id in range(1, args.num_shadows + 1):
        train_indices, test_indices = create_shadow_datasets(
            full_train_dataset,
            shadow_id=shadow_id,
            train_ratio=0.5
        )
        
        train_subset = Subset(full_train_dataset, train_indices)
        test_subset = Subset(full_train_dataset, test_indices)
        
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=False,  # No need to shuffle, just getting predictions
            num_workers=args.num_workers
        )
        
        test_loader = DataLoader(
            test_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
        
        shadow_datasets.append((train_loader, test_loader))
        print(f"  Shadow {shadow_id}: {len(train_indices)} in + {len(test_indices)} out samples")
    
    # Create attack training data
    print("\nGenerating attack training data from shadow models...")
    attack_predictions, attack_labels = create_attack_dataset(
        shadow_models,
        shadow_datasets,
        device=device
    )
    
    # Split training and test sets
    print(f"\nSplitting attack data (test ratio: {args.test_ratio})...")
    train_dataset, test_dataset = split_train_test(
        attack_predictions,
        attack_labels,
        test_ratio=args.test_ratio
    )
    
    print(f"  Attack training set: {len(train_dataset)}")
    print(f"  Attack test set: {len(test_dataset)}")
    
    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0  # Already in memory, no need for multi-processing
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Train attack model
    print(f"\nTraining attack model...\n")
    model, history = train_attack_model(
        train_loader=train_loader,
        test_loader=test_loader,
        num_classes=10,
        epochs=args.epochs,
        save_path=args.save_path,
        device=device
    )
    
    # Print final results
    print("\n" + "="*60)
    print("ATTACK MODEL TRAINING COMPLETED")
    print("="*60)
    print(f"Final Training Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"Final Test Accuracy: {history['test_acc'][-1]:.2f}%")
    print(f"Best Test Accuracy: {max(history['test_acc']):.2f}%")
    print(f"Model saved to: {args.save_path}")
    print("="*60)
    
    # Hint
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("You can now run the membership inference attack:")
    print("  python scripts/evaluate.py --group_id YOUR_GROUP_ID")
    print("="*60)


if __name__ == '__main__':
    main()
