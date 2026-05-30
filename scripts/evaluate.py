"""
Evaluation script - Perform membership inference attack
Usage: python scripts/evaluate.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import json
from datetime import datetime

from models.target_model import load_target_model
from models.attack_model import load_attack_model, inference_membership


def normalise_test_samples(raw_samples):
    """
    Handles different saved test sample formats.
    Expected original format:
        [{"image": tensor, "metadata": {...}}, ...]
    Possible alternative:
        {"samples": [...]}
        {"test_samples": [...]}
        {"images": tensor/list, "labels": ..., "membership": ...}
    """

    if isinstance(raw_samples, dict):
        if "image" in raw_samples and "metadata" in raw_samples:
            images = raw_samples["image"]
            metadata = raw_samples["metadata"]

            samples = []

            # If image is a batch of images: [N, C, H, W]
            if hasattr(images, "dim") and images.dim() == 4:
                for i in range(images.shape[0]):
                    if isinstance(metadata, list):
                        meta = metadata[i]
                    elif isinstance(metadata, dict):
                        meta = {
                            key: value[i] if isinstance(value, (list, tuple)) else value
                            for key, value in metadata.items()
                        }
                    else:
                        meta = {}

                    samples.append({
                        "image": images[i],
                        "metadata": meta
                    })

                return samples

            # If image is just one image: [C, H, W]
            return [{
                "image": images,
                "metadata": metadata
            }]


def get_image_and_metadata(sample_data, index):
    """
    Converts each sample into:
        image, metadata
    """

    if isinstance(sample_data, dict):
        image = sample_data.get("image", sample_data.get("x", None))
        metadata = sample_data.get("metadata", {})

        if image is None:
            raise ValueError(f"Sample {index} has no image key. Keys: {list(sample_data.keys())}")

        if "membership" not in metadata:
            membership = sample_data.get("membership", sample_data.get("is_member", None))
            metadata["membership"] = membership

        metadata.setdefault("sample_id", index)
        metadata.setdefault("dataset_index", index)
        metadata.setdefault("true_label", sample_data.get("label", sample_data.get("y", None)))

        return image, metadata

    if isinstance(sample_data, (tuple, list)):
        image = sample_data[0]
        label = sample_data[1] if len(sample_data) > 1 else None
        membership = sample_data[2] if len(sample_data) > 2 else None

        metadata = {
            "sample_id": index,
            "dataset_index": index,
            "true_label": label.item() if hasattr(label, "item") else label,
            "membership": membership
        }

        return image, metadata

    raise TypeError(f"Unsupported sample type at index {index}: {type(sample_data)}")


def normalise_membership(value):
    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, str):
        value = value.lower()
        if value in ["in", "member", "true", "1"]:
            return "in"
        if value in ["out", "non-member", "false", "0"]:
            return "out"

    if value in [1, True]:
        return "in"
    if value in [0, False]:
        return "out"

    return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Evaluate Membership Inference Attack")

    parser.add_argument("--target_model", type=str, default="./checkpoints/target/target_model.pth")
    parser.add_argument("--attack_model", type=str, default="./checkpoints/attack/attack_model.pth")
    parser.add_argument("--test_samples", type=str, default="./data/test_samples/test_samples.pth")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("MEMBERSHIP INFERENCE ATTACK - EVALUATION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")

    if not os.path.exists(args.target_model):
        print(f"ERROR: Target model not found at {args.target_model}")
        return

    if not os.path.exists(args.attack_model):
        print(f"ERROR: Attack model not found at {args.attack_model}")
        return

    if not os.path.exists(args.test_samples):
        print(f"ERROR: Test samples file not found at {args.test_samples}")
        return

    print("Loading models...")
    target_model = load_target_model(args.target_model, device=device)
    attack_model = load_attack_model(args.attack_model, num_classes=10, device=device)
    print()

    print(f"Loading test samples from {args.test_samples}...")
    raw_samples = torch.load(args.test_samples, map_location=device)
    test_samples = normalise_test_samples(raw_samples)

    print(f"Loaded {len(test_samples)} test samples\n")

    results = []
    correct_predictions = 0
    total_samples = len(test_samples)

    print("=" * 70)
    print("EVALUATING SAMPLES...")
    print("=" * 70 + "\n")

    target_model.eval()
    attack_model.eval()

    for i, sample_data in enumerate(test_samples, 1):
        image, metadata = get_image_and_metadata(sample_data, i)

        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(device)

        ground_truth = normalise_membership(metadata.get("membership", "unknown"))

        with torch.no_grad():
            target_probs = target_model.predict_proba(image)

        predicted_class = target_probs.argmax(dim=1).item()
        confidence = target_probs.max().item()

        membership_prob, membership_label = inference_membership(
            attack_model,
            target_probs,
            device=device
        )

        membership_prob = membership_prob.item()
        membership_label = membership_label.item()

        predicted_membership = "in" if membership_label == 1 else "out"
        is_correct = predicted_membership == ground_truth

        if is_correct:
            correct_predictions += 1

        result = {
            "sample_id": metadata.get("sample_id", i),
            "dataset_index": metadata.get("dataset_index", i),
            "true_class": metadata.get("true_label", None),
            "predicted_class": predicted_class,
            "target_confidence": float(confidence),
            "ground_truth_membership": ground_truth,
            "predicted_membership": predicted_membership,
            "membership_probability": float(membership_prob),
            "is_correct": is_correct
        }

        results.append(result)

        if i % 10 == 0 or i == total_samples:
            accuracy_so_far = correct_predictions / i * 100
            print(f"Processed {i}/{total_samples} samples | Current Accuracy: {accuracy_so_far:.2f}%")

    overall_accuracy = correct_predictions / total_samples * 100 if total_samples else 0

    in_samples = [r for r in results if r["ground_truth_membership"] == "in"]
    out_samples = [r for r in results if r["ground_truth_membership"] == "out"]

    in_correct = sum(1 for r in in_samples if r["is_correct"])
    out_correct = sum(1 for r in out_samples if r["is_correct"])

    in_accuracy = in_correct / len(in_samples) * 100 if in_samples else 0
    out_accuracy = out_correct / len(out_samples) * 100 if out_samples else 0

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total Samples: {total_samples}")
    print(f"Correct Predictions: {correct_predictions}")
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"\nIN samples: {len(in_samples)} | Accuracy: {in_accuracy:.2f}%")
    print(f"OUT samples: {len(out_samples)} | Accuracy: {out_accuracy:.2f}%")
    print("=" * 70 + "\n")

    output_data = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_samples": total_samples,
            "correct_predictions": correct_predictions,
            "overall_accuracy": float(overall_accuracy),
            "in_samples": len(in_samples),
            "in_accuracy": float(in_accuracy),
            "out_samples": len(out_samples),
            "out_accuracy": float(out_accuracy)
        },
        "detailed_results": results
    }

    result_file = os.path.join(args.output_dir, "evaluation_results.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"✓ Detailed results saved to: {result_file}")

    report_file = os.path.join(args.output_dir, "evaluation_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("MEMBERSHIP INFERENCE ATTACK - EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("=" * 70 + "\n")
        f.write("OVERALL PERFORMANCE\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total Samples Evaluated: {total_samples}\n")
        f.write(f"Correct Predictions: {correct_predictions}\n")
        f.write(f"Overall Accuracy: {overall_accuracy:.2f}%\n\n")
        f.write(f"IN Samples: {len(in_samples)} | Accuracy: {in_accuracy:.2f}%\n")
        f.write(f"OUT Samples: {len(out_samples)} | Accuracy: {out_accuracy:.2f}%\n\n")

        f.write("=" * 70 + "\n")
        f.write("DETAILED RESULTS FOR EACH SAMPLE\n")
        f.write("=" * 70 + "\n\n")

        for result in results:
            status = "✓ CORRECT" if result["is_correct"] else "✗ WRONG"
            f.write(f"Sample ID: {result['sample_id']}\n")
            f.write(
                f"  Ground Truth: {result['ground_truth_membership'].upper():<7} | "
                f"Predicted: {result['predicted_membership'].upper():<4} | "
                f"Status: {status}\n"
            )
            f.write(f"  Membership Probability: {result['membership_probability']:.4f}\n")
            f.write(
                f"  Target Model: Class {result['predicted_class']} "
                f"(Confidence: {result['target_confidence']:.4f})\n"
            )
            f.write("-" * 70 + "\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 70 + "\n")

    print(f"✓ Report saved to: {report_file}")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)
    print(f"✓ Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"✓ Results saved to: {args.output_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()