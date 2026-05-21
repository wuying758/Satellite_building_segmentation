"""
建筑物语义分割评估与可视化脚本

使用方法：
    python scripts/eval.py --model unetplusplus --checkpoint ./checkpoints/best_unetplusplus.pth
    python scripts/eval.py --model unet --checkpoint ./checkpoints/best_unet.pth
    python scripts/eval.py --model deeplabv3 --checkpoint ./checkpoints/best_deeplabv3.pth
"""

import os
import argparse

import torch

from satellite_seg.data import get_dataloaders, find_image_label_pairs, BuildingSegmentationDataset, get_val_augmentation, DATA_ROOT, TEST_DIR, TEST_NO_DIR
from satellite_seg.models import get_model
from satellite_seg.evaluation import evaluate_model, visualize_predictions


def main():
    parser = argparse.ArgumentParser(description='Building Segmentation Evaluation')
    parser.add_argument('--model', type=str, default='unetplusplus',
                        choices=['unet', 'deeplabv3', 'unetplusplus'],
                        help='Model architecture (default: unetplusplus)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--num_viz', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--save_dir', type=str, default='./results',
                        help='Directory to save results')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print(f"\n[1] Loading model: {args.model}...")
    model = get_model(args.model, pretrained=False)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    print(f"  Loaded from: {args.checkpoint}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Best IoU: {checkpoint.get('best_iou', 'unknown')}")

    print("\n[2] Loading test dataset...")
    _, _, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    print("\n[3] Evaluating on test set...")
    metrics = evaluate_model(model, test_loader, device)

    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"{'='*60}")
    print(f"  IoU:        {metrics['iou']:.4f}")
    print(f"  Dice:       {metrics['dice']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  F1 Score:   {metrics['f1']:.4f}")
    print(f"{'='*60}")

    print("\n[4] Generating visualizations...")
    test_pairs = []
    test_pairs.extend(find_image_label_pairs(TEST_DIR))
    test_pairs.extend(find_image_label_pairs(TEST_NO_DIR))
    test_dataset = BuildingSegmentationDataset(test_pairs, transform=get_val_augmentation())

    visualize_predictions(model, test_dataset, device, args.num_viz, args.save_dir)

    # 保存指标到文件
    os.makedirs(args.save_dir, exist_ok=True)
    metrics_path = os.path.join(args.save_dir, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"\n")
        f.write(f"IoU:        {metrics['iou']:.4f}\n")
        f.write(f"Dice:       {metrics['dice']:.4f}\n")
        f.write(f"Precision:  {metrics['precision']:.4f}\n")
        f.write(f"Recall:     {metrics['recall']:.4f}\n")
        f.write(f"Accuracy:   {metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score:   {metrics['f1']:.4f}\n")

    print(f"\n[5] Metrics saved to {metrics_path}")
    print("Done!")


if __name__ == "__main__":
    main()