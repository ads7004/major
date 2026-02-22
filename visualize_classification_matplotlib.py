import torch
import numpy as np
import matplotlib.pyplot as plt
import importlib
import os
import argparse
import sys

from data_utils.ModelNetDataLoader import ModelNetDataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'models'))
from data_utils.ModelNetDataLoader import ModelNetDataLoader


def main():
    parser = argparse.ArgumentParser("Visualize PointNet++ Classification (Matplotlib)")
    parser.add_argument('--log_dir', type=str, required=True, help='Folder name under log/classification/')
    parser.add_argument('--num_point', type=int, default=1024, help='Number of points to sample from each cloud')
    parser.add_argument('--use_uniform_sample', action='store_true', default=False, help='Use uniform sampling')
    parser.add_argument('--use_normals', action='store_true', default=False, help='If model expects normals')
    parser.add_argument('--index', type=int, default=0, help='Which sample index from the test set to visualize')
    parser.add_argument('--save_png', action='store_true', default=False, help='Save figure as PNG instead of showing')
    parser.add_argument('--out', type=str, default='vis.png', help='Output PNG file name (used with --save_png)')
    parser.add_argument('--num_category', type=int, default=40, choices=[10, 40])
    args = parser.parse_args()

    experiment_dir = os.path.join('log', 'classification', args.log_dir)

    # --- Load class names ---
    shape_names_path = os.path.join('data', 'modelnet40_normal_resampled', 'modelnet40_shape_names.txt')
    if not os.path.exists(shape_names_path):
        raise FileNotFoundError(f"Missing class names file: {shape_names_path}")

    class_names = open(shape_names_path, 'r').read().splitlines()

    # --- Load dataset ---
    data_root = os.path.join('data', 'modelnet40_normal_resampled')
    if not os.path.exists(data_root):
        raise FileNotFoundError(
            f"Dataset folder not found: {data_root}\n"
            f"Expected: data/modelnet40_normal_resampled/ with modelnet40_train.txt etc."
        )

    test_dataset = ModelNetDataLoader(root=data_root, args=args, split='test', process_data=False)

    if args.index < 0 or args.index >= len(test_dataset):
        raise ValueError(f"--index must be between 0 and {len(test_dataset)-1}")

    # --- Load model code used in training ---
    logs_dir = os.path.join(experiment_dir, 'logs')
    if not os.path.exists(logs_dir):
        raise FileNotFoundError(f"Missing logs folder: {logs_dir} (is --log_dir correct?)")

    model_file = os.listdir(logs_dir)[0]  # e.g. pointnet2_cls_ssg.py
    model_name = model_file.split('.')[0]

    model = importlib.import_module(model_name)

    # --- Build classifier (CPU) ---
    num_class = 40
    classifier = model.get_model(num_class, normal_channel=args.use_normals)
    classifier = classifier.cpu()
    classifier.eval()

    # --- Load checkpoint (force CPU + allow full checkpoint load) ---
    ckpt_path = os.path.join(experiment_dir, 'checkpoints', 'best_model.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(
        ckpt_path,
        map_location=torch.device('cpu'),
        weights_only=False
    )

    # Some repos save as 'model_state_dict', others as 'model_state'
    state_key = 'model_state_dict' if 'model_state_dict' in checkpoint else None
    if state_key is None:
        # fallback: try common alternatives
        for k in ['model_state', 'state_dict', 'model']:
            if k in checkpoint:
                state_key = k
                break
    if state_key is None:
        raise KeyError(f"Could not find model weights in checkpoint keys: {list(checkpoint.keys())}")

    classifier.load_state_dict(checkpoint[state_key])

    # --- Get one sample and predict ---
    points, target = test_dataset[args.index]  # points: (N, 3) or (N, 6)
    points_np = np.array(points)

    # If normals exist, first 3 columns are XYZ; else points_np is already XYZ
    xyz = points_np[:, :3]

    # Model expects (B, C, N)
    pts_tensor = torch.tensor(points_np, dtype=torch.float32).unsqueeze(0).transpose(2, 1)

    with torch.no_grad():
        pred, _ = classifier(pts_tensor)
        pred_class = int(pred.argmax(dim=1).item())

    gt_name = class_names[int(target)]
    pred_name = class_names[pred_class]

    print(f"Sample index: {args.index}")
    print(f"Ground Truth: {gt_name}")
    print(f"Predicted   : {pred_name}")

    # --- Plot using matplotlib ---
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=2)
    ax.set_title(f"GT: {gt_name} | Pred: {pred_name}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Make axes roughly equal scale (helps visualization)
    max_range = (xyz.max(axis=0) - xyz.min(axis=0)).max()
    mid = (xyz.max(axis=0) + xyz.min(axis=0)) / 2.0
    ax.set_xlim(mid[0] - max_range / 2, mid[0] + max_range / 2)
    ax.set_ylim(mid[1] - max_range / 2, mid[1] + max_range / 2)
    ax.set_zlim(mid[2] - max_range / 2, mid[2] + max_range / 2)

    plt.tight_layout()

    if args.save_png:
        plt.savefig(args.out, dpi=200)
        print(f"Saved image to: {args.out}")
    else:
        plt.show()


if __name__ == '__main__':
    main()
