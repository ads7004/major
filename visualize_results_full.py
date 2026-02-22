import os
import sys
import argparse
import importlib
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
import seaborn as sns

from data_utils.ModelNetDataLoader import ModelNetDataLoader

# add models folder to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'models'))


def main():
    parser = argparse.ArgumentParser("Full Visualization for PointNet++ Classification")
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--num_category', type=int, default=40)
    parser.add_argument('--num_point', type=int, default=1024)
    parser.add_argument('--use_uniform_sample', action='store_true', default=False)
    parser.add_argument('--use_normals', action='store_true', default=False)
    args = parser.parse_args()

    experiment_dir = os.path.join('log', 'classification', args.log_dir)

    # -------- Load class names --------
    class_names = open(
        'data/modelnet40_normal_resampled/modelnet40_shape_names.txt'
    ).read().splitlines()

    # -------- Load dataset --------
    test_dataset = ModelNetDataLoader(
        root='data/modelnet40_normal_resampled/',
        args=args,
        split='test',
        process_data=False
    )

    print("The size of test data is", len(test_dataset))

    # -------- Load model --------
    model_file = os.listdir(os.path.join(experiment_dir, 'logs'))[0]
    model_name = model_file.split('.')[0]
    model = importlib.import_module(model_name)

    classifier = model.get_model(args.num_category, normal_channel=args.use_normals)
    classifier = classifier.cpu()
    classifier.eval()

    # -------- Load checkpoint (CPU-safe) --------
    ckpt_path = os.path.join(experiment_dir, 'checkpoints', 'best_model.pth')
    checkpoint = torch.load(
        ckpt_path,
        map_location=torch.device('cpu'),
        weights_only=False
    )
    classifier.load_state_dict(checkpoint['model_state_dict'])

    # -------- Run inference on entire test set --------
    gt_list = []
    pred_list = []

    correct = []
    wrong = []

    for i in range(len(test_dataset)):
        points, target = test_dataset[i]
        pts_tensor = torch.tensor(points, dtype=torch.float32).unsqueeze(0).transpose(2, 1)

        with torch.no_grad():
            pred, _ = classifier(pts_tensor)
            pred_class = int(pred.argmax(dim=1).item())

        gt_list.append(int(target))
        pred_list.append(pred_class)

        if pred_class == target and len(correct) < 1:
            correct.append((points, target, pred_class))

        if pred_class != target and len(wrong) < 1:
            wrong.append((points, target, pred_class))

        if len(correct) == 1 and len(wrong) == 1:
            break

    # -------- Visualization: Correct vs Wrong --------
    fig = plt.figure(figsize=(12, 5))

    for idx, (points, target, pred_class) in enumerate(correct + wrong):
        xyz = points[:, :3]
        ax = fig.add_subplot(1, 2, idx + 1, projection='3d')
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=2)
        ax.set_title(
            f"GT: {class_names[target]}\nPred: {class_names[pred_class]}",
            fontsize=10
        )
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("correct_vs_wrong.png", dpi=200)
    plt.show()

    print("Saved: correct_vs_wrong.png")

    # -------- Confusion Matrix --------
    cm = confusion_matrix(gt_list, pred_list)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, cmap="Blues")
    plt.title("ModelNet40 Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.show()

    print("Saved: confusion_matrix.png")


if __name__ == '__main__':
    main()
