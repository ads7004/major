import torch
from lidar_loader import load_lidar_cloud
from models.pointnet2_cls_ssg import get_model

NUM_CLASS = 40
CKPT_PATH = r'log\classification\pointnet2_ssg_wo_normals\checkpoints\best_model.pth'

# ---- Load model ----
model = get_model(NUM_CLASS, normal_channel=False)

ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    model.load_state_dict(ckpt["model_state_dict"])
else:
    model.load_state_dict(ckpt)

model.eval()
print("Model Loaded ✅")

# ---- Load LiDAR cloud (N,3) ----
points_np = load_lidar_cloud(1024)  # (N, 3)

# Build both candidate input shapes
points_b_n_3 = torch.tensor(points_np, dtype=torch.float32).unsqueeze(0)      # (1, N, 3)
points_b_3_n = points_b_n_3.permute(0, 2, 1).contiguous()                     # (1, 3, N)

def run_model(x):
    """Run model and return logits tensor (B, num_class) even if model returns tuple."""
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]   # take logits
    return out

with torch.no_grad():
    # Try (B,3,N) first (common for this repo)
    try:
        logits = run_model(points_b_3_n)
    except RuntimeError as e:
        # If it fails, try (B,N,3)
        print("Tried (B,3,N) → failed. Retrying (B,N,3)...")
        logits = run_model(points_b_n_3)

    cls = int(logits.argmax(dim=1).item())

print("Predicted class index:", cls)