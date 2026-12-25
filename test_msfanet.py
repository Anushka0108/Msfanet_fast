import torch
from fastreid.config import get_cfg
from fastreid.modeling import build_model

cfg = get_cfg()
cfg.merge_from_file("projects/MSFANet/configs/msfanet_market1501.yml")

cfg.MODEL.DEVICE = "cpu"
cfg.MODEL.HEADS.NUM_CLASSES = 751

model = build_model(cfg)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

backbone_params = sum(
    p.numel() for p in model.backbone.parameters()
)

print("\n========== MSFANet Parameter Count ==========")
print(f"Backbone parameters : {backbone_params:,}")
print(f"Total parameters    : {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Total parameters    : {total_params / 1e6:.4f} M")
print("=============================================")
print("Optimizer:", type(optimizer).__name__)
