from fastreid.config import get_cfg
from fastreid.modeling import build_model

cfg = get_cfg()
cfg.merge_from_file(
    "projects/MSFANet/configs/msfanet_market1501.yml"
)

model = build_model(cfg)

print("\nFULL MODEL")
print(sum(p.numel() for p in model.parameters()))

print("\nMODULE BREAKDOWN")
for name, module in model.named_children():
    count = sum(p.numel() for p in module.parameters())
    print(name, count)

print("\nTRAINABLE PARAMETERS")
print(sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
))
