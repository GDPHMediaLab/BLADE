import sys
sys.path.append("/home/wzt/src/wzt_framework/third_libs/dinov3")

import torch
from omegaconf import OmegaConf
from dinov3.models import build_model

def dinov3_vit_3d_base_patchsize8(**kwargs):
    config_path = kwargs["config_path"]
    cfg = OmegaConf.load(config_path)
    # Load checkpoint
    checkpoint = kwargs.get("checkpoint", None)
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location="cpu")["student"]
        print("Checkpoint keys:", list(ckpt.keys())[:10])
        print("cls_token sum:", ckpt["backbone.cls_token"].sum())
        print("cls_token shape:", ckpt["backbone.cls_token"].shape)

    # Build model from config
    print("\nBuilding model from config...")
    student, teacher, embed_dim = build_model(
        cfg.student,
        only_teacher=False,
        img_size=48,
        device="cpu"
    )

    print(f"Model embed_dim: {embed_dim}")
    print(f"Student model type: {type(student)}")

    # Initialize weights
    student.init_weights()

    if checkpoint is not None:
        # Load checkpoint weights into student
        # The checkpoint has "backbone." prefix, so we need to handle that
        state_dict = {}
        for k, v in ckpt.items():
            if k.startswith("backbone."):
                new_key = k.replace("backbone.", "")
                state_dict[new_key] = v
            elif k.startswith("dino_head.") or k.startswith("ibot_head."):
                pass
            else:
                state_dict[k] = v

        # Load state dict
        missing_keys, unexpected_keys = student.load_state_dict(state_dict, strict=False)
        print(f"\nMissing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")

        print(f"\nModel loaded successfully!")
        print(f"Model cls_token sum: {student.cls_token.sum()}")
        print(f"Model cls_token shape: {student.cls_token.shape}") 

    # out = student.forward_features(torch.randn(5, 1, 48, 48, 48,))
    # print(out.keys())
    # for k, v in out.items():
    #     try:
    #         print(k, v.shape)
    #     except:
    #         pass
    # exit()

    # if kwargs.get("use_blade", False):
    #     student.forward_features = student.forward_features_blade
    #     print("=> Using DINO Blade")
    # else:
    #     print("=> Using DINO Linear")
    return student