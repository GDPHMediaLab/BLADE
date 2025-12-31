from .base_enc_dec import *
from .vision_transformer_moco import *
from .mae3d import *
from .mae_vit import *
from .simmim3d import *
from .simmim_vit import *
import os

if os.environ.get("DINO_ENABLED", None) is not None:
    print("@ DINO_ENABLED: True")
    from .dinov3_vit import *