import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp
from timm.models.vision_transformer import Attention, Block


__all__ = ['BLADE']


BIRADS_num_classes = 7
BM_num_classes = 1
showed = {}

class C025Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        # 3x48x48x48 -> 1x48x48x48
        self.conv = nn.Conv3d(3, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, c025_img):
        """
        c025_img: (N, 3, D, H, W)
        mask: (N, 1, D, H, W)
        """
        c025_img = self.conv(c025_img) # (N, 1, D, H, W)
        return c025_img

    def init_weights(self):
        """
        Initializes weights of the model.
        """
        
        # Initialize weights of the mlp and linear layers with xavier uniform initialization
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class BLADE(nn.Module):
    def __init__(self, x_dim, mlp_dim, patch_size):
        super().__init__()
        self.x_dim = x_dim

        self.mask_conv3d = nn.Conv3d(in_channels=1, out_channels=1, kernel_size=patch_size, stride=patch_size, padding=0, bias=False)
        weight = torch.ones((1, 1, patch_size, patch_size, patch_size)).float() / (patch_size ** 3)
        self.mask_conv3d.weight = nn.Parameter(weight, requires_grad=False)

        self.mask_max3d = nn.MaxPool3d(kernel_size=patch_size, stride=patch_size, padding=0)

        self.mlp = self._build_mlp(num_layers=2, input_dim=x_dim, mlp_dim=mlp_dim, output_dim=BIRADS_num_classes)
        self.global_bir_to_mal = nn.Linear(BIRADS_num_classes, BM_num_classes)
        self.local_bir_to_mal = nn.Linear(BIRADS_num_classes, BM_num_classes)
        self.init_weights()


    def _build_mlp(self, num_layers, input_dim, mlp_dim, output_dim, last_bn=True, dropout_rate=0.0):
        mlp = []
        for l in range(num_layers):
            dim1 = input_dim if l == 0 else mlp_dim
            dim2 = output_dim if l == num_layers - 1 else mlp_dim

            mlp.append(nn.Linear(dim1, dim2, bias=False))

            if l < num_layers - 1:
                mlp.append(nn.BatchNorm1d(dim2))
                mlp.append(nn.ReLU(inplace=True))
                mlp.append(nn.Dropout(dropout_rate))
            elif last_bn:
                # follow SimCLR's design: https://github.com/google-research/simclr/blob/master/model_util.py#L157
                # for simplicity, we further removed gamma in BN
                mlp.append(nn.BatchNorm1d(dim2, affine=False))

        return nn.Sequential(*mlp)
    
    def init_weights(self):
        """
        Initializes weights of the model.
        """
        
        # Initialize weights of the mlp and linear layers with xavier uniform initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Initialize the parameters of the LayerNorm layers
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, mask):
        return self.forward_PLFBx_BMCx(x, mask, PLFB=2, BMC=1)

    def forward_PLFBx_BMCx(self, x, mask, PLFB, BMC):
        """
        x: (N, L+1, C), where L = D * H * W, C = x_dim
        mask: (N, 1, OD, OH, OW), where OD = D * patch_size, OH = H * patch_size, OW = W * patch_size
        """
        N, L1, C = x.shape
        x = x.view(N * L1, C)
        x = self.mlp(x) # (N, L+1, C) -> (N, L+1, 7)
        x = x.view(N, L1, -1)

        assert PLFB in [0, 1, 2]
        assert BMC in [0, 1]


        z_b = x # (N, [cls, p1, ..., pn], 7)
        z_b_global = z_b[:, 0] # (N, 7)
        z_b_locals = z_b[:, 1:] # (N, L, 7)

        ret = {}
        if PLFB == 0: # no local features
            bir_logits = z_b_global
            mal_logits = self.global_bir_to_mal(z_b_global) # (N, 1)

            ret = {
                "bi_logits": bir_logits,
                "bm_logits": mal_logits,
            }

        else: # fuse local features
            og_mask = mask.clone()
            mask_pool = self.mask_max3d(og_mask) # (N,1,D,H,W)
            roi_mask = mask_pool.flatten(1).unsqueeze(-1) # (N,L,1), mask_bin[?, i] 代表第 i 个 patch 里是否有病灶
            bg_mask = 1 - roi_mask # (N,L,1), bg_mask[?, i] 代表第 i 个 patch 里是否没有病灶

            bir_local_PLFB = (z_b_locals * roi_mask).sum(dim=1) / roi_mask.sum(dim=1) # (N, 7)
            bir_global = z_b_global
            bir_logits = (bir_global + bir_local_PLFB) / 2

            mal_locals = self.local_bir_to_mal(z_b_locals)
            mal_local_PLFB = (mal_locals * roi_mask).sum(dim=1) / roi_mask.sum(dim=1) # (N, 7)
            mal_global = self.global_bir_to_mal(z_b_global)
            mal_logits = (mal_global + mal_local_PLFB) / 2

            ret = {
                "bi_logits": bir_logits,
                "bm_logits": mal_logits,
            }

            if PLFB == 2: # add background
                bg_mal_local_PLFB = (mal_locals * bg_mask).sum(dim=1) / bg_mask.sum(dim=1) # (N, 7)
                ret["bg_bm_logits"] = bg_mal_local_PLFB

        if BMC == 0:
            del ret["bi_logits"] # 直接把 bi_logits 删掉 ，在trainer里找不到就计算不了loss了

        global showed
        if not showed.get(f"PLFB{PLFB}_BMC{BMC}", False):
            showed[f"PLFB{PLFB}_BMC{BMC}"] = True
            print(f"PLFB{PLFB}_BMC{BMC}")
            print(ret.keys())
            
        return ret