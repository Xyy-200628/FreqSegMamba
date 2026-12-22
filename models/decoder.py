"""
decoder.py -- Decoder + Loss + Model Assembly
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcls.WAVSS_dev.models.WAVSS.WAVSS import WAMamba
from models.MFS import MFS


# ==============================================================================
# Decoder -- Backbone + MFS
# ==============================================================================
class Decoder(nn.Module):
    def __init__(self, backbone, args=None):
        super().__init__()
        self.args = args
        self.backbone = backbone
        self.MFS = MFS(8)

    def forward(self, samples):
        # samples: (B, 3, 512, 512) RGB crack image
        # encoder outputs [F4, F3, F2, F1] (deep to shallow):
        #   F4: (B, 128, 64,  64)
        #   F3: (B, 64,  128, 128)
        #   F2: (B, 32,  256, 256)
        #   F1: (B, 16,  512, 512)
        outs_WAVSS = self.backbone(samples)

        # multi-scale fusion -> single-channel prediction (logits)
        mask, _ = self.MFS(outs_WAVSS, return_feat=True)
        return mask


# ==============================================================================
# DiceLoss
# ==============================================================================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1., dims=(-2, -1)):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.dims = dims

    def forward(self, x, y):
        tp = (x * y).sum(self.dims)
        fp = (x * (1 - y)).sum(self.dims)
        fn = ((1 - x) * y).sum(self.dims)
        dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
        dc = dc.mean()
        return 1 - dc


# ==============================================================================
# BCEDiceLoss -- weighted BCE + Dice
# ==============================================================================
class BCEDiceLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.bce_fn = nn.BCEWithLogitsLoss()
        self.dice_fn = DiceLoss()
        self.args = args

    def forward(self, y_pred, y_true):
        bce = self.bce_fn(y_pred, y_true)
        dice = self.dice_fn(y_pred.sigmoid(), y_true)
        return self.args.BCELoss_ratio * bce + self.args.DiceLoss_ratio * dice


# ==============================================================================
# build() -- Model Assembly
# ==============================================================================
def build(args):
    device = torch.device(args.device)
    args.device = torch.device(args.device)

    use_wavelet = not getattr(args, 'no_wavelet', False)
    freq_mode = getattr(args, 'freq_mode', 'default')
    tpas_tau_coh = getattr(args, 'tpas_tau_coh', 0.35)
    tpas_tau_win = getattr(args, 'tpas_tau_win', 12)

    backbone = WAMamba(arch='Crack',
                     out_indices=(0, 1, 2, 3),
                     drop_path_rate=0.2,
                     final_norm=True,
                     convert_syncbn=True,
                     use_wavelet=use_wavelet,
                     freq_mode=freq_mode,
                     tpas_tau_coh=tpas_tau_coh,
                     tpas_tau_win=tpas_tau_win)

    model = Decoder(backbone, args)
    criterion = BCEDiceLoss(args)
    criterion.to(device)

    return model, criterion
