
import torch
from torch import nn

class PanSegAITverskyLoss(nn.Module):
    """Binary foreground loss; FP=0.6, FN=0.4 by default."""
    def __init__(self, apply_nonlin=None, batch_dice=False, do_bg=False, smooth=1e-5, ddp=False, fp_weight=0.6, fn_weight=0.4):
        super().__init__()

        if ddp or do_bg:
            raise ValueError("This experiment supports single-GPU foreground loss only.")

        self.apply_nonlin = apply_nonlin
        self.batch_dice = batch_dice
        self.smooth = smooth
        self.fp_weight = fp_weight
        self.fn_weight = fn_weight

    def forward(self, logits, target, loss_mask=None):
        if ((logits.shape[1] != 2) or (target.shape[1] != 1)):
            raise ValueError("Expected two output classes and one label channel.")

        probabilities = (self.apply_nonlin(logits) if self.apply_nonlin is not None else logits)
        p = probabilities[:, 1:2].float()
        g = (target == 1).float()
        mask = torch.ones_like(g) if loss_mask is None else loss_mask.float()

        axes = tuple(range(2, logits.ndim))

        if self.batch_dice:
            axes = (0,) + axes

        tp = (p * g * mask).sum(dim=axes)
        fp = (p * (1 - g) * mask).sum(dim=axes)
        fn = ((1 - p) * g * mask).sum(dim=axes)

        # Factor 2 preserves baseline Dice smoothing at weights 0.5/0.5.
        score = (2 * tp + self.smooth) / (2 * tp + 2 * self.fp_weight * fp + 2 * self.fn_weight * fn + self.smooth)
        return -score.mean()


from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

import torch
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.utilities.helpers import softmax_helper_dim1



class nnUNetTrainer_PanSegAI_Tversky_100epochs(nnUNetTrainer_100epochs):
    def _build_loss(self):
        if self.label_manager.has_regions or self.is_ddp:
            raise ValueError("This experiment supports class-based, single-GPU training only.")

        # Inherit baseline CE, ignore-label handling and supervision weights.
        loss = super()._build_loss()
        combined = loss.loss if isinstance(loss, DeepSupervisionWrapper) else loss

        if not isinstance(combined, DC_and_CE_loss):
            raise TypeError("Unexpected baseline loss; inspect before proceeding.")

        overlap_loss = PanSegAITverskyLoss(apply_nonlin=softmax_helper_dim1, batch_dice=self.configuration_manager.batch_dice, do_bg=False, smooth=1e-5, ddp=False, fp_weight=0.6, fn_weight=0.4,)

        if self._do_i_compile():
            overlap_loss = torch.compile(overlap_loss)

        combined.dc = overlap_loss
        return loss
