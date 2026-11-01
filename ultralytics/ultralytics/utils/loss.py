# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.metrics import OKS_SIGMA, RLE_WEIGHT
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast

from .metrics import bbox_iou, probiou
from .tal import bbox2dist, rbox2dist


class VarifocalLoss(nn.Module):
    """Varifocal loss by Zhang et al.

    Implements the Varifocal Loss function for addressing class imbalance in object detection by focusing on
    hard-to-classify examples and balancing positive/negative samples.

    Attributes:
        gamma (float): The focusing parameter that controls how much the loss focuses on hard-to-classify examples.
        alpha (float): The balancing factor used to address class imbalance.

    References:
        https://arxiv.org/abs/2008.13367
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        """Initialize the VarifocalLoss class with focusing and balancing parameters."""
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_score: torch.Tensor, gt_score: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Compute varifocal loss between predictions and ground truth."""
        weight = self.alpha * pred_score.sigmoid().pow(self.gamma) * (1 - label) + gt_score * label
        with autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)
                .sum()
            )
        return loss


class FocalLoss(nn.Module):
    """Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5).

    Implements the Focal Loss function for addressing class imbalance by down-weighting easy examples and focusing on
    hard negatives during training.

    Attributes:
        gamma (float): The focusing parameter that controls how much the loss focuses on hard-to-classify examples.
        alpha (torch.Tensor): The balancing factor used to address class imbalance.
    """

    def __init__(self, gamma: float = 1.5, alpha: float = 0.25):
        """Initialize FocalLoss class with focusing and balancing parameters."""
        super().__init__()
        self.gamma = gamma
        self.alpha = torch.tensor(alpha)

    def forward(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Calculate focal loss with modulating factors for class imbalance."""
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = pred.sigmoid()  # prob from logits
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= modulating_factor
        if (self.alpha > 0).any():
            self.alpha = self.alpha.to(device=pred.device, dtype=pred.dtype)
            alpha_factor = label * self.alpha + (1 - label) * (1 - self.alpha)
            loss *= alpha_factor
        return loss.mean(1).sum()


class DFLoss(nn.Module):
    """Criterion class for computing Distribution Focal Loss (DFL)."""

    def __init__(self, reg_max: int = 16) -> None:
        """Initialize the DFL module with regularization maximum."""
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return sum of left and right DFL losses from https://ieeexplore.ieee.org/document/9792391."""
        target = target.clamp_(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """Criterion class for computing training losses for bounding boxes."""

    def __init__(self, reg_max: int = 16):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses for bounding boxes."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            # normalize ltrb by image size
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class RLELoss(nn.Module):
    """Residual Log-Likelihood Estimation Loss.

    Attributes:
        size_average (bool): Option to average the loss by the batch_size.
        use_target_weight (bool): Option to use weighted loss.
        residual (bool): Option to add L1 loss and let the flow learn the residual error distribution.

    References:
        https://arxiv.org/abs/2107.11291
        https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/losses/regression_loss.py
    """

    def __init__(self, use_target_weight: bool = True, size_average: bool = True, residual: bool = True):
        """Initialize RLELoss with target weight and residual options.

        Args:
            use_target_weight (bool): Whether to use target weights for loss calculation.
            size_average (bool): Whether to average the loss over elements.
            residual (bool): Whether to include residual log-likelihood term.
        """
        super().__init__()
        self.size_average = size_average
        self.use_target_weight = use_target_weight
        self.residual = residual

    def forward(
        self, sigma: torch.Tensor, log_phi: torch.Tensor, error: torch.Tensor, target_weight: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            sigma (torch.Tensor): Output sigma, shape (N, D).
            log_phi (torch.Tensor): Output log_phi, shape (N).
            error (torch.Tensor): Error, shape (N, D).
            target_weight (torch.Tensor): Weights across different joint types, shape (N).
        """
        log_sigma = torch.log(sigma)
        loss = log_sigma - log_phi.unsqueeze(1)

        if self.residual:
            loss += torch.log(sigma * 2) + torch.abs(error)

        if self.use_target_weight:
            assert target_weight is not None, "'target_weight' should not be None when 'use_target_weight' is True."
            if target_weight.dim() == 1:
                target_weight = target_weight.unsqueeze(1)
            loss *= target_weight

        if self.size_average:
            loss /= len(loss)

        return loss.sum()


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses for rotated bounding boxes."""

    def __init__(self, reg_max: int):
        """Initialize the RotatedBboxLoss module with regularization maximum and DFL settings."""
        super().__init__(reg_max)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses for rotated bounding boxes."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = rbox2dist(
                target_bboxes[..., :4], anchor_points, target_bboxes[..., 4:5], reg_max=self.dfl_loss.reg_max - 1
            )
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = rbox2dist(target_bboxes[..., :4], anchor_points, target_bboxes[..., 4:5])
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class MultiChannelDiceLoss(nn.Module):
    """Criterion class for computing multi-channel Dice losses."""

    def __init__(self, smooth: float = 1e-6, reduction: str = "mean"):
        """Initialize MultiChannelDiceLoss with smoothing and reduction options.

        Args:
            smooth (float): Smoothing factor to avoid division by zero.
            reduction (str): Reduction method ('mean', 'sum', or 'none').
        """
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate multi-channel Dice loss between predictions and targets."""
        assert pred.size() == target.size(), "the size of predict and target must be equal."

        pred = pred.sigmoid()
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice
        dice_loss = dice_loss.mean(dim=1)

        if self.reduction == "mean":
            return dice_loss.mean()
        elif self.reduction == "sum":
            return dice_loss.sum()
        else:
            return dice_loss


class BCEDiceLoss(nn.Module):
    """Criterion class for computing combined BCE and Dice losses."""

    def __init__(self, weight_bce: float = 0.5, weight_dice: float = 0.5):
        """Initialize BCEDiceLoss with BCE and Dice weight factors.

        Args:
            weight_bce (float): Weight factor for BCE loss component.
            weight_dice (float): Weight factor for Dice loss component.
        """
        super().__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = MultiChannelDiceLoss(smooth=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate combined BCE and Dice loss between predictions and targets."""
        _, _, mask_h, mask_w = pred.shape
        if tuple(target.shape[-2:]) != (mask_h, mask_w):  # downsample to the same size as pred
            target = F.interpolate(target, (mask_h, mask_w), mode="nearest")
        return self.weight_bce * self.bce(pred, target) + self.weight_dice * self.dice(pred, target)


class KeypointLoss(nn.Module):
    """Criterion class for computing keypoint losses."""

    def __init__(self, sigmas: torch.Tensor) -> None:
        """Initialize the KeypointLoss class with keypoint sigmas."""
        super().__init__()
        self.sigmas = sigmas

    def forward(
        self, pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, kpt_mask: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """Calculate keypoint loss factor and Euclidean distance loss for keypoints."""
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
        # e = d / (2 * (area * self.sigmas) ** 2 + 1e-9)  # from formula
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)  # from cocoeval
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """Criterion class for computing training losses for YOLOv8 object detection."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):  # model must be de-paralleled
        """Initialize v8DetectionLoss with model parameters and task-aligned assignment settings."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        # Class weights for handling imbalanced datasets
        self.class_weights = getattr(model, "class_weights", None)
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(device).view(1, 1, -1)

        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
            topk2=tal_topk2,
        )
        self.bbox_loss = BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess targets by converting to tensor format and scaling coordinates."""
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            batch_idx = targets[:, 0].long()  # image index
            _, counts = batch_idx.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
            offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
            offsets = offsets.cumsum(0)
            within_idx = torch.arange(nl, device=self.device) - offsets[batch_idx]
            out[batch_idx, within_idx] = targets[:, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size and return foreground mask and
        target indices.
        """
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss with optional class weighting
        bce_loss = self.bce(pred_scores, target_scores.to(dtype))  # (bs, num_anchors, nc)
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )  # loss(box, cls, dfl)

    def parse_output(
        self, preds: dict[str, torch.Tensor] | tuple[torch.Tensor, dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        """Parse model predictions to extract features."""
        return preds[1] if isinstance(preds, tuple) else preds

    def __call__(
        self,
        preds: dict[str, torch.Tensor] | tuple[torch.Tensor, dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        return self.loss(self.parse_output(preds), batch)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate detection loss using assigned targets."""
        batch_size = preds["boxes"].shape[0]
        loss, loss_detach = self.get_assigned_targets_and_loss(preds, batch)[1:]
        return loss * batch_size, loss_detach


class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses for YOLOv8 segmentation."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):  # model must be de-paralleled
        """Initialize the v8SegmentationLoss class with model parameters and mask overlap setting."""
        super().__init__(model, tal_topk, tal_topk2)
        self.overlap = model.args.overlap_mask
        self.bcedice_loss = BCEDiceLoss(weight_bce=0.5, weight_dice=0.5)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate and return the combined loss for detection and segmentation."""
        pred_masks = preds["mask_coefficient"].permute(0, 2, 1).contiguous().to(self.device)
        proto_raw = preds["proto"]
        loss = torch.zeros(5, device=self.device)  # box, seg, cls, dfl, semseg
        if isinstance(proto_raw, tuple) and len(proto_raw) == 2:
            proto, pred_semseg = proto_raw[0].to(self.device), proto_raw[1].to(self.device)
        else:
            proto = proto_raw.to(self.device)
            pred_semseg = None
        (fg_mask, target_gt_idx, target_bboxes, _, _), det_loss, _ = self.get_assigned_targets_and_loss(preds, batch)
        # NOTE: re-assign index for consistency for now. Need to be removed in the future.
        loss[0], loss[2], loss[3] = det_loss[0], det_loss[1], det_loss[2]

        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        if fg_mask.sum():
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                # masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]
                proto = F.interpolate(proto, masks.shape[-2:], mode="bilinear", align_corners=False)

            imgsz = (
                torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_masks.dtype) * self.stride[0]
            )
            loss[1] = self.calculate_segmentation_loss(
                fg_mask,
                masks,
                target_gt_idx,
                target_bboxes,
                batch["batch_idx"].view(-1, 1),
                proto,
                pred_masks,
                imgsz,
            )
            if pred_semseg is not None:
                sem_masks = batch["sem_masks"].to(self.device)  # NxHxW
                sem_masks = F.one_hot(sem_masks.long(), num_classes=self.nc).permute(0, 3, 1, 2).float()  # NxCxHxW

                if self.overlap:
                    mask_zero = masks == 0  # NxHxW
                    sem_masks[mask_zero.unsqueeze(1).expand_as(sem_masks)] = 0
                else:
                    batch_idx = batch["batch_idx"].view(-1)  # [total_instances]
                    for i in range(batch_size):
                        instance_mask_i = masks[batch_idx == i]  # [num_instances_i, H, W]
                        if len(instance_mask_i) == 0:
                            continue
                        sem_masks[i, :, instance_mask_i.sum(dim=0) == 0] = 0

                loss[4] = self.bcedice_loss(pred_semseg, sem_masks)
                loss[4] *= self.hyp.box  # seg gain

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss
            if pred_semseg is not None:
                loss[4] += (pred_semseg * 0).sum()

        loss[1] *= self.hyp.box  # seg gain
        return loss * batch_size, loss.detach()  # loss(box, seg, cls, dfl, semseg)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (N, H, W), where N is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (N, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (N, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (N,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if self.overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses for YOLOv8 pose estimation."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int = 10):  # model must be de-paralleled
        """Initialize v8PoseLoss with model parameters and keypoint-specific loss functions."""
        super().__init__(model, tal_topk, tal_topk2)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the total loss and detach it for pose estimation."""
        pred_kpts = preds["kpts"].permute(0, 2, 1).contiguous()
        loss = torch.zeros(5, device=self.device)  # box, kpt_location, kpt_visibility, cls, dfl
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), det_loss, _ = (
            self.get_assigned_targets_and_loss(preds, batch)
        )
        # NOTE: re-assign index for consistency for now. Need to be removed in the future.
        loss[0], loss[3], loss[4] = det_loss[0], det_loss[1], det_loss[2]

        batch_size = pred_kpts.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_kpts.dtype) * self.stride[0]

        # Pboxes
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        # Keypoint loss
        if fg_mask.sum():
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask,
                target_gt_idx,
                keypoints,
                batch["batch_idx"].view(-1, 1),
                stride_tensor,
                target_bboxes,
                pred_kpts,
            )

        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain

        return loss * batch_size, loss.detach()  # loss(box, pose, kobj, cls, dfl)

    @staticmethod
    def kpts_decode(anchor_points: torch.Tensor, pred_kpts: torch.Tensor) -> torch.Tensor:
        """Decode predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def _select_target_keypoints(
        self,
        keypoints: torch.Tensor,
        batch_idx: torch.Tensor,
        target_gt_idx: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        """Select target keypoints for each anchor based on batch index and target ground truth index.

        Args:
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).

        Returns:
            (torch.Tensor): Selected keypoints tensor, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # Vectorized fill: compute within-batch position for each keypoint using cumulative offsets
        batch_idx_long = batch_idx.long()
        offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=keypoints.device)
        offsets.scatter_add_(0, batch_idx_long + 1, torch.ones_like(batch_idx_long))
        offsets = offsets.cumsum(0)
        within_idx = torch.arange(len(batch_idx), device=keypoints.device) - offsets[batch_idx_long]
        batched_keypoints[batch_idx_long, within_idx] = keypoints

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        return selected_keypoints

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        batch_idx: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            kpts_loss (torch.Tensor): The keypoints loss.
            kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        # Select target keypoints using helper method
        selected_keypoints = self._select_target_keypoints(keypoints, batch_idx, target_gt_idx, masks)

        # Divide coordinates by stride
        selected_keypoints[..., :2] /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            target_bboxes /= stride_tensor
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss


class PoseLoss26(v8PoseLoss):
    """Criterion class for computing training losses for YOLOv8 pose estimation with RLE loss support."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):  # model must be de-paralleled
        """Initialize PoseLoss26 with model parameters and keypoint-specific loss functions including RLE loss."""
        super().__init__(model, tal_topk, tal_topk2)
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        self.rle_loss = None
        self.flow_model = model.model[-1].flow_model if hasattr(model.model[-1], "flow_model") else None
        if self.flow_model is not None:
            self.rle_loss = RLELoss(use_target_weight=True).to(self.device)
            self.target_weights = (
                torch.from_numpy(RLE_WEIGHT).to(self.device) if is_pose else torch.ones(nkpt, device=self.device)
            )

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the total loss and detach it for pose estimation."""
        pred_kpts = preds["kpts"].permute(0, 2, 1).contiguous()
        loss = torch.zeros(
            6 if self.rle_loss else 5, device=self.device
        )  # box, kpt_location, kpt_visibility, cls, dfl[, rle]
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), det_loss, _ = (
            self.get_assigned_targets_and_loss(preds, batch)
        )
        # NOTE: re-assign index for consistency for now. Need to be removed in the future.
        loss[0], loss[3], loss[4] = det_loss[0], det_loss[1], det_loss[2]

        batch_size = pred_kpts.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_kpts.dtype) * self.stride[0]

        pred_kpts = pred_kpts.view(batch_size, -1, *self.kpt_shape)  # (b, h*w, 17, 3)

        if self.rle_loss and preds.get("kpts_sigma", None) is not None:
            pred_sigma = preds["kpts_sigma"].permute(0, 2, 1).contiguous()
            pred_sigma = pred_sigma.view(batch_size, -1, self.kpt_shape[0], 2)  # (b, h*w, 17, 2)
            pred_kpts = torch.cat([pred_kpts, pred_sigma], dim=-1)  # (b, h*w, 17, 5)

        pred_kpts = self.kpts_decode(anchor_points, pred_kpts)

        # Keypoint loss
        if fg_mask.sum():
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            keypoints_loss = self.calculate_keypoints_loss(
                fg_mask,
                target_gt_idx,
                keypoints,
                batch["batch_idx"].view(-1, 1),
                stride_tensor,
                target_bboxes,
                pred_kpts,
            )
            loss[1] = keypoints_loss[0]
            loss[2] = keypoints_loss[1]
            if self.rle_loss is not None:
                loss[5] = keypoints_loss[2]

        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        if self.rle_loss is not None:
            loss[5] *= self.hyp.rle  # rle gain

        return loss * batch_size, loss.detach()  # loss(box, kpt_location, kpt_visibility, cls, dfl[, rle])

    @staticmethod
    def kpts_decode(anchor_points: torch.Tensor, pred_kpts: torch.Tensor) -> torch.Tensor:
        """Decode predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., 0] += anchor_points[:, [0]]
        y[..., 1] += anchor_points[:, [1]]
        return y

    def calculate_rle_loss(self, pred_kpt: torch.Tensor, gt_kpt: torch.Tensor, kpt_mask: torch.Tensor) -> torch.Tensor:
        """Calculate the RLE (Residual Log-likelihood Estimation) loss for keypoints.

        Args:
            pred_kpt (torch.Tensor): Predicted kpts with sigma, shape (N, num_keypoints, kpts_dim) where kpts_dim >= 4.
            gt_kpt (torch.Tensor): Ground truth keypoints, shape (N, num_keypoints, kpts_dim).
            kpt_mask (torch.Tensor): Mask for valid keypoints, shape (N, num_keypoints).

        Returns:
            (torch.Tensor): The RLE loss.
        """
        pred_kpt_visible = pred_kpt[kpt_mask]
        gt_kpt_visible = gt_kpt[kpt_mask]
        pred_coords = pred_kpt_visible[:, 0:2]
        pred_sigma = pred_kpt_visible[:, -2:]
        gt_coords = gt_kpt_visible[:, 0:2]

        target_weights = self.target_weights.unsqueeze(0).repeat(kpt_mask.shape[0], 1)
        target_weights = target_weights[kpt_mask]

        pred_sigma = pred_sigma.sigmoid()
        error = (pred_coords - gt_coords) / (pred_sigma + 1e-9)

        # Filter out NaN and Inf values to prevent MultivariateNormal validation errors
        valid_mask = ~(torch.isnan(error) | torch.isinf(error)).any(dim=-1)
        if not valid_mask.any():
            return torch.tensor(0.0, device=pred_kpt.device)

        error = error[valid_mask]
        error = error.clamp(-100, 100)  # Prevent numerical instability
        pred_sigma = pred_sigma[valid_mask]
        target_weights = target_weights[valid_mask]

        log_phi = self.flow_model.log_prob(error)

        return self.rle_loss(pred_sigma, log_phi, error, target_weights)

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        batch_idx: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            kpts_loss (torch.Tensor): The keypoints loss.
            kpts_obj_loss (torch.Tensor): The keypoints object loss.
            rle_loss (torch.Tensor): The RLE loss.
        """
        # Select target keypoints using inherited helper method
        selected_keypoints = self._select_target_keypoints(keypoints, batch_idx, target_gt_idx, masks)

        # Divide coordinates by stride
        selected_keypoints[..., :2] /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0
        rle_loss = 0

        if masks.any():
            target_bboxes /= stride_tensor
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if self.rle_loss is not None and (pred_kpt.shape[-1] == 4 or pred_kpt.shape[-1] == 5):
                rle_loss = self.calculate_rle_loss(pred_kpt, gt_kpt, kpt_mask)
                rle_loss = rle_loss.clamp(min=0)
            if pred_kpt.shape[-1] == 3 or pred_kpt.shape[-1] == 5:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss, rle_loss


class v8ClassificationLoss:
    """Criterion class for computing training losses for classification."""

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the classification loss between predictions and true labels."""
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean")
        return loss, loss.detach()


class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model, tal_topk=10, tal_topk2: int | None = None):
        """Initialize v8OBBLoss with model, assigner, and rotated bbox loss; model must be de-paralleled."""
        super().__init__(model, tal_topk=tal_topk)
        self.assigner = RotatedTaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
            topk2=tal_topk2,
        )
        self.bbox_loss = RotatedBboxLoss(self.reg_max).to(self.device)

    def preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess targets for oriented bounding box detection."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            batch_idx = targets[:, 0].long()  # image index
            _, counts = batch_idx.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            packed_targets = targets[:, 1:].clone()
            packed_targets[:, 1:5].mul_(scale_tensor)
            offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
            offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
            offsets = offsets.cumsum(0)
            within_idx = torch.arange(len(targets), device=self.device) - offsets[batch_idx]
            out[batch_idx, within_idx] = packed_targets
        return out

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate and return the loss for oriented bounding box detection."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, angle
        pred_distri, pred_scores, pred_angle = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
            preds["angle"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        batch_size = pred_angle.shape[0]  # batch size

        dtype = pred_scores.dtype
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * float(imgsz[1]), targets[:, 5] * float(imgsz[0])
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo26n-obb.pt data=dota8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )
            weight = target_scores.sum(-1)[fg_mask]
            loss[3] = self.calculate_angle_loss(
                pred_bboxes, target_bboxes, fg_mask, weight, target_scores_sum
            )  # angle loss
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain
        loss[3] *= self.hyp.angle  # angle gain

        return loss * batch_size, loss.detach()  # loss(box, cls, dfl, angle)

    def bbox_decode(
        self, anchor_points: torch.Tensor, pred_dist: torch.Tensor, pred_angle: torch.Tensor
    ) -> torch.Tensor:
        """Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)

    def calculate_angle_loss(self, pred_bboxes, target_bboxes, fg_mask, weight, target_scores_sum, lambda_val=3):
        """Calculate oriented angle loss.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes with shape [N, 5] (x, y, w, h, theta).
            target_bboxes (torch.Tensor): Target bounding boxes with shape [N, 5] (x, y, w, h, theta).
            fg_mask (torch.Tensor): Foreground mask indicating valid predictions.
            weight (torch.Tensor): Loss weights for each prediction.
            target_scores_sum (torch.Tensor): Sum of target scores for normalization.
            lambda_val (int): Controls the sensitivity to aspect ratio.

        Returns:
            (torch.Tensor): The calculated angle loss.
        """
        w_gt = target_bboxes[..., 2]
        h_gt = target_bboxes[..., 3]
        pred_theta = pred_bboxes[..., 4]
        target_theta = target_bboxes[..., 4]

        log_ar = torch.log((w_gt + 1e-9) / (h_gt + 1e-9))
        scale_weight = torch.exp(-(log_ar**2) / (lambda_val**2))

        delta_theta = pred_theta - target_theta
        delta_theta_wrapped = delta_theta - torch.round(delta_theta / math.pi) * math.pi
        ang_loss = torch.sin(2 * delta_theta_wrapped[fg_mask]) ** 2

        ang_loss = scale_weight[fg_mask] * ang_loss
        ang_loss = ang_loss * weight

        return ang_loss.sum() / target_scores_sum


class E2EDetectLoss:
    """Criterion class for computing training losses for end-to-end detection."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]


class E2ELoss:
    """Criterion class for computing training losses for end-to-end detection."""

    def __init__(self, model, loss_fn=v8DetectionLoss):
        """Initialize E2ELoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = loss_fn(model, tal_topk=10)
        self.one2one = loss_fn(model, tal_topk=7, tal_topk2=1)
        self.updates = 0
        self.total = 1.0
        # init gain
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        # final gain
        self.final_o2m = 0.1

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        loss_one2many = self.one2many.loss(one2many, batch)
        loss_one2one = self.one2one.loss(one2one, batch)
        return loss_one2many[0] * self.o2m + loss_one2one[0] * self.o2o, loss_one2one[1]

    def update(self) -> None:
        """Update the weights for one-to-many and one-to-one losses based on the decay schedule."""
        self.updates += 1
        self.o2m = self.decay(self.updates)
        self.o2o = max(self.total - self.o2m, 0)

    def decay(self, x) -> float:
        """Calculate the decayed weight for one-to-many loss based on the current update step."""
        return max(1 - x / max(self.one2one.hyp.epochs - 1, 1), 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m


class TVPDetectLoss:
    """Criterion class for computing training losses for text-visual prompt detection."""

    def __init__(self, model, tal_topk=10, tal_topk2: int | None = None):
        """Initialize TVPDetectLoss with task-prompt and visual-prompt criteria using the provided model."""
        self.vp_criterion = v8DetectionLoss(model, tal_topk, tal_topk2)
        # NOTE: store following info as it's changeable in __call__
        self.hyp = self.vp_criterion.hyp
        self.ori_nc = self.vp_criterion.nc
        self.ori_no = self.vp_criterion.no
        self.ori_reg_max = self.vp_criterion.reg_max

    def parse_output(self, preds) -> dict[str, torch.Tensor]:
        """Parse model predictions to extract features."""
        return self.vp_criterion.parse_output(preds)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt detection."""
        return self.loss(self.parse_output(preds), batch)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt detection."""
        if self.ori_nc == preds["scores"].shape[1]:
            loss = torch.zeros(3, device=self.vp_criterion.device, requires_grad=True)
            return loss, loss.detach()

        preds["scores"] = self._get_vp_features(preds)
        vp_loss = self.vp_criterion(preds, batch)
        box_loss = vp_loss[0][1]
        return box_loss, vp_loss[1]

    def _get_vp_features(self, preds: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Extract visual-prompt features from the model output."""
        scores = preds["scores"]
        vnc = scores.shape[1]

        self.vp_criterion.nc = vnc
        self.vp_criterion.no = vnc + self.vp_criterion.reg_max * 4
        self.vp_criterion.assigner.num_classes = vnc
        return scores


class TVPSegmentLoss(TVPDetectLoss):
    """Criterion class for computing training losses for text-visual prompt segmentation."""

    def __init__(self, model, tal_topk=10):
        """Initialize TVPSegmentLoss with task-prompt and visual-prompt criteria using the provided model."""
        super().__init__(model)
        self.vp_criterion = v8SegmentationLoss(model, tal_topk)
        self.hyp = self.vp_criterion.hyp

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt segmentation."""
        return self.loss(self.parse_output(preds), batch)

    def loss(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt segmentation."""
        if self.ori_nc == preds["scores"].shape[1]:
            loss = torch.zeros(4, device=self.vp_criterion.device, requires_grad=True)
            return loss, loss.detach()

        preds["scores"] = self._get_vp_features(preds)
        vp_loss = self.vp_criterion(preds, batch)
        cls_loss = vp_loss[0][2]
        return cls_loss, vp_loss[1]


class SILogLoss(nn.Module):
    """Scale-Invariant Log Depth Loss (MiDaS) - scale-invariant depth loss."""

    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, target, valid_mask=None):
        pred = pred.float().clamp_min(1e-3)
        target = target.float().clamp_min(1e-3)
        diff = torch.log(pred) - torch.log(target)
        if valid_mask is not None:
            diff = diff[valid_mask]
        n = diff.numel()
        if n == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        loss = diff.pow(2).sum() / n - (self.alpha / (n**2)) * diff.sum().pow(2)
        return self.beta * torch.sqrt(torch.clamp(loss, min=1e-8))


class BerHuLoss(nn.Module):
    """Reverse Huber loss - robust to depth outliers."""

    def __init__(self, threshold=0.2):
        super().__init__()
        self.threshold = threshold

    def forward(self, pred, target, valid_mask=None):
        pred = pred.float()
        target = target.float()
        diff = torch.abs(pred - target)
        if valid_mask is not None:
            diff = diff[valid_mask]
        if diff.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        c = self.threshold * torch.max(diff)
        mask = diff <= c
        loss = torch.where(mask, diff, (diff.pow(2) + c.pow(2)) / (2 * c + 1e-8))
        return loss.mean()


class MaskEdgeDepthLoss(nn.Module):
    """Mask edge-aware depth loss - encourages sharp depth discontinuities at object boundaries."""

    def __init__(self, edge_weight=1.0, smooth_weight=0.1):
        super().__init__()
        self.edge_weight = edge_weight
        self.smooth_weight = smooth_weight

    def _compute_mask_edge(self, masks, batch_idx, shape):
        """Compute binary edge map from instance masks.

        Supports two input formats:
        - [B, H, W]: instance index map (overlap format, one per image)
        - [N_instances, H, W]: binary instance masks with batch_idx mapping

        Args:
            masks: instance masks tensor
            batch_idx: [N_instances] mapping each instance to batch image index (can be None for index map format)
            shape: (B, C, H, W) target shape for output edge map

        Returns:
            [B, 1, H, W] edge map (float, 0 or 1)
        """
        B, _, H, W = shape
        device = masks.device
        # Masks may be uint8; work in float32 for all intermediate computations
        mask_dtype = torch.float32

        # Ensure masks match target resolution
        if masks.shape[-2:] != (H, W):
            masks = F.interpolate(masks.unsqueeze(1).float(), size=(H, W), mode="nearest").squeeze(1)

        if masks.ndim == 3 and masks.shape[0] == B:
            # [B, H, W] instance index map (overlap format)
            # Any non-zero pixel is occupied
            combined = (masks > 0).float().unsqueeze(1)  # [B, 1, H, W]
        elif masks.ndim == 3 and batch_idx is not None:
            # [N_instances, H, W] binary instance mask format
            combined = torch.zeros(B, H, W, device=device, dtype=mask_dtype)
            bidx = batch_idx.view(-1)
            for i in range(B):
                inst_i = masks[bidx == i]  # [N_i, H, W]
                if inst_i.numel() > 0:
                    combined[i] = inst_i.float().sum(dim=0).clamp(0, 1)
            combined = combined.unsqueeze(1)  # [B, 1, H, W]
        else:
            # Fallback: return empty edge map
            return torch.zeros(B, 1, H, W, device=device, dtype=mask_dtype)

        # Sobel kernels for edge detection (always float)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device, dtype=mask_dtype,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=device, dtype=mask_dtype,
        ).view(1, 1, 3, 3)

        edge_x = F.conv2d(combined, sobel_x, padding=1).abs()
        edge_y = F.conv2d(combined, sobel_y, padding=1).abs()
        edge = (edge_x + edge_y).squeeze(1)  # [B, H, W]
        edge = (edge > 0.5).float().unsqueeze(1)  # [B, 1, H, W]
        return edge

    def _compute_depth_grad_magnitude(self, depth):
        """Compute depth gradient magnitude using Sobel operators.

        Args:
            depth: [B, 1, H, W]

        Returns:
            [B, 1, H, W] gradient magnitude
        """
        device = depth.device
        # Match kernel dtype to input dtype for AMP/FP16 compatibility
        kernel_dtype = depth.dtype
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device, dtype=kernel_dtype,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=device, dtype=kernel_dtype,
        ).view(1, 1, 3, 3)

        grad_x = F.conv2d(depth, sobel_x, padding=1).abs()
        grad_y = F.conv2d(depth, sobel_y, padding=1).abs()
        return grad_x + grad_y

    def forward(self, pred_depth, masks=None, batch_idx=None):
        """Compute mask edge-aware depth loss.

        Args:
            pred_depth: [B, 1, H, W] predicted depth
            masks: instance masks (can be [B, H, W] index map or [N, H, W] binary masks)
            batch_idx: [N_instances] instance-to-image mapping (optional for index map format)

        Returns:
            Scalar loss tensor
        """
        if masks is None or masks.numel() == 0:
            return torch.tensor(0.0, device=pred_depth.device, dtype=pred_depth.dtype)
        edge = self._compute_mask_edge(masks, batch_idx, pred_depth.shape)
        # Edge map may be at mask resolution (e.g. 160x160) while depth is at full resolution (640x640)
        if edge.shape[-2:] != pred_depth.shape[-2:]:
            edge = F.interpolate(edge, size=pred_depth.shape[-2:], mode="nearest")
        depth_grad = self._compute_depth_grad_magnitude(pred_depth)

        # Smoothness: penalize large depth gradients outside mask edges
        smooth_loss = ((1.0 - edge) * depth_grad).mean()

        # Edge alignment: encourage large depth gradients at mask edges
        # exp(-k * grad) penalizes small gradients exponentially
        edge_align_loss = (edge * torch.exp(-depth_grad * 3.0)).mean()

        return self.smooth_weight * smooth_loss + self.edge_weight * edge_align_loss


class MaskConsistencyDepthLoss(nn.Module):
    """Instance mask-guided depth consistency loss.

    Penalizes large depth variance within each instance mask, encouraging
    the model to predict uniform depth for the same object.  This directly
    addresses the "depth bleeding at object edges" problem by telling the
    network: "pixels inside the same mask should have similar depth".

    Args:
        weight (float): Overall loss weight.
        var_weight (float): Weight for variance penalty (in-mask depth uniformity).
        smooth_weight (float): Weight for in-mask gradient penalty (smoothness).
        min_pixels (int): Ignore masks with fewer pixels than this threshold.
    """

    def __init__(self, weight=0.15, var_weight=1.0, smooth_weight=0.5, min_pixels=20):
        super().__init__()
        self.weight = weight
        self.var_weight = var_weight
        self.smooth_weight = smooth_weight
        self.min_pixels = min_pixels

    def forward(self, pred_depth, masks, batch_idx):
        """
        Args:
            pred_depth: [B, 1, H, W] predicted depth map.
            masks: [N_instances, H_mask, W_mask] binary instance masks.
            batch_idx: [N_instances] int tensor, image index per instance.

        Returns:
            Scalar loss tensor.
        """
        if masks is None or masks.numel() == 0 or batch_idx is None:
            return torch.tensor(0.0, device=pred_depth.device, dtype=pred_depth.dtype)

        B, _, H, W = pred_depth.shape
        device = pred_depth.device
        dtype = pred_depth.dtype

        # Resize masks to depth resolution if needed
        if masks.shape[-2:] != (H, W):
            masks = F.interpolate(
                masks.unsqueeze(1).float(), size=(H, W), mode="nearest"
            ).squeeze(1)

        # Sobel kernels for in-mask smoothness (float32 to match conv2d requirements)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device, dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=device, dtype=torch.float32,
        ).view(1, 1, 3, 3)

        total_loss = torch.tensor(0.0, device=device, dtype=dtype)
        valid_masks = 0

        for b in range(B):
            pred_b = pred_depth[b, 0]  # [H, W]

            if masks.ndim == 3 and masks.shape[0] == B:
                # [B, H, W] instance index map format
                inst_ids = masks[b].unique()
                inst_ids = inst_ids[inst_ids > 0]  # ignore background (0)
                for inst_id in inst_ids:
                    m_bin = masks[b] == inst_id
                    n_pix = m_bin.sum().item()
                    if n_pix < self.min_pixels:
                        continue

                    vals = pred_b[m_bin]
                    mean_d = vals.mean()
                    var = ((vals - mean_d) ** 2).mean()

                    m_f = m_bin.float().unsqueeze(0).unsqueeze(0)
                    pred_exp = pred_b.unsqueeze(0).unsqueeze(0)
                    gx = F.conv2d(pred_exp.float(), sobel_x, padding=1).abs()
                    gy = F.conv2d(pred_exp.float(), sobel_y, padding=1).abs()
                    g_in = ((gx + gy) * m_f).sum() / (n_pix + 1e-8)

                    total_loss += self.var_weight * var + self.smooth_weight * g_in
                    valid_masks += 1

            elif masks.ndim == 3 and batch_idx is not None:
                # [N_instances, H, W] binary mask format
                inst_mask = masks[batch_idx.view(-1) == b]
                if inst_mask.numel() == 0:
                    continue

                for m in inst_mask:
                    m_bin = m > 0.5
                    n_pix = m_bin.sum().item()
                    if n_pix < self.min_pixels:
                        continue

                    vals = pred_b[m_bin]
                    mean_d = vals.mean()
                    var = ((vals - mean_d) ** 2).mean()

                    m_f = m_bin.float().unsqueeze(0).unsqueeze(0)
                    pred_exp = pred_b.unsqueeze(0).unsqueeze(0)
                    gx = F.conv2d(pred_exp.float(), sobel_x, padding=1).abs()
                    gy = F.conv2d(pred_exp.float(), sobel_y, padding=1).abs()
                    g_in = ((gx + gy) * m_f).sum() / (n_pix + 1e-8)

                    total_loss += self.var_weight * var + self.smooth_weight * g_in
                    valid_masks += 1

        if valid_masks == 0:
            return torch.tensor(0.0, device=device, dtype=dtype)
        return self.weight * (total_loss / valid_masks)


class EdgeAwareSmoothnessLoss(nn.Module):
    """Edge-aware smoothness loss: penalizes overly-smooth depth predictions.

    Uses image gradients to weight the penalty: texture-rich regions can have
    larger depth gradients, while smooth regions should have smooth depths.
    This prevents the model from outputting a constant depth map.
    """

    def __init__(self, weight=0.1):
        super().__init__()
        self.weight = weight

    def forward(self, pred, img=None):
        """Args:
            pred: [B, 1, H, W] depth prediction
            img: [B, 3, H, W] RGB image (optional, for edge-aware weighting)
        """
        b, _, h, w = pred.shape

        # Compute depth gradients
        d_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        d_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]

        if img is not None and img.shape[-2:] == (h, w):
            # Compute image luminance and its gradients
            lum = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
            i_dx = torch.abs(lum[:, :, :, 1:] - lum[:, :, :, :-1])
            i_dy = torch.abs(lum[:, :, 1:, :] - lum[:, :, :-1, :])
            # Weight: allow large depth gradients where image has strong edges
            w_dx = torch.exp(-i_dx)
            w_dy = torch.exp(-i_dy)
            loss = (torch.abs(d_dx) * w_dx).mean() + (torch.abs(d_dy) * w_dy).mean()
        else:
            loss = torch.abs(d_dx).mean() + torch.abs(d_dy).mean()

        return self.weight * loss


class GradientMatchingLoss(nn.Module):
    """Explicit gradient matching loss for depth estimation.

    Directly minimizes the L1 difference between predicted depth gradients
    and ground-truth depth gradients. This is a stronger structural constraint
    than edge-alignment "encouragement" losses.
    """

    def __init__(self, weight: float = 0.3):
        super().__init__()
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Args:
            pred: [B, 1, H, W] predicted depth.
            target: [B, 1, H, W] target depth.
            valid_mask: [B, 1, H, W] bool mask of valid pixels.
        """
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

        diff_x = torch.abs(pred_dx - target_dx)
        diff_y = torch.abs(pred_dy - target_dy)

        if valid_mask is not None:
            # Crop valid_mask to match gradient shapes
            vm_x = valid_mask[:, :, :, 1:]
            vm_y = valid_mask[:, :, 1:, :]
            diff_x = diff_x[vm_x]
            diff_y = diff_y[vm_y]

        if diff_x.numel() == 0 or diff_y.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        return self.weight * (diff_x.mean() + diff_y.mean())


class ImageEdgeAlignmentLoss(nn.Module):
    """Encourage depth gradients to align with image edges.

    Unlike :class:`MaskEdgeDepthLoss`, this term needs no GT masks and is
    therefore active at training, validation, and inference time. It
    minimises ``image_edge * exp(-k * depth_grad)``: wherever the RGB image
    has a strong edge but the predicted depth is flat the penalty grows, so
    the network is encouraged to put depth discontinuities along image edges.
    """

    def __init__(self, weight: float = 0.2, k: float = 3.0, edge_thr: float = 0.04):
        super().__init__()
        self.weight = weight
        self.k = k
        self.edge_thr = edge_thr

    def forward(self, depth: torch.Tensor, img: torch.Tensor | None) -> torch.Tensor:
        if img is None or self.weight <= 0.0:
            return torch.tensor(0.0, device=depth.device, dtype=depth.dtype)

        # Make sure shapes line up.
        if img.shape[-2:] != depth.shape[-2:]:
            img = F.interpolate(img.float(), size=depth.shape[-2:], mode="bilinear", align_corners=False)

        img = img.float()
        if img.max() > 1.5:  # 0-255 input
            img = img / 255.0

        lum = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]

        kernel_dtype = depth.dtype
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=depth.device, dtype=kernel_dtype,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=depth.device, dtype=kernel_dtype,
        ).view(1, 1, 3, 3)

        ix = F.conv2d(lum.to(kernel_dtype), sobel_x, padding=1).abs()
        iy = F.conv2d(lum.to(kernel_dtype), sobel_y, padding=1).abs()
        img_edge = (ix + iy)
        # Soft thresholding: ignore weak texture so the loss focuses on
        # genuine object boundaries.
        img_edge = (img_edge - self.edge_thr).clamp(min=0.0)

        dx = F.conv2d(depth, sobel_x, padding=1).abs()
        dy = F.conv2d(depth, sobel_y, padding=1).abs()
        depth_grad = dx + dy

        align = img_edge * torch.exp(-self.k * depth_grad)
        return self.weight * align.mean()


class MultiScaleDepthLoss(nn.Module):
    """Multi-scale depth loss - computes loss at different resolutions."""

    def __init__(
        self,
        scales=(1.0, 0.5, 0.25),
        edge_weight=0.6,
        consistency_weight=0.05,
        smooth_weight=0.1,
        image_edge_weight=0.2,
        gradient_weight=0.5,
        silog_weight=1.3,
        target_noise_sigma=0.05,
        use_log_depth=False,
    ):
        super().__init__()
        self.scales = scales
        self.silog = SILogLoss()
        self.berhu = BerHuLoss()
        self.edge_loss_fn = MaskEdgeDepthLoss(edge_weight=edge_weight, smooth_weight=0.1)
        self.consistency_fn = MaskConsistencyDepthLoss(weight=consistency_weight)
        self.smooth_loss_fn = EdgeAwareSmoothnessLoss(weight=smooth_weight)
        self.image_edge_fn = ImageEdgeAlignmentLoss(weight=image_edge_weight)
        self.gradient_fn = GradientMatchingLoss(weight=gradient_weight)
        self.edge_weight = edge_weight
        self.consistency_weight = consistency_weight
        self.smooth_weight = smooth_weight
        self.image_edge_weight = image_edge_weight
        self.gradient_weight = gradient_weight
        self.silog_weight = silog_weight
        self.target_noise_sigma = target_noise_sigma
        self.use_log_depth = use_log_depth

    def forward(self, pred, target, masks=None, batch_idx=None, valid_mask=None, img=None):
        total_loss = 0
        # Ensure target has channel dim for interpolate: (B, H, W) -> (B, 1, H, W)
        if target.ndim == 3:
            target = target.unsqueeze(1)
        # Ensure valid_mask has channel dim to match pred/target: (B, H, W) -> (B, 1, H, W)
        if valid_mask is not None and valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        # Rect validation: pred and target may have different spatial sizes.
        if pred.shape[-2:] != target.shape[-2:]:
            target, valid_mask = _resize_depth_target(target, valid_mask, pred.shape[-2:])

        # Label smoothing: add tiny Gaussian noise to depth target to prevent
        # overfitting exact pixel values.
        if self.training and self.target_noise_sigma > 0:
            noise = torch.randn_like(target) * self.target_noise_sigma
            target = (target + noise).clamp_min(0)

        for scale in self.scales:
            if scale != 1.0:
                pred_s = F.interpolate(pred, scale_factor=scale, mode="bilinear", align_corners=False)
                size_s = (int(round(pred.shape[-2] * scale)), int(round(pred.shape[-1] * scale)))
                target_s, valid_mask_s = _resize_depth_target(target, valid_mask, size_s)
            else:
                pred_s, target_s = pred, target
                valid_mask_s = valid_mask
            total_loss += self.silog_weight * self.silog(pred_s, target_s, valid_mask=valid_mask_s)
            if self.use_log_depth:
                # BerHu in log-space for scale-invariant depth prediction
                pred_log = torch.log(pred_s.clamp_min(1e-3))
                target_log = torch.log(target_s.clamp_min(1e-3))
                total_loss += 0.5 * self.berhu(pred_log, target_log, valid_mask=valid_mask_s)
            else:
                total_loss += 0.5 * self.berhu(pred_s, target_s, valid_mask=valid_mask_s)
        total_loss = total_loss / len(self.scales)

        # Gradient matching loss: direct structural constraint on depth edges
        if self.gradient_weight > 0:
            total_loss += self.gradient_fn(pred, target, valid_mask=valid_mask)

        # Edge-aware smoothness loss: prevent constant-depth predictions
        if self.smooth_weight > 0:
            total_loss += self.smooth_loss_fn(pred, img=img)

        # Image-edge alignment (no GT masks required; active at train + val).
        if self.image_edge_weight > 0:
            total_loss += self.image_edge_fn(pred, img)

        # Mask edge-aware loss (only when GT masks available, training time)
        if masks is not None and batch_idx is not None and self.edge_weight > 0:
            total_loss += self.edge_loss_fn(pred, masks, batch_idx)

        # Instance mask consistency loss (encourage uniform depth inside each object)
        if masks is not None and batch_idx is not None and self.consistency_weight > 0:
            total_loss += self.consistency_fn(pred, masks, batch_idx)

        return total_loss


def _resize_depth_target(target, valid_mask, size):
    """Masked bilinear resize of a depth map.

    Plain bilinear interpolation leaks zero padding (LetterBox borders, invalid
    pixels) into neighbouring valid cells as fake low depths. Interpolating
    depth x mask and renormalizing by the interpolated mask avoids this, and
    cells that are not fully valid after resizing are marked invalid.
    """
    vm = valid_mask.to(dtype=torch.float32) if valid_mask is not None else torch.ones_like(target, dtype=torch.float32)
    t = F.interpolate(target * vm, size=size, mode="bilinear", align_corners=False)
    m = F.interpolate(vm, size=size, mode="bilinear", align_corners=False)
    t = t / m.clamp_min(1e-6)
    if valid_mask is None:
        return t, None
    return t, m > 0.999




class DepthSegmentationLoss(v8SegmentationLoss):
    """Segmentation + Depth joint loss.

    When freeze_seg=True, the segmentation loss is skipped entirely: the seg
    path is frozen, its log values were zeroed anyway, and computing the
    assignment + mask losses every batch was pure overhead. An optional
    flip-consistency term (sym_weight) regularizes depth prediction symmetry.
    """

    def __init__(self, model, depth_weight=0.5, freeze_seg=False, sym_weight=0.0, tal_topk=10, tal_topk2=None, use_log_depth=False):
        super().__init__(model, tal_topk, tal_topk2)
        self.depth_weight = depth_weight
        self.freeze_seg = freeze_seg
        self.sym_weight = sym_weight
        self.head = model.model[-1]  # DepthSegment26 head; stashes depth-path tensors each train forward
        self.model = model  # kept for the L2-SP regularizer
        # end2end models run inference on the one2one branch, so it must be trained too.
        # Without this the one2one head keeps its initialization bias (~1e-4 confidence)
        # and every validation prediction falls below the conf threshold -> mAP stays 0.
        self.one2one_seg_loss = (
            v8SegmentationLoss(model, tal_topk=7, tal_topk2=1) if getattr(model, "end2end", False) else None
        )
        self.depth_loss_fn = MultiScaleDepthLoss(
            scales=(1.0, 0.5),
            edge_weight=0.6,
            consistency_weight=0.05,
            smooth_weight=0.1,
            image_edge_weight=0.2,
            gradient_weight=0.5,
            silog_weight=1.3,
            use_log_depth=use_log_depth,
        )
        self._loss_names = ["box", "seg", "cls", "dfl", "semseg", "depth", "sym"]
        self.updates = 0  # for resume compatibility with end2end training
        # one2many/one2one loss weighting on the upstream E2ELoss schedule:
        # one2many decays 0.8 -> 0.1 while one2one grows 0.2 -> 0.9. A fixed weight of
        # 1.0 for the one2one term collapses the branch that inference actually uses
        # (confidence drops below the validation threshold -> mAP collapses).
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def update(self) -> None:
        """Update the one2many/one2one loss weights (upstream E2ELoss schedule)."""
        self.updates += 1
        self.o2m = self.decay(self.updates)
        self.o2o = max(self.total - self.o2m, 0)

    def decay(self, x: float) -> float:
        """Decay the one2many weight from ``o2m_copy`` to ``final_o2m`` over the epochs."""
        epochs = int(getattr(self.hyp, "epochs", 1) or 1)
        return max(1 - x / max(epochs - 1, 1), 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m

    def loss(self, preds, batch):
        """Compute segmentation + depth joint loss.

        Returns:
            tuple: (total_loss, loss_items) where loss_items = [box, seg, cls, dfl, semseg, depth, sym]
        """
        # Eval mode: preds may be a tuple ((y, proto), preds_dict) from Segment26.
        # Extract the preds_dict which contains the depth key.
        if isinstance(preds, tuple) and len(preds) == 2 and isinstance(preds[1], dict):
            preds = preds[1]

        # Handle end2end nested dict: extract one2many for segmentation loss
        seg_preds = preds
        if isinstance(preds, dict) and "one2many" in preds:
            seg_preds = preds["one2many"]

        seg_loss_val = None
        loss_items = None
        if not self.freeze_seg:
            seg_loss, loss_items = super().loss(seg_preds, batch)
            seg_loss_val = seg_loss.sum() * self.o2m
            # Also train the one2one branch: for end2end heads this is the branch used at
            # inference, and it is otherwise never touched by the loss above. The weight
            # follows the upstream E2ELoss schedule (o2o grows 0.2 -> 0.9).
            if self.one2one_seg_loss is not None and isinstance(preds, dict) and "one2one" in preds:
                o2o_loss, _ = self.one2one_seg_loss.loss(preds["one2one"], batch)
                seg_loss_val = seg_loss_val + o2o_loss.sum() * self.o2o

        # Depth loss uses original preds (which has depth key)
        device = batch["img"].device
        depth_pred = preds.get("depth") if isinstance(preds, dict) else None
        d_loss = None
        sym_loss = None
        if depth_pred is not None and batch.get("depth") is not None:
            depth_target = batch["depth"].to(depth_pred.device)
            # valid_mask: ignore pixels where depth_target == 0 (missing/invalid depth)
            valid_mask = depth_target > 0
            d_loss = self.depth_loss_fn(
                depth_pred,
                depth_target,
                masks=batch.get("masks"),
                batch_idx=batch.get("batch_idx"),
                valid_mask=valid_mask,
                img=batch.get("img"),
            )
            if self.sym_weight > 0:
                sym_loss = self._symmetry_loss(depth_pred, depth_target, valid_mask, img=batch.get("img"))

        # Assemble per-component items: [box, seg, cls, dfl, semseg, depth, sym]
        if loss_items is not None and loss_items.numel() >= 5:
            seg_items = loss_items[:5]
        elif loss_items is not None:
            seg_items = torch.cat([loss_items[:4], torch.zeros(1, device=loss_items.device)])
        else:
            seg_items = torch.zeros(5, device=device)
        depth_item = d_loss.detach().reshape(1).to(device) if d_loss is not None else torch.zeros(1, device=device)
        sym_item = sym_loss.detach().reshape(1).to(device) if sym_loss is not None else torch.zeros(1, device=device)
        combined_loss_items = torch.cat([seg_items.to(device), depth_item, sym_item])

        # Total: seg contributes only when it carries gradients (freeze_seg skips it).
        total = torch.zeros((), device=device)
        if seg_loss_val is not None and seg_loss_val.requires_grad:
            total = total + seg_loss_val
        if d_loss is not None:
            total = total + self.depth_weight * d_loss
        if sym_loss is not None:
            total = total + self.sym_weight * sym_loss
        # L2-SP: anchor (possibly unfrozen) backbone/neck weights to their pretrained
        # values so depth gradients can adapt shared features without destroying the
        # COCO segmentation capability they carry.
        sp_ref = getattr(self.model, "sp_reference", None)
        sp_w = float(getattr(self.model, "sp_weight", 0.0) or 0.0)
        if sp_w > 0 and sp_ref:
            penalty = total.new_zeros(())
            for pname, p in self.model.named_parameters():
                ref = sp_ref.get(pname)
                if ref is not None and p.requires_grad:
                    penalty = penalty + torch.mean((p - ref.to(p.device)) ** 2)
            total = total + sp_w * penalty
        return total, combined_loss_items

    def _symmetry_loss(self, depth_pred, depth_target, valid_mask, img=None):
        """Flip-consistency loss |D(x) - flip(D(flip(x)))| on valid pixels.

        Directly targets the left/right symmetry diagnostic measured by
        diagnose_depth.py. Re-runs only the depth decoder (not the backbone) on
        horizontally flipped features stashed by the head during this forward.
        """
        head = getattr(self, "head", None)
        feats = getattr(head, "_depth_path_feats", None) if head is not None else None
        if feats is None:  # eval/validation forwards do not stash features
            return None
        guidance = getattr(head, "_seg_guidance", None)
        rgb = img if img is not None else getattr(head, "_input_img", None)
        depth_scale = getattr(head, "depth_scale", 100.0)
        flipped_feats = [torch.flip(f, dims=[-1]) for f in feats]
        flipped_guidance = torch.flip(guidance, dims=[-1]) if guidance is not None else None
        flipped_rgb = torch.flip(rgb, dims=[-1]) if rgb is not None else None
        d_flipped = head.mask_guided_depth_decoder(flipped_feats, flipped_guidance, rgb=flipped_rgb)
        if getattr(head, "use_log_depth", False):
            d_flipped = torch.exp(torch.clamp(d_flipped, max=20))
        else:
            d_flipped = torch.sigmoid(d_flipped) * depth_scale
        d_flipped = torch.flip(d_flipped, dims=[-1])
        if d_flipped.shape[-2:] != depth_pred.shape[-2:]:
            d_flipped = F.interpolate(d_flipped, size=depth_pred.shape[-2:], mode="bilinear", align_corners=False)
        diff = (depth_pred - d_flipped).abs()
        vm = valid_mask
        if vm.shape[-2:] != diff.shape[-2:]:
            vm = F.interpolate(vm.float().unsqueeze(1), size=diff.shape[-2:], mode="nearest").squeeze(1) > 0.5
        if not vm.any():
            return diff.sum() * 0.0
        return diff[vm.unsqueeze(1) if diff.dim() == 4 else vm].mean()
