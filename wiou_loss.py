#!/usr/bin/env python3
"""Wise-IoU (WIoU) thay CIoU trong box regression loss của ultralytics 8.4.80.

Nguồn công thức: Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic
Focusing Mechanism" (arXiv:2301.10051), đối chiếu code repo chính thức
github.com/Instinct323/Wise-IoU (iou.py).

Với L_IoU = 1 - IoU (IoU thường, KHÔNG phải CIoU):
    v1: L = exp(d²_center / d²_enclosing.detach()) · L_IoU
    v2: L = L_v1 · √β
    v3: L = L_v1 · β/(δ·α^(β-δ))          β = L_IoU.detach() / L̄_IoU

L̄_IoU là running mean của L_IoU, cập nhật mỗi batch train, khởi tạo 1.0.

CÁCH DÙNG — phải patch TRƯỚC model.train() vì criterion được tạo lazy
(nn/tasks.py: self.criterion chỉ sinh ra ở lần gọi model.loss() đầu tiên):

    import wiou_loss
    wiou_loss.patch(version=3)
    model = YOLO('yolov8s.pt')
    model.train(...)

PHẠM VI THAY ĐỔI: chỉ box regression loss. TaskAlignedAssigner (utils/tal.py) vẫn
dùng CIoU cho label assignment — nó `from .metrics import bbox_iou` nên không bị
ảnh hưởng bởi patch này. Đây là cố ý, đúng chuẩn các bài áp dụng WIoU.
"""

import torch

import ultralytics.utils.loss as _ul_loss
from ultralytics.utils.loss import BboxLoss

EPS = 1e-7


class WIoUBboxLoss(BboxLoss):
    """BboxLoss của ultralytics nhưng thay CIoU bằng Wise-IoU. DFL giữ nguyên."""

    version = 3        # 1 | 2 | 3
    alpha = 1.7        # theo repo chính thức (không phải 1.9 như vài nguồn thứ cấp)
    delta = 2.7
    momentum = 1e-2

    def __init__(self, reg_max: int = 16):
        super().__init__(reg_max)
        # buffer đi theo .to(device) mà v8DetectionLoss gọi trên BboxLoss
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def _wiou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred/target: (N,4) xyxy (đơn vị stride). Trả (N,1) — loss, càng nhỏ càng tốt."""
        b1_x1, b1_y1, b1_x2, b1_y2 = pred.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = target.chunk(4, -1)

        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1

        inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
            b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
        ).clamp_(0)
        union = w1 * h1 + w2 * h2 - inter + EPS
        l_iou = 1.0 - inter / union

        # hộp bao nhỏ nhất
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
        l2_box = cw.pow(2) + ch.pow(2) + EPS
        # khoảng cách tâm bình phương — cùng công thức với bbox_iou() gốc
        rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4

        # v1: chỉ MẪU SỐ detach — chặn gradient "phình hộp bao để giảm loss",
        # tử số vẫn có gradient (đúng như repo gốc).
        loss = torch.exp(rho2 / l2_box.detach()) * l_iou

        if self.version == 1:
            return loss

        # running mean cập nhật TRƯỚC khi tính β (khớp thứ tự repo gốc).
        # Guard bằng is_grad_enabled() chứ KHÔNG dùng self.training: BboxLoss không phải
        # submodule của model nên model.eval() không lan tới đây, self.training luôn True.
        # Validation chạy dưới @smart_inference_mode() nên is_grad_enabled() là tín hiệu đúng.
        if torch.is_grad_enabled():
            self.iou_mean.mul_(1 - self.momentum).add_(self.momentum * l_iou.detach().mean())

        beta = l_iou.detach() / self.iou_mean.clamp(min=EPS)  # .clamp không in-place

        if self.version == 2:
            return loss * beta.sqrt()

        # v3 — tính ở fp32: dưới autocast fp16, alpha^(β-δ) tràn thành inf khi β≳40,
        # hoàn toàn có thể xảy ra cuối training khi L̄_IoU đã nhỏ.
        beta32 = beta.float()
        r = beta32 / (self.delta * torch.pow(torch.tensor(self.alpha, device=beta32.device), beta32 - self.delta))
        return loss * r.to(loss.dtype)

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
        """Giữ nguyên DFL của bản gốc, chỉ thay phần IoU."""
        # gọi bản gốc CHỈ để lấy loss_dfl — không copy khối DFL nên không lệch
        # khi ultralytics đổi. Chi phí thừa: một lần tính CIoU, không đáng kể.
        _, loss_dfl = super().forward(
            pred_dist, pred_bboxes, anchor_points, target_bboxes,
            target_scores, target_scores_sum, fg_mask, imgsz, stride,
        )
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        loss_wiou = self._wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = (loss_wiou * weight).sum() / target_scores_sum
        return loss_iou, loss_dfl


def patch(version: int = 3, alpha: float = 1.7, delta: float = 2.7, momentum: float = 1e-2):
    """Thay BboxLoss trong namespace ultralytics.utils.loss. Gọi TRƯỚC model.train().

    v8DetectionLoss.__init__ tra tên `BboxLoss` từ global của module lúc chạy, nên
    gán lại tên này là đủ — không đụng vào file trong site-packages.
    """
    assert version in (1, 2, 3), f"version phải là 1, 2 hoặc 3 — nhận {version}"
    WIoUBboxLoss.version = version
    WIoUBboxLoss.alpha = alpha
    WIoUBboxLoss.delta = delta
    WIoUBboxLoss.momentum = momentum
    _ul_loss.BboxLoss = WIoUBboxLoss
    print(f"[wiou] Đã patch BboxLoss -> WIoUBboxLoss (v{version}, alpha={alpha}, delta={delta}, momentum={momentum})")


def log_active_loss(trainer):
    """Callback in ra loss class đang dùng thật + iou_mean. Dùng để bắt lỗi patch không ăn.

    Gắn vào on_train_epoch_end. Epoch 1 PHẢI in WIoUBboxLoss; nếu in BboxLoss là patch hỏng.
    """
    crit = getattr(getattr(trainer, "model", None), "criterion", None)
    bl = getattr(crit, "bbox_loss", None)
    name = type(bl).__name__ if bl is not None else "chưa khởi tạo"
    mean = f"{float(bl.iou_mean):.4f}" if hasattr(bl, "iou_mean") else "n/a"
    print(f"  [wiou] loss class = {name}  iou_mean = {mean}")
