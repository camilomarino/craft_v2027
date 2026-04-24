import torch
import torch.nn as nn


class Loss(nn.Module):
    def __init__(self):
        super(Loss, self).__init__()

    def forward(self, gt_region, gt_affinity, pred_region, pred_affinity, conf_map):
        loss = torch.mean(
            ((gt_region - pred_region).pow(2) + (gt_affinity - pred_affinity).pow(2))
            * conf_map
        )
        return loss


class Maploss_v2(nn.Module):
    def __init__(self):

        super(Maploss_v2, self).__init__()

    def batch_image_loss(self, pred_score, label_score, neg_rto, n_min_neg):

        # positive_loss
        positive_pixel = (label_score > 0.1).float()
        positive_pixel_number = torch.sum(positive_pixel)

        positive_loss_region = pred_score * positive_pixel

        # negative_loss
        negative_pixel = (label_score <= 0.1).float()
        negative_pixel_number = torch.sum(negative_pixel)
        negative_loss_region = pred_score * negative_pixel

        if positive_pixel_number != 0:
            if negative_pixel_number < neg_rto * positive_pixel_number:
                negative_loss = (
                    torch.sum(
                        torch.topk(
                            negative_loss_region.view(-1), n_min_neg, sorted=False
                        )[0]
                    )
                    / n_min_neg
                )
            else:
                negative_loss = torch.sum(
                    torch.topk(
                        negative_loss_region.view(-1),
                        int(neg_rto * positive_pixel_number),
                        sorted=False,
                    )[0]
                ) / (positive_pixel_number * neg_rto)
            positive_loss = torch.sum(positive_loss_region) / positive_pixel_number
        else:
            # only negative pixel
            negative_loss = (
                torch.sum(
                    torch.topk(negative_loss_region.view(-1), n_min_neg, sorted=False)[
                        0
                    ]
                )
                / n_min_neg
            )
            positive_loss = 0.0
        total_loss = positive_loss + negative_loss
        return total_loss

    def forward(
        self,
        region_scores_label,
        affinity_socres_label,
        region_scores_pre,
        affinity_scores_pre,
        mask,
        neg_rto,
        n_min_neg,
    ):
        loss_fn = torch.nn.MSELoss(reduction="none")
        assert (
            region_scores_label.size() == region_scores_pre.size()
            and affinity_socres_label.size() == affinity_scores_pre.size()
        )
        loss1 = loss_fn(region_scores_pre, region_scores_label)
        loss2 = loss_fn(affinity_scores_pre, affinity_socres_label)

        loss_region = torch.mul(loss1, mask)
        loss_affinity = torch.mul(loss2, mask)

        char_loss = self.batch_image_loss(
            loss_region, region_scores_label, neg_rto, n_min_neg
        )
        affi_loss = self.batch_image_loss(
            loss_affinity, affinity_socres_label, neg_rto, n_min_neg
        )
        return char_loss + affi_loss


class Maploss_v3(nn.Module):
    def __init__(self):

        super(Maploss_v3, self).__init__()

    def single_image_loss(self, pre_loss, loss_label, neg_rto, n_min_neg):

        batch_size = pre_loss.shape[0]

        positive_loss, negative_loss = 0, 0
        for single_loss, single_label in zip(pre_loss, loss_label):

            # positive_loss
            pos_pixel = (single_label >= 0.1).float()
            n_pos_pixel = torch.sum(pos_pixel)
            pos_loss_region = single_loss * pos_pixel
            positive_loss += torch.sum(pos_loss_region) / max(n_pos_pixel, 1e-12)

            # negative_loss
            neg_pixel = (single_label < 0.1).float()
            n_neg_pixel = torch.sum(neg_pixel)
            neg_loss_region = single_loss * neg_pixel

            if n_pos_pixel != 0:
                if n_neg_pixel < neg_rto * n_pos_pixel:
                    negative_loss += torch.sum(neg_loss_region) / n_neg_pixel
                else:
                    n_hard_neg = max(n_min_neg, neg_rto * n_pos_pixel)
                    # n_hard_neg = neg_rto*n_pos_pixel
                    negative_loss += (
                        torch.sum(
                            torch.topk(neg_loss_region.view(-1), int(n_hard_neg))[0]
                        )
                        / n_hard_neg
                    )
            else:
                # only negative pixel
                negative_loss += (
                    torch.sum(torch.topk(neg_loss_region.view(-1), n_min_neg)[0])
                    / n_min_neg
                )

        total_loss = (positive_loss + negative_loss) / batch_size

        return total_loss

    def forward(
        self,
        region_scores_label,
        affinity_scores_label,
        region_scores_pre,
        affinity_scores_pre,
        mask,
        neg_rto,
        n_min_neg,
    ):
        loss_fn = torch.nn.MSELoss(reduction="none")

        assert (
            region_scores_label.size() == region_scores_pre.size()
            and affinity_scores_label.size() == affinity_scores_pre.size()
        )
        loss1 = loss_fn(region_scores_pre, region_scores_label)
        loss2 = loss_fn(affinity_scores_pre, affinity_scores_label)

        loss_region = torch.mul(loss1, mask)
        loss_affinity = torch.mul(loss2, mask)
        char_loss = self.single_image_loss(
            loss_region, region_scores_label, neg_rto, n_min_neg
        )
        affi_loss = self.single_image_loss(
            loss_affinity, affinity_scores_label, neg_rto, n_min_neg
        )

        return char_loss + affi_loss


class Maploss_v4(nn.Module):
    def __init__(
        self,
        *,
        loss_type="mse_smooth_l1",
        char_weight=1.0,
        affinity_weight=1.0,
        smooth_l1_beta=0.1,
        mse_weight=0.5,
        smooth_l1_weight=0.5,
    ):
        super(Maploss_v4, self).__init__()
        self.loss_type = str(loss_type)
        self.char_weight = float(char_weight)
        self.affinity_weight = float(affinity_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.mse_weight = float(mse_weight)
        self.smooth_l1_weight = float(smooth_l1_weight)

    def _pixel_loss(self, pred_score, label_score):
        if self.loss_type == "mse":
            return torch.nn.functional.mse_loss(
                pred_score, label_score, reduction="none"
            )
        if self.loss_type == "smooth_l1":
            return torch.nn.functional.smooth_l1_loss(
                pred_score,
                label_score,
                reduction="none",
                beta=self.smooth_l1_beta,
            )
        if self.loss_type == "mse_smooth_l1":
            mse_loss = torch.nn.functional.mse_loss(
                pred_score, label_score, reduction="none"
            )
            smooth_loss = torch.nn.functional.smooth_l1_loss(
                pred_score,
                label_score,
                reduction="none",
                beta=self.smooth_l1_beta,
            )
            return self.mse_weight * mse_loss + self.smooth_l1_weight * smooth_loss
        raise ValueError(f"Unknown maploss_v4 loss_type: {self.loss_type}")

    def single_image_loss(self, pre_loss, loss_label, neg_rto, n_min_neg):
        batch_size = pre_loss.shape[0]
        positive_loss, negative_loss = 0, 0
        for single_loss, single_label in zip(pre_loss, loss_label):
            pos_pixel = (single_label >= 0.1).float()
            n_pos_pixel = torch.sum(pos_pixel)
            pos_loss_region = single_loss * pos_pixel
            positive_loss += torch.sum(pos_loss_region) / max(n_pos_pixel, 1e-12)

            neg_pixel = (single_label < 0.1).float()
            n_neg_pixel = torch.sum(neg_pixel)
            neg_loss_region = single_loss * neg_pixel

            if n_pos_pixel != 0:
                if n_neg_pixel < neg_rto * n_pos_pixel:
                    negative_loss += torch.sum(neg_loss_region) / max(
                        n_neg_pixel, 1e-12
                    )
                else:
                    n_hard_neg = max(n_min_neg, neg_rto * n_pos_pixel)
                    n_hard_neg = min(int(n_hard_neg), int(neg_loss_region.numel()))
                    negative_loss += (
                        torch.sum(torch.topk(neg_loss_region.view(-1), n_hard_neg)[0])
                        / n_hard_neg
                    )
            else:
                n_hard_neg = min(int(n_min_neg), int(neg_loss_region.numel()))
                negative_loss += (
                    torch.sum(torch.topk(neg_loss_region.view(-1), n_hard_neg)[0])
                    / n_hard_neg
                )

        return (positive_loss + negative_loss) / batch_size

    def forward(
        self,
        region_scores_label,
        affinity_scores_label,
        region_scores_pre,
        affinity_scores_pre,
        mask,
        neg_rto,
        n_min_neg,
    ):
        assert (
            region_scores_label.size() == region_scores_pre.size()
            and affinity_scores_label.size() == affinity_scores_pre.size()
        )
        loss_region = self._pixel_loss(region_scores_pre, region_scores_label) * mask
        loss_affinity = (
            self._pixel_loss(affinity_scores_pre, affinity_scores_label) * mask
        )
        char_loss = self.single_image_loss(
            loss_region, region_scores_label, neg_rto, n_min_neg
        )
        affi_loss = self.single_image_loss(
            loss_affinity, affinity_scores_label, neg_rto, n_min_neg
        )
        return self.char_weight * char_loss + self.affinity_weight * affi_loss
