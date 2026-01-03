import torch.nn.functional as F


def constrained_mse_loss(
    preds,
    targets,
    q1_1_vals,
    q1_2_vals,
    alpha=1.0,
    use_smooth=True,  # Set use_smooth=True for SmoothL1Loss (less sensitive to outliers), or False for classic MSE.
    confidence_thresh=0.6
):
    """
    Loss function for regression across multiple question groups.
    - Q2 and Q7 are softmax groups with hierarchical constraints from Q1.
    - Q6 is softmax (odd vs not odd), no constraint.
    - Q8 is sigmoid (multi-hot), no constraint.
    - Q1_1 and Q1_2 are the sum of Q7 and Q2 groups, respectively.
    - Q1_1 and Q1_2 are used to constrain the sum of Q7 and Q2 groups.
    """

    # === Split model predictions ===
    pred_q2 = preds[:, 0:2]   # Q2: disk edge-on vs not
    pred_q7 = preds[:, 2:5]   # Q7: roundness
    pred_q6 = preds[:, 5:7]   # Q6: oddity yes/no
    pred_q8 = preds[:, 7:14]  # Q8: odd features (multi-hot)

    # === Split target labels ===
    tgt_q2 = targets[:, 0:2]
    tgt_q7 = targets[:, 2:5]
    tgt_q6 = targets[:, 5:7]
    tgt_q8 = targets[:, 7:14]

    # === Loss function selector ===
    loss_fn = F.smooth_l1_loss if use_smooth else F.mse_loss # Use SmoothL1Loss for less sensitivity to outliers

    # === Base losses ===
    loss_q2 = F.mse_loss(pred_q2, tgt_q2)
    loss_q7 = F.mse_loss(pred_q7, tgt_q7)
    loss_q6 = F.mse_loss(pred_q6, tgt_q6)
    loss_q8 = F.mse_loss(pred_q8, tgt_q8)

    # === Constraint losses on Q2 and Q7 (sum-to-Q1 targets) ===
    pred_q2_sum = pred_q2.sum(dim=1)
    pred_q7_sum = pred_q7.sum(dim=1)

    # Confidence-based masking
    mask_q2 = (q1_2_vals > confidence_thresh).float()
    mask_q7 = (q1_1_vals > confidence_thresh).float()

    constraint_q2 = loss_fn(pred_q2_sum, q1_2_vals, reduction='none')
    constraint_q7 = loss_fn(pred_q7_sum, q1_1_vals, reduction='none')

    # Apply confidence masking
    constraint_q2 = (constraint_q2 * mask_q2).mean()
    constraint_q7 = (constraint_q7 * mask_q7).mean()
    constraint_loss = constraint_q2 + constraint_q7

    # === Final loss ===
    total_loss = loss_q2 + loss_q7 + loss_q6 + loss_q8 + alpha * constraint_loss
    return total_loss
