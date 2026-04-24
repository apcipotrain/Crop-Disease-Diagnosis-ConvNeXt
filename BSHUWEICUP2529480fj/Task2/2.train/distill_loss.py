# distill_loss.py
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, T=4, alpha=0.6):
    """
    L_total = (1-alpha)*CE + alpha*T^2 * KL(student_T || teacher_T)
    """
    # 1. 硬标签损失（交叉熵）
    ce_loss = F.cross_entropy(student_logits, labels)

    # 2. 软标签蒸馏损失（KL散度）
    log_p_s = F.log_softmax(student_logits / T, dim=1)
    p_t = F.softmax(teacher_logits / T, dim=1)

    kl_loss = F.kl_div(log_p_s, p_t, reduction='batchmean')

    return (1 - alpha) * ce_loss + alpha * (T * T) * kl_loss
