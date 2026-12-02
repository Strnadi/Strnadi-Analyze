"""Mean-teacher consistency (Tarvainen & Valpola 2017), as used for sound-event detection in the
DCASE task 4 baselines.

The teacher is the exponential moving average of the student's own weights (`training/ema.py`,
the copy the trainer evaluates and saves anyway). The student is pulled towards what the teacher
predicts for the same audio under a milder augmentation: mean squared error between the class
probabilities and between the per-frame outputs. No label is needed, so songs nobody labelled
take part, and nothing is thresholded: every example counts, with the confidence the teacher has
(FixMatch, `losses/fixmatch.py`, keeps only the confident ones and trains on the hard label).

The weight of the term is ramped up over the first epochs, because the teacher of an untrained
student predicts noise.

Returns a scalar.
"""

import math

import torch
import torch.nn.functional as F


def consistency_loss(student, teacher):
    """Mean squared error between the student's and the teacher's predictions.

    Args:
        student: model output dict of the student (with gradients).
        teacher: model output dict of the teacher for the same examples (treated as constant).

    The sum of up to three terms, each a mean over its entries:

    - `logits` (B, n_classes): the class probabilities;
    - `frame_logits` (B, T), where both have them: the per-frame song activity (sigmoid);
    - `element_logits` (B, n_tags, T), where both have them: the per-frame element tag
      probabilities.
    """
    loss = F.mse_loss(_probabilities(student['logits']), _probabilities(teacher['logits']).detach())

    if student.get('frame_logits') is not None and teacher.get('frame_logits') is not None:
        student_activity = torch.sigmoid(student['frame_logits'].float())
        teacher_activity = torch.sigmoid(teacher['frame_logits'].float())
        loss = loss + F.mse_loss(student_activity, teacher_activity.detach())

    if 'element_logits' in student and 'element_logits' in teacher:
        student_tags = _probabilities(student['element_logits'])
        teacher_tags = _probabilities(teacher['element_logits'])
        loss = loss + F.mse_loss(student_tags, teacher_tags.detach())
    return loss


def _probabilities(logits):
    """Softmax over the class axis (axis 1) of (B, n_classes) or (B, n_tags, T) logits."""
    return torch.softmax(logits.float(), 1)


def rampup(step, rampup_steps):
    """Factor between 0 and 1 for the consistency weight: exp(-5 (1 - step / rampup_steps)^2).

    The sigmoid-shaped ramp of the mean-teacher paper: about 0.007 at step 0, 0.29 half-way, 1 from
    `rampup_steps` on. `rampup_steps <= 0` gives 1 from the start.
    """
    if rampup_steps <= 0:
        return 1.0
    remaining = 1.0 - min(step, rampup_steps) / rampup_steps
    return math.exp(-5.0 * remaining * remaining)
