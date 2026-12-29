"""V4 image matching, leave-one-out class supervision and relational distillation.

Input order is training-fold order from split_indices, ten adjacent rows per
concept. The validation and test sets must never be passed to this module.
The only inference path remains EEG -> CLIP space -> fixed raw centers.
"""
import torch
from torch.nn import functional as F


@torch.no_grad()
def leave_one_out_galleries(raw_clip):
    """g[j,c] is the raw mean of the nine pictures of class c excluding j."""
    if raw_clip.ndim != 2 or len(raw_clip) % 10:
        raise ValueError("Expected ten grouped training images per class")
    x = raw_clip.detach().float().reshape(-1, 10, raw_clip.size(-1))
    return ((x.sum(1, keepdim=True)-x)/9).transpose(0,1).contiguous()


def objective(z, ix, normalized_clip, galleries=None, eva=None, tau=0.07,
              center_weight=0.1, teacher_weight=0.1):
    """ix indexes the local, grouped training fold, never the global class IDs.

    Both optional coefficients are starting hypotheses, not literature values.
    Call with galleries=None, eva=None to reproduce V3-A's loss. Otherwise
    build the galleries once per fold, and supply frozen EVA rows in that order.
    """
    z = z.float()  # unit-normalized by SpatialDecoder
    v = normalized_clip[ix].detach().float()
    labels = torch.arange(len(ix),device=z.device)
    logits = (z @ v.T) / tau
    image = (F.cross_entropy(logits,labels) + F.cross_entropy(logits.T,labels)) * 0.5
    center = z.new_zeros(())
    teacher = z.new_zeros(())
    if galleries is not None:
        if galleries.shape != (10, len(normalized_clip)//10, z.shape[1]):
            raise ValueError("Gallery does not match the current training fold")
        # Give every candidate the same number of photos, including negatives.
        for j in range(10):
            group = (ix % 10 == j)
            scores = z[group] @ galleries[j].detach().T
            center = center + F.cross_entropy(scores/tau, ix[group]//10, reduction="sum")
        center = center / len(ix)
    if eva is not None and len(ix) > 2:
        if len(eva) != len(normalized_clip):
            raise ValueError("Auxiliary teacher is not aligned with the training fold")
        # InfoNCE already supervises exact pairs. Distill only relations to
        # other photos, including other exemplars of the same concept.
        diagonal = torch.eye(len(ix), device=z.device, dtype=torch.bool)
        floor = torch.finfo(logits.dtype).min
        with torch.no_grad():
            u = F.normalize(eva[ix].float(), dim=1)
            relations = (u @ u.T) / tau
            soft = F.softmax(relations.masked_fill(diagonal, floor), dim=1)
        student = F.log_softmax(logits.masked_fill(diagonal, floor), dim=1)
        teacher = F.kl_div(student, soft, reduction="batchmean")
    return image + center_weight*center + teacher_weight*teacher, image, center, teacher


def self_check():
    # Synthetic inputs only. Verify class exclusion, shuffled indexing, gradients,
    # exact ablations, and support for unequal teacher/student feature widths.
    torch.manual_seed(17)
    raw = F.normalize(torch.randn(40,8),dim=1)
    galleries = leave_one_out_galleries(raw)
    g = raw.reshape(4,10,8)
    for j in range(10):
        torch.testing.assert_close(galleries[j],g[:,torch.arange(10)!=j].mean(1))
    ix = torch.tensor([27,4,11,31,2,21,38,6])
    z = F.normalize(torch.randn(len(ix),8),dim=1).requires_grad_()
    aux = torch.randn(40,13,requires_grad=True)
    y = torch.arange(len(ix))
    sim = (z @ raw[ix].T)/0.07
    ref = (F.cross_entropy(sim,y)+F.cross_entropy(sim.T,y))/2
    per_query = torch.stack([z[i] @ galleries[idx%10].T for i,idx in enumerate(ix)])
    center_ref = F.cross_entropy(per_query/0.07,ix//10)
    for use_center in (False,True):
        for use_teacher in (False,True):
            l,base,c,t = objective(z,ix,raw,galleries if use_center else None,
                                   aux if use_teacher else None)
            torch.testing.assert_close(base,ref)
            torch.testing.assert_close(c,center_ref if use_center else z.new_zeros(()))
            if not use_teacher:
                torch.testing.assert_close(t,z.new_zeros(()))
            else:
                mask = ~torch.eye(len(ix),dtype=torch.bool)
                u = F.normalize(aux[ix],dim=1)
                soft = F.softmax((u@u.T)[mask].reshape(len(ix),-1)/0.07,dim=1)
                student = F.log_softmax(sim[mask].reshape(len(ix),-1),dim=1)
                torch.testing.assert_close(t,F.kl_div(student,soft,reduction="batchmean"))
            z.grad = None
            l.backward()
            assert aux.grad is None and torch.isfinite(z.grad).all()
    print("Four synthetic loss checks passed. No EEG fitting or evaluation.")


if __name__ == "__main__":
    self_check()
