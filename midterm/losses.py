import torch
import torch.nn.functional as F


# Three contrastive losses. Each gets z1 and z2, both [B, D]: z1[i] and z2[i] are the
# two views of image i, a positive pair. Every other view in the batch is a negative.


def view_similarities(z1, z2):
    """Cosine similarity between all 2B views, and where the positives are.

    Returns
        sim      [2B, 2B]  sim[i, k] = cosine similarity of view i and view k
        is_self  [2B, 2B]  True on the diagonal: a view with itself
        is_pos   [2B, 2B]  True where k is the other view of the same image

    The rows are z1 then z2, so the positive of row i is row i + B (or i - B).
    Everything that is neither self nor positive is a negative: 2B - 2 per row.
    """
    # .float(): with 16-bit precision exp(sim / temperature) would overflow.
    z = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=-1)  # [2B, D], every row has length 1
    sim = z @ z.t()

    n = sim.shape[0]
    index = torch.arange(n, device=sim.device)
    is_self = torch.eye(n, dtype=torch.bool, device=sim.device)
    is_pos = torch.zeros_like(is_self)
    is_pos[index, (index + n // 2) % n] = True
    return sim, is_self, is_pos


def nt_xent_loss(z1, z2, temperature):
    """NT-Xent (SimCLR).

        loss_i = -log( exp(s_ij / t) / sum over k != i of exp(s_ik / t) )

    This is cross-entropy over the other 2B - 1 views, where the correct "class"
    is the positive j. The positive is in the sum below the line as well.
    """
    sim, is_self, is_pos = view_similarities(z1, z2)
    logits = (sim / temperature).masked_fill(is_self, float("-inf"))  # a view is not its own negative
    return F.cross_entropy(logits, is_pos.float().argmax(dim=1))


def dcl_loss(z1, z2, temperature):
    """Decoupled contrastive loss (Yeh et al., 2022).

        loss_i = -s_ij / t + log( sum over the negatives k of exp(s_ik / t) )

    The same as NT-Xent, except that the positive is taken out of the sum.
    In NT-Xent an easy positive makes the whole gradient small, also the part that
    pushes negatives away. Without the positive in the sum that link is gone.
    """
    sim, is_self, is_pos = view_similarities(z1, z2)
    logits = sim / temperature
    pos = logits[is_pos]  # [2B]
    neg = torch.logsumexp(logits.masked_fill(is_self | is_pos, float("-inf")), dim=1)  # [2B]
    return (neg - pos).mean()


def triplet_loss(z1, z2, margin):
    """Margin triplet loss, on cosine similarity.

        loss_i = mean over the negatives k of max(0, s_ik - s_ij + margin)

    A negative costs nothing once it is less similar to the anchor than the
    positive is, by at least the margin. There is no temperature: every negative
    that breaks the margin pulls with the same strength.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")

    sim, is_self, is_pos = view_similarities(z1, z2)
    pos = sim[is_pos].unsqueeze(1)  # [2B, 1]
    loss = F.relu(sim - pos + margin)  # [2B, 2B]
    return loss[~(is_self | is_pos)].mean()  # negatives only


# config.CONTRASTIVE_LOSS -> the function. nt_xent and dcl take a temperature, triplet takes a margin.
LOSSES = {
    "nt_xent": nt_xent_loss,
    "dcl": dcl_loss,
    "triplet": triplet_loss,
}


@torch.no_grad()
def embedding_stats(z1, z2):
    """Three checks of a set of embeddings (Wang & Isola, 2020). z1[i] and z2[i] are a positive pair.

    alignment   mean squared distance between the two views of an image. Lower = the
                views land closer together. 0 is perfect.
    uniformity  log of the mean of exp(-2 * squared distance) over all pairs of images.
                Lower = the points are spread more evenly over the sphere. 0 means
                they all sit on one point.
    std         std of each dimension over the images, averaged over the dimensions,
                times sqrt(D). About 1 when every dimension is used, 0 when the
                embeddings collapsed to one point.
    All three use the L2-normalized vectors.
    """
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    alignment = (z1 - z2).pow(2).sum(dim=1).mean()
    uniformity = torch.pdist(z1).pow(2).mul(-2).exp().mean().log()
    std = z1.std(dim=0).mean() * z1.shape[1] ** 0.5
    return {"alignment": alignment, "uniformity": uniformity, "std": std}
