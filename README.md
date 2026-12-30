# LightGCN Collaborative Filtering: Depth & Over-Smoothing Analysis

A PyTorch Geometric implementation of **LightGCN** (He et al., SIGIR 2020) evaluated on the **MovieLens-100K** (`ua.base` / `ua.test`) implicit-feedback benchmark. This project studies how message-passing depth ($L \in \{1, 3, 6\}$) affects optimization dynamics, convergence speed, and Top-20 ranking quality on a dense bipartite interaction graph.

## 1. Architecture & Engineering Highlights

* **Bipartite Node-Offset Wiring:** Maps 943 users to node indices `[0, 942]` and offsets 1,682 items by `+943` to `[943, 2624]` in a unified 2,625-node homogeneous graph. Training interactions are stacked bidirectionally (`User <-> Item`) into an `edge_index` tensor of shape `[2, 181140]`.
* **Vectorized Rejection Negative Sampling:** Uses an $O(1)$ boolean adjacency lookup matrix (`train_mat`, shape `[943, 1682]`) with iterative boolean masking (`while bad.any()`) to resample collided negatives exclusively for affected batch indices without Python loops.
* **BPR Loss & Layer-0 $L_2$ Regularization:** Optimizes pairwise ranking margins $-\frac{1}{B}\sum \log \sigma(\hat{y}_{ui} - \hat{y}_{uj})$. Rather than applying global optimizer `weight_decay` (which penalizes inactive node embeddings every step), $L_2$ regularization is applied strictly to active batch indices in the learnable Layer-0 embedding table $e^{(0)}$:

```python
pos_score = (e_u * e_pos).sum(dim=1)
neg_score = (e_u * e_neg).sum(dim=1)
bpr = -F.logsigmoid(pos_score - neg_score).mean()

e0 = model.embedding.weight
reg = (
    e0[u].pow(2).sum()
    + e0[pos + n_users].pow(2).sum()
    + e0[neg + n_users].pow(2).sum()
) / (2 * len(u))
loss = bpr + REG * reg
