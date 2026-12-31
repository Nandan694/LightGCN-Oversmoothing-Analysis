# LightGCN Collaborative Filtering: Depth & Over-Smoothing Analysis

A PyTorch Geometric implementation of **LightGCN** (He et al., SIGIR 2020) evaluated on the **MovieLens-100K** (`ua.base` / `ua.test`) implicit-feedback benchmark. This project studies how message-passing depth ($`L \in \{1, 3, 6\}`$) affects optimization dynamics, convergence speed, and Top-20 ranking quality on a dense bipartite interaction graph.

## 1. Architecture & Engineering Highlights

* **Bipartite Node-Offset Wiring:** Maps 943 users to node indices `[0, 942]` and offsets 1,682 items by `+943` to `[943, 2624]` in a unified 2,625-node homogeneous graph. Training interactions are stacked bidirectionally (`User <-> Item`) into an `edge_index` tensor of shape `[2, 181140]`.
* **Vectorized Rejection Negative Sampling:** Uses an $O(1)$ boolean adjacency lookup matrix (`train_mat`, shape `[943, 1682]`) with iterative boolean masking (`while bad.any()`) to resample collided negatives exclusively for affected batch indices without Python loops.
* **BPR Loss & Layer-0 $L_2$ Regularization:** Optimizes pairwise ranking margins $`-\frac{1}{B}\sum \log \sigma(\hat{y}_{ui} - \hat{y}_{uj})`$. Rather than applying global optimizer `weight_decay` (which penalizes inactive node embeddings every step), $L_2$ regularization is applied strictly to active batch indices in the learnable Layer-0 embedding table $e^{(0)}$:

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
  ```

* **Full-Catalog Top-20 Ranking Evaluation:** Computes exact preference scores across all 1,682 items (`emb[:n_users] @ emb[n_users:].T`), masks training interactions with $-\infty$, and evaluates **Recall@20** and **NDCG@20** without sampled-metric bias.
* **Single-Batch Overfit Sanity Check:** Includes a `SANITY_OVERFIT` diagnostic mode to verify gradient flow by driving loss toward zero on a single mini-batch prior to full training.

---

## 2. Hyperparameter Configuration

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| Dataset | MovieLens-100K | `ua.base` (90,570 edges) / `ua.test` (9,430 edges), 5.71% density |
| `EMB_DIM` | `64` | Latent embedding dimension ($d$) |
| `NUM_LAYERS` | `1, 3, 6` | Message-passing propagation hops ($L$) |
| `LR` | `1e-3` | Adam learning rate |
| `BATCH` | `1024` | Training mini-batch size |
| `REG` | `1e-4` | Layer-0 $L_2$ regularization coefficient ($\lambda$) |
| `EPOCHS` | `100` | Full passes over the training interactions |
| `K` | `20` | Evaluation cutoff for Recall@20 and NDCG@20 |

---

## 3. Depth Ablation Study ($`L = 1, 3, 6`$)

In LightGCN, node embeddings at layer $k$ are propagated via symmetric degree-normalized neighborhood aggregation without feature transformation matrices or nonlinear activations, and combined across layers via uniform averaging:

$$
e_u^{(k+1)} = \sum_{i \in \mathcal{N}_u} \frac{1}{\sqrt{|\mathcal{N}_u|}\sqrt{|\mathcal{N}_i|}} e_i^{(k)}, \qquad e_u = \frac{1}{L+1} \sum_{k=0}^{L} e_u^{(k)}
$$

### Held-Out Ranking Performance (`ua.test`, 100 Epochs)

| Propagation Depth | Ep 10 Recall@20 | Ep 30 Recall@20 | Ep 100 Recall@20 | Ep 100 NDCG@20 | Ep 90 → 100 Recall $\Delta$ | Log File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1-Layer** | 0.2867 | 0.3232 | **0.3759** | **0.3645** | `+0.0017` | [`metrics_1layer.csv`](metrics_1layer.csv) |
| **3-Layer** | 0.1936 | 0.2800 | 0.3446 | 0.3310 | `+0.0041` | [`metrics_3layer.csv`](metrics_3layer.csv) |
| **6-Layer** | 0.1783 | 0.2650 | 0.3162 | 0.3039 | `+0.0082` | [`metrics_6layer.csv`](metrics_6layer.csv) |

### Training Loss & Ranking Metric Curves

#### 1-Layer Propagation (`NUM_LAYERS = 1`)
![1-Layer Training and Evaluation Curves](loss_curve_1layer.png)

#### 3-Layer Propagation (`NUM_LAYERS = 3`)
![3-Layer Training and Evaluation Curves](loss_curve_3layer.png)

#### 6-Layer Propagation (`NUM_LAYERS = 6`)
![6-Layer Training and Evaluation Curves](loss_curve_6layer.png)

### Key Findings

1. **Shallow propagation wins at a fixed 100-epoch budget:** Performance degrades monotonically with depth (`0.3759` → `0.3446` → `0.3162` Recall@20; `0.3645` → `0.3310` → `0.3039` NDCG@20). MovieLens-100K has a **5.71% interaction density** (average user degree ~96)—roughly two orders of magnitude denser than the sparse benchmarks in the original LightGCN paper (e.g., Gowalla at 0.08%)—causing multi-hop receptive fields to overlap rapidly across the 2,625-node graph.
2. **Depth induces a measurable warmup lag:** `1-Layer` rises sharply by Epoch 10 (`0.2867`), `3-Layer` stays flat until Epoch 20 (`0.2705`), and `6-Layer` initially dips at Epoch 10 (`0.1783`) before breaking out at Epoch 30 (`0.2650`).
3. **Planned Follow-Up (Separating Over-Smoothing from Under-Convergence):** Because `6-Layer` is still improving ~5× faster between Epochs 90 and 100 (`+0.0082`) than `1-Layer` (`+0.0017`), the next iteration will train all depths (including a `0-Layer` BPR-MF baseline) to convergence (300+ epochs) using a dedicated validation split and track mean pairwise cosine similarity of final embeddings to isolate true over-smoothing from optimization slowdown.

---

## 4. Repository Structure & Reproduction

* `SPIKE.py` — LightGCN training, negative sampling, full-catalog evaluation, and plotting script.
* `metrics_1layer.csv`, `metrics_3layer.csv`, `metrics_6layer.csv` — Logged Recall@20 and NDCG@20 trajectories every 10 epochs.
* `loss_curve_1layer.png`, `loss_curve_3layer.png`, `loss_curve_6layer.png` — Training BPR loss and held-out ranking metric curves.

### Setup & Run

Download the [MovieLens-100K](https://grouplens.org/datasets/movielens/100k/) dataset and extract `ua.base` and `ua.test` into a local `./ml-100k/` directory, then run:

```bash
pip install torch torch-geometric pandas numpy matplotlib
python SPIKE.py --layers 1  # repeat with --layers 3 and --layers 6
```
