import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import LightGCN


def load_ml100k(data_dir: Path, device: torch.device) -> dict:
    """Load MovieLens-100K (ua.base / ua.test) as an implicit-feedback bipartite graph."""
    cols = ["user", "item", "rating", "ts"]
    train_df = pd.read_csv(data_dir / "ua.base", sep="\t", names=cols)
    test_df = pd.read_csv(data_dir / "ua.test", sep="\t", names=cols)

    n_users, n_items = 943, 1682
    train_u = torch.tensor(train_df["user"].values - 1, dtype=torch.long, device=device)
    train_i = torch.tensor(train_df["item"].values - 1, dtype=torch.long, device=device)
    test_u = torch.tensor(test_df["user"].values - 1, dtype=torch.long, device=device)
    test_i = torch.tensor(test_df["item"].values - 1, dtype=torch.long, device=device)

    # Offset item IDs by n_users into [943, 2624] and build bidirectional message-passing edges
    src = torch.cat([train_u, train_i + n_users])
    dst = torch.cat([train_i + n_users, train_u])
    edge_index = torch.stack([src, dst])

    train_mat = torch.zeros(n_users, n_items, dtype=torch.bool, device=device)
    train_mat[train_u, train_i] = True

    test_mat = torch.zeros(n_users, n_items, dtype=torch.float32, device=device)
    test_mat[test_u, test_i] = 1.0

    return {
        "n_users": n_users,
        "n_items": n_items,
        "train_u": train_u,
        "train_i": train_i,
        "edge_index": edge_index,
        "train_mat": train_mat,
        "test_mat": test_mat,
    }


def sample_negatives(
    users: torch.Tensor, train_mat: torch.Tensor, n_items: int
) -> torch.Tensor:
    """Vectorized rejection sampling of items unseen by each user in train_mat."""
    neg = torch.randint(0, n_items, (len(users),), device=users.device)
    bad = train_mat[users, neg]
    while bad.any():
        neg[bad] = torch.randint(0, n_items, (int(bad.sum()),), device=users.device)
        bad = train_mat[users, neg]
    return neg


def train_step(
    model: LightGCN,
    optimizer: torch.optim.Optimizer,
    edge_index: torch.Tensor,
    u: torch.Tensor,
    pos: torch.Tensor,
    train_mat: torch.Tensor,
    n_users: int,
    n_items: int,
    reg_weight: float,
    neg: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Run one BPR + Layer-0 L2 regularized optimization step."""
    if neg is None:
        neg = sample_negatives(u, train_mat, n_items)

    emb = model.get_embedding(edge_index)
    e_u = emb[u]
    e_pos = emb[pos + n_users]
    e_neg = emb[neg + n_users]

    pos_score = (e_u * e_pos).sum(dim=1)
    neg_score = (e_u * e_neg).sum(dim=1)
    bpr = -F.logsigmoid(pos_score - neg_score).mean()

    # Apply L2 regularization strictly to active Layer-0 embeddings
    e0 = model.embedding.weight
    reg = (
        e0[u].pow(2).sum()
        + e0[pos + n_users].pow(2).sum()
        + e0[neg + n_users].pow(2).sum()
    ) / (2 * len(u))
    loss = bpr + reg_weight * reg

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item(), bpr.item()


@torch.no_grad()
def evaluate(
    model: LightGCN,
    edge_index: torch.Tensor,
    train_mat: torch.Tensor,
    test_mat: torch.Tensor,
    n_users: int,
    k: int = 20,
) -> tuple[float, float]:
    """Compute full-catalog Recall@K and NDCG@K with training items masked."""
    model.eval()
    emb = model.get_embedding(edge_index)
    scores = emb[:n_users] @ emb[n_users:].T
    scores[train_mat] = -float("inf")
    topk = scores.topk(k, dim=1).indices

    hits = test_mat.gather(1, topk)
    n_test = test_mat.sum(dim=1)
    valid = n_test > 0

    recall = (hits.sum(dim=1) / n_test.clamp(min=1))[valid].mean()

    discount = 1.0 / torch.log2(
        torch.arange(2, k + 2, dtype=torch.float32, device=emb.device)
    )
    dcg = (hits * discount).sum(dim=1)
    ideal = (
        torch.arange(k, device=emb.device)[None, :] < n_test[:, None]
    ).float()
    idcg = (ideal * discount).sum(dim=1)
    ndcg = (dcg / idcg.clamp(min=1e-9))[valid].mean()

    model.train()
    return recall.item(), ndcg.item()


def save_artifacts(
    batch_losses: list[float],
    epoch_losses: list[float],
    evals: list[tuple[int, float, float]],
    num_train: int,
    args: argparse.Namespace,
) -> None:
    """Save loss/metric plots and CSV evaluation log for the configured depth."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    steps_per_epoch = int(np.ceil(num_train / args.batch_size))

    ax[0].plot(batch_losses, alpha=0.35, label="raw batch loss")
    ax[0].plot(
        [(i + 0.5) * steps_per_epoch for i in range(len(epoch_losses))],
        epoch_losses,
        label="epoch mean",
    )
    ax[0].set_xlabel("training step")
    ax[0].set_ylabel("Total loss (BPR + L2)")
    ax[0].set_title(f"Training loss (L={args.layers})")
    ax[0].legend()

    ax[1].plot([e[0] for e in evals], [e[1] for e in evals], marker="o", label=f"Recall@{args.k}")
    ax[1].plot([e[0] for e in evals], [e[2] for e in evals], marker="o", label=f"NDCG@{args.k}")
    ax[1].set_xlabel("epoch")
    ax[1].set_title(f"Held-out ranking metrics (L={args.layers})")
    ax[1].legend()

    plt.tight_layout()
    plot_path = f"loss_curve_{args.layers}layer.png"
    csv_path = f"metrics_{args.layers}layer.csv"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    pd.DataFrame(
        evals, columns=["epoch", f"recall@{args.k}", f"ndcg@{args.k}"]
    ).to_csv(csv_path, index=False)
    print(f"saved {plot_path} and {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGCN depth ablation on MovieLens-100K")
    parser.add_argument("--data-dir", type=Path, default=Path("ml-100k"))
    parser.add_argument("--layers", type=int, default=1, help="Number of propagation layers")
    parser.add_argument("--emb-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--reg", type=float, default=1e-4, help="Layer-0 L2 weight")
    parser.add_argument("--k", type=int, default=20, help="Top-K evaluation cutoff")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sanity-overfit",
        action="store_true",
        help="Overfit a single fixed mini-batch to verify gradient flow",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_ml100k(args.data_dir, device)

    n_users, n_items = data["n_users"], data["n_items"]
    train_u, train_i = data["train_u"], data["train_i"]
    edge_index = data["edge_index"]
    train_mat, test_mat = data["train_mat"], data["test_mat"]

    print(
        f"device: {device} | layers: {args.layers} | "
        f"train: {len(train_u)} | test: {int(test_mat.sum().item())} | "
        f"edge_index: {tuple(edge_index.shape)}"
    )

    model = LightGCN(
        num_nodes=n_users + n_items,
        embedding_dim=args.emb_dim,
        num_layers=args.layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.sanity_overfit:
        idx = torch.arange(args.batch_size, device=device)
        u, pos = train_u[idx], train_i[idx]
        fixed_neg = sample_negatives(u, train_mat, n_items)
        for step in range(300):
            loss, bpr = train_step(
                model, optimizer, edge_index, u, pos, train_mat, n_users, n_items, args.reg, neg=fixed_neg
            )
            if step % 50 == 0:
                print(f"overfit step {step:3d} | total {loss:.4f} | bpr {bpr:.4f}")
        return

    batch_losses, epoch_losses, evals = [], [], []
    model.train()

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(train_u), device=device)
        running = []
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            loss, _ = train_step(
                model, optimizer, edge_index, train_u[idx], train_i[idx],
                train_mat, n_users, n_items, args.reg,
            )
            running.append(loss)

        batch_losses.extend(running)
        epoch_losses.append(float(np.mean(running)))

        msg = f"epoch {epoch:3d} | loss {epoch_losses[-1]:.4f}"
        if epoch == 1 or epoch % args.eval_every == 0:
            r, n = evaluate(model, edge_index, train_mat, test_mat, n_users, k=args.k)
            evals.append((epoch, r, n))
            msg += f" | Recall@{args.k} {r:.4f} | NDCG@{args.k} {n:.4f}"
        print(msg)

    save_artifacts(batch_losses, epoch_losses, evals, len(train_u), args)


if __name__ == "__main__":
    main()
