#!/usr/bin/env python3
"""
Unified revision runner v8 (positive-recency correction) for:
  Signed Continuous-Time Temporal Link Prediction
  on SNAP Bitcoin OTC / Bitcoin Alpha.

Designed for the one-week revision plan:
- datasets: bitcoinotc, bitcoinalpha
- variants: full, no_sign, no_gnn_time, no_transformer, vanilla_tgn
- seeds: arbitrary
- best-validation selection using exact full streaming-state snapshots and fixed evaluation negatives
- fixed chronological split: 70/15/15
- 1:1 PyG TemporalDataLoader negative sampling
- conventional mean-BCE logging in addition to the original summed optimization loss

IMPORTANT TASK DEFINITION
-------------------------
Observed timestamped interactions are positive examples.
Sampled non-edges are negative examples.
Signed ratings are edge/context features; they are NOT fraud labels.
Therefore this runner evaluates temporal link prediction, not direct fraud classification.
"""

import os
import gzip
import argparse
import json
import random
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from torch_geometric.data import TemporalData
from torch_geometric.loader import TemporalDataLoader
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader


URLS = {
    "bitcoinotc": "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
    "bitcoinalpha": "https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Determinism where practical; may reduce speed slightly.
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def resolve_dataset_path(dataset_name: str, data_dir: str) -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"soc-sign-{dataset_name}.csv.gz"

    if not path.exists():
        import urllib.request
        print(f"[data] Downloading {dataset_name} from SNAP...")
        urllib.request.urlretrieve(URLS[dataset_name], path)
    return path


def load_temporal_data(dataset_name: str, data_dir: str, variant: str):
    path = resolve_dataset_path(dataset_name, data_dir)

    with gzip.open(path, "rt") as f:
        df = pd.read_csv(f, header=None, names=["src", "dst", "rating", "time"])

    nodes = np.unique(np.concatenate([df["src"].values, df["dst"].values]))
    node_map = {node: i for i, node in enumerate(nodes)}

    src = torch.tensor(df["src"].map(node_map).values, dtype=torch.long)
    dst = torch.tensor(df["dst"].map(node_map).values, dtype=torch.long)
    t = torch.tensor(df["time"].values, dtype=torch.long)

    ratings = (df["rating"].values / 10.0).astype(np.float32)
    pos_flag = (ratings > 0).astype(np.float32)
    neg_flag = (ratings < 0).astype(np.float32)

    # Variant-specific raw event message.
    if variant in {"full", "no_gnn_time", "no_transformer"}:
        msg_np = np.stack([ratings, pos_flag, neg_flag], axis=1)
    elif variant in {"no_sign", "vanilla_tgn"}:
        # Rating scalar only: removes explicit positive/negative indicator channels.
        msg_np = ratings[:, None]
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    msg = torch.tensor(msg_np, dtype=torch.float32)

    # Stable chronological order.
    perm = torch.argsort(t)
    src, dst, t, msg = src[perm], dst[perm], t[perm], msg[perm]

    data = TemporalData(src=src, dst=dst, t=t, msg=msg)

    stats = {
        "dataset": dataset_name,
        "num_nodes": int(len(nodes)),
        "num_edges": int(len(df)),
        "positive_rating_pct": float((df["rating"] > 0).mean() * 100.0),
        "negative_rating_pct": float((df["rating"] < 0).mean() * 100.0),
        "zero_rating_pct": float((df["rating"] == 0).mean() * 100.0),
        "min_time": int(df["time"].min()),
        "max_time": int(df["time"].max()),
    }
    return data, len(nodes), stats


class HarmonicTimeEncoder(torch.nn.Module):
    """Custom cosine encoder used in the submitted model."""
    def __init__(self, out_channels):
        super().__init__()
        self.lin = torch.nn.Linear(1, out_channels)

    def forward(self, t):
        return torch.cos(self.lin(t.view(-1, 1)))


class FullGraphEmbedding(torch.nn.Module):
    """Submitted edge-aware TransformerConv with custom harmonic edge-time encoding."""
    def __init__(self, in_channels, out_channels, msg_dim, time_dim):
        super().__init__()
        self.time_enc = HarmonicTimeEncoder(time_dim)
        self.conv = TransformerConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=2,
            concat=False,
            edge_dim=msg_dim + time_dim,
        )

    def forward(self, x, last_update, edge_index, edge_t, edge_msg):
        if edge_index.numel() == 0:
            return x
        # Non-negative elapsed recency, matching the canonical PyG TGN example.
        # Under causal neighbor insertion, last_update[source] is at or after
        # the historical edge timestamp.
        rel_t = last_update[edge_index[0]] - edge_t
        rel_t_enc = self.time_enc(rel_t.to(torch.float32))
        edge_attr = torch.cat([edge_msg, rel_t_enc], dim=-1)
        return self.conv(x, edge_index, edge_attr=edge_attr)


class NoGNNTimeEmbedding(torch.nn.Module):
    """
    Ablation of the submitted custom GNN edge-time encoder.
    Note: canonical TGNMemory still retains its internal temporal encoding.
    """
    def __init__(self, in_channels, out_channels, msg_dim):
        super().__init__()
        self.conv = TransformerConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=2,
            concat=False,
            edge_dim=msg_dim,
        )

    def forward(self, x, last_update, edge_index, edge_t, edge_msg):
        if edge_index.numel() == 0:
            return x
        return self.conv(x, edge_index, edge_attr=edge_msg)


class NoTransformerEmbedding(torch.nn.Module):
    """Ablation replacing neighborhood TransformerConv with a node-wise linear projection."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x, last_update, edge_index, edge_t, edge_msg):
        return self.lin(x)


class VanillaTGNEmbedding(torch.nn.Module):
    """
    PyG-style TGN graph embedding:
    uses TGNMemory's own learned time encoder and rating-only raw messages.
    This is a practical vanilla-TGN baseline within the same codebase/protocol.
    """
    def __init__(self, in_channels, out_channels, msg_dim, time_dim, memory_time_enc):
        super().__init__()
        self.time_enc = memory_time_enc
        self.conv = TransformerConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=2,
            concat=False,
            edge_dim=msg_dim + time_dim,
        )

    def forward(self, x, last_update, edge_index, edge_t, edge_msg):
        if edge_index.numel() == 0:
            return x
        # Non-negative elapsed recency, matching the canonical PyG TGN example.
        # Under causal neighbor insertion, last_update[source] is at or after
        # the historical edge timestamp.
        rel_t = last_update[edge_index[0]] - edge_t
        rel_t_enc = self.time_enc(rel_t.to(torch.float32))
        edge_attr = torch.cat([edge_msg, rel_t_enc], dim=-1)
        return self.conv(x, edge_index, edge_attr=edge_attr)


class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_channels * 2, in_channels)
        self.lin2 = torch.nn.Linear(in_channels, 1)

    def forward(self, z_src, z_dst):
        h = torch.cat([z_src, z_dst], dim=-1)
        h = F.relu(self.lin1(h))
        return self.lin2(h)


def build_model(variant, num_nodes, raw_msg_dim, memory_dim, time_dim, embedding_dim, device):
    memory = TGNMemory(
        num_nodes=num_nodes,
        raw_msg_dim=raw_msg_dim,
        memory_dim=memory_dim,
        time_dim=time_dim,
        message_module=IdentityMessage(raw_msg_dim, memory_dim, time_dim),
        aggregator_module=LastAggregator(),
    ).to(device)

    if variant in {"full", "no_sign"}:
        gnn = FullGraphEmbedding(memory_dim, embedding_dim, raw_msg_dim, time_dim).to(device)
    elif variant == "no_gnn_time":
        gnn = NoGNNTimeEmbedding(memory_dim, embedding_dim, raw_msg_dim).to(device)
    elif variant == "no_transformer":
        gnn = NoTransformerEmbedding(memory_dim, embedding_dim).to(device)
    elif variant == "vanilla_tgn":
        gnn = VanillaTGNEmbedding(
            memory_dim, embedding_dim, raw_msg_dim, time_dim, memory.time_enc
        ).to(device)
    else:
        raise ValueError(variant)

    link_pred = LinkPredictor(embedding_dim).to(device)
    return memory, gnn, link_pred


def compute_embeddings(data, batch, memory, gnn, neighbor_loader, assoc, device):
    n_id, edge_index, e_id = neighbor_loader(batch.n_id)
    assoc[n_id] = torch.arange(n_id.size(0), device=device)

    z, last_update = memory(n_id)
    z = gnn(
        z,
        last_update,
        edge_index,
        data.t[e_id.to(data.t.device)].to(device),
        data.msg[e_id.to(data.msg.device)].to(device),
    )
    return z



def _capture_rng_state():
    state = {"torch": torch.random.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    torch.random.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


@torch.no_grad()
def evaluate_fixed_negatives(data, eval_data, batch_size, memory, gnn, link_pred,
                             neighbor_loader, assoc, device, eval_seed, update_state=True):
    """
    Evaluation with a fixed negative-sampling RNG seed.

    The global RNG state is restored afterward, so validation does not perturb
    the subsequent training RNG trajectory. Using the same eval_seed across
    model variants also makes evaluation negatives directly comparable.
    """
    rng_state = _capture_rng_state()
    try:
        random.seed(eval_seed)
        np.random.seed(eval_seed)
        torch.manual_seed(eval_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(eval_seed)

        return evaluate(
            data, eval_data, batch_size, memory, gnn, link_pred,
            neighbor_loader, assoc, device, update_state=update_state
        )
    finally:
        _restore_rng_state(rng_state)


def train_epoch(data, train_data, loader, memory, gnn, link_pred,
                neighbor_loader, optimizer, criterion, assoc, device):
    memory.train()
    gnn.train()
    link_pred.train()

    memory.reset_state()
    neighbor_loader.reset_state()

    total_original_sum_loss = 0.0
    total_mean_bce = 0.0
    total_events = 0

    for batch in loader:
        optimizer.zero_grad()
        batch = batch.to(device)

        z = compute_embeddings(
            data, batch, memory, gnn, neighbor_loader, assoc, device
        )

        pos_out = link_pred(z[assoc[batch.src]], z[assoc[batch.dst]])
        neg_out = link_pred(z[assoc[batch.src]], z[assoc[batch.neg_dst]])

        loss_pos = criterion(pos_out, torch.ones_like(pos_out))
        loss_neg = criterion(neg_out, torch.zeros_like(neg_out))

        # Preserve submitted optimization behavior.
        loss = loss_pos + loss_neg

        # Conventional BCE scale for reporting/reviewer reconciliation.
        mean_bce = 0.5 * (loss_pos + loss_neg)

        # Historical event becomes available only after prediction.
        memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
        neighbor_loader.insert(batch.src, batch.dst)

        loss.backward()
        optimizer.step()
        memory.detach()

        n = int(batch.num_events)
        total_original_sum_loss += float(loss.detach()) * n
        total_mean_bce += float(mean_bce.detach()) * n
        total_events += n

    return {
        "optimization_loss_sum": total_original_sum_loss / total_events,
        "mean_bce": total_mean_bce / total_events,
    }


@torch.no_grad()
def replay_history(data, history_data, batch_size, memory, neighbor_loader, device):
    """
    Reconstruct historical TGN state without optimizing parameters.

    IMPORTANT: TGNMemory has different update semantics in train/eval mode.
    We replay in training mode, exactly as a training epoch would update memory,
    then switch to eval mode so pending messages are flushed before evaluation.
    """
    loader = TemporalDataLoader(history_data, batch_size=batch_size, neg_sampling_ratio=0.0)

    memory.train()
    memory.reset_state()
    neighbor_loader.reset_state()

    for batch in loader:
        batch = batch.to(device)

        # Match the event-order state transition used by the submitted training code.
        # No gradient/model prediction is needed for memory warm-up itself.
        memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
        neighbor_loader.insert(batch.src, batch.dst)

    # PyG TGNMemory flushes pending training messages when changing to eval mode.
    memory.eval()


@torch.no_grad()
def evaluate(data, eval_data, batch_size, memory, gnn, link_pred,
             neighbor_loader, assoc, device, update_state=True):
    loader = TemporalDataLoader(eval_data, batch_size=batch_size, neg_sampling_ratio=1.0)

    memory.eval()
    gnn.eval()
    link_pred.eval()

    y_true, y_score = [], []

    for batch in loader:
        batch = batch.to(device)

        z = compute_embeddings(
            data, batch, memory, gnn, neighbor_loader, assoc, device
        )

        pos_out = link_pred(z[assoc[batch.src]], z[assoc[batch.dst]])
        neg_out = link_pred(z[assoc[batch.src]], z[assoc[batch.neg_dst]])

        y_true.append(
            torch.cat([torch.ones_like(pos_out), torch.zeros_like(neg_out)])
        )
        y_score.append(torch.cat([pos_out, neg_out]))

        if update_state:
            memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
            neighbor_loader.insert(batch.src, batch.dst)

    y_true = torch.cat(y_true).cpu().numpy().reshape(-1)
    y_prob = torch.cat(y_score).sigmoid().cpu().numpy().reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def reset_and_replay_train(data, train_data, batch_size, memory, neighbor_loader, device):
    replay_history(data, train_data, batch_size, memory, neighbor_loader, device)


def run_protocols(args, data, train_data, val_data, test_data,
                  memory, gnn, link_pred, neighbor_loader, assoc, device):
    results = {}

    if args.protocol in {"streaming", "both"}:
        # Clean reconstruction: train history -> validation (updates) -> test.
        reset_and_replay_train(
            data, train_data, args.batch_size, memory, neighbor_loader, device
        )
        val_metrics = evaluate(
            data, val_data, args.batch_size, memory, gnn, link_pred,
            neighbor_loader, assoc, device, update_state=True
        )
        test_metrics = evaluate(
            data, test_data, args.batch_size, memory, gnn, link_pred,
            neighbor_loader, assoc, device, update_state=True
        )
        results["streaming"] = {
            "val": val_metrics,
            "test": test_metrics,
            "description": "train history -> validation updates -> test",
        }

    if args.protocol in {"train_only_test", "both"}:
        # Leakage-conservative comparison: no validation-period memory/context.
        reset_and_replay_train(
            data, train_data, args.batch_size, memory, neighbor_loader, device
        )
        test_metrics = evaluate(
            data, test_data, args.batch_size, memory, gnn, link_pred,
            neighbor_loader, assoc, device, update_state=True
        )
        results["train_only_test"] = {
            "test": test_metrics,
            "description": "train history only -> test; validation history excluded",
        }

    return results


def flatten_results(meta, training_history, protocol_results):
    rows = []
    final_train = training_history[-1]

    for protocol, block in protocol_results.items():
        if "val" in block:
            rows.append({
                **meta,
                "protocol": protocol,
                "split": "val",
                **block["val"],
                "final_train_optimization_loss_sum": final_train["optimization_loss_sum"],
                "final_train_mean_bce": final_train["mean_bce"],
            })
        rows.append({
            **meta,
            "protocol": protocol,
            "split": "test",
            **block["test"],
            "final_train_optimization_loss_sum": final_train["optimization_loss_sum"],
            "final_train_mean_bce": final_train["mean_bce"],
        })
    return rows


def run_experiment(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[device] {device}")

    data, num_nodes, stats = load_temporal_data(
        args.dataset, args.data_dir, args.variant
    )

    n = len(data.src)
    train_cut = int(0.70 * n)
    val_cut = int(0.85 * n)

    train_data = data[:train_cut]
    val_data = data[train_cut:val_cut]
    test_data = data[val_cut:]

    print(
        f"[data] {args.dataset}: nodes={stats['num_nodes']}, edges={stats['num_edges']}, "
        f"rating+={stats['positive_rating_pct']:.3f}%, "
        f"rating-={stats['negative_rating_pct']:.3f}%"
    )
    print(
        f"[split] train={train_data.num_events}, val={val_data.num_events}, "
        f"test={test_data.num_events}"
    )
    print(f"[task] temporal edge-existence prediction; signed rating is context")
    print(f"[variant] {args.variant} | [seed] {args.seed} | [protocol] {args.protocol}")

    raw_msg_dim = int(data.msg.size(-1))
    memory, gnn, link_pred = build_model(
        args.variant,
        num_nodes,
        raw_msg_dim,
        args.memory_dim,
        args.time_dim,
        args.embedding_dim,
        device,
    )

    neighbor_loader = LastNeighborLoader(
        num_nodes, size=args.neighbor_size, device=device
    )
    assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

    optimizer = torch.optim.Adam(
        list(memory.parameters()) + list(gnn.parameters()) + list(link_pred.parameters()),
        lr=args.lr,
    )
    criterion = torch.nn.BCEWithLogitsLoss()

    train_loader = TemporalDataLoader(
        train_data,
        batch_size=args.batch_size,
        neg_sampling_ratio=1.0,
    )

    history = []
    epoch_val_history = []

    # Fixed evaluation seeds are shared across variants/seeds so that
    # validation/test negative samples are directly comparable.
    val_eval_seed = 777001
    test_eval_seed = 777002

    best_val_auc = -float("inf")
    best_epoch = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        loss_info = train_epoch(
            data, train_data, train_loader, memory, gnn, link_pred,
            neighbor_loader, optimizer, criterion, assoc, device
        )
        history.append(loss_info)

        # Evaluate on a FIXED validation-negative set. RNG state is restored
        # after evaluation, so validation does not alter later training randomness.
        val_metrics = evaluate_fixed_negatives(
            data, val_data, args.batch_size, memory, gnn, link_pred,
            neighbor_loader, assoc, device,
            eval_seed=val_eval_seed,
            update_state=True
        )
        epoch_val_history.append(val_metrics)

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_epoch = epoch
            # Snapshot the COMPLETE streaming state after validation.
            # Deep-copying the objects together preserves TGN message stores,
            # memory buffers, neighbor-loader buffers, and shared module refs.
            best_bundle = copy.deepcopy(
                (memory, gnn, link_pred, neighbor_loader)
            )
            best_val_metrics = copy.deepcopy(val_metrics)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Original summed BCE={loss_info['optimization_loss_sum']:.4f} | "
            f"Mean BCE={loss_info['mean_bce']:.4f} | "
            f"Val AUC={val_metrics['auc']:.4f} | "
            f"Val AP={val_metrics['ap']:.4f} | "
            f"Best epoch={best_epoch:02d}"
        )

    # Restore the EXACT complete state captured immediately after the
    # best epoch's validation pass. This avoids reconstructing TGN memory from
    # final weights, which is not equivalent because TGN memory/message stores
    # depend on the historical parameter/state trajectory.
    memory, gnn, link_pred, neighbor_loader = best_bundle
    selected_val_metrics = best_val_metrics

    # Continue streaming directly from that best-validation state into test.
    # Test negatives are fixed and shared across all variants/seeds.
    selected_test_metrics = evaluate_fixed_negatives(
        data, test_data, args.batch_size, memory, gnn, link_pred,
        neighbor_loader, assoc, device,
        eval_seed=test_eval_seed,
        update_state=True
    )

    protocol_results = {
        "best_val_streaming": {
            "val": selected_val_metrics,
            "test": selected_test_metrics,
            "description": (
                "best validation-AUC epoch; exact post-validation TGN/neighbor state "
                "snapshot -> test; fixed evaluation negatives"
            ),
        }
    }

    meta = {
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "neighbor_size": args.neighbor_size,
        "lr": args.lr,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "val_eval_seed": val_eval_seed,
        "test_eval_seed": test_eval_seed,
    }

    rows = flatten_results(meta, history, protocol_results)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{args.dataset}__{args.variant}__seed{args.seed}"
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    payload = {
        "meta": meta,
        "dataset_stats": stats,
        "task_definition": {
            "positive_label": "observed temporal interaction",
            "negative_label": "sampled non-edge from TemporalDataLoader",
            "signed_rating_role": "edge/context feature, not fraud label",
        },
        "training_history": history,
        "epoch_validation_history": epoch_val_history,
        "selected_checkpoint": {
            "best_epoch": best_epoch,
            "best_val_auc": best_val_auc,
            "selection_metric": "validation AUC",
            "fixed_validation_negative_seed": val_eval_seed,
            "fixed_test_negative_seed": test_eval_seed,
            "gnn_time_delta_definition": "last_update[source] - historical_edge_time (non-negative recency)"
        },
        "protocol_results": protocol_results,
    }
    json_path.write_text(json.dumps(payload, indent=2))

    print("\n=== RESULTS ===")
    for protocol, block in protocol_results.items():
        if "val" in block:
            v = block["val"]
            print(f"{protocol:16s} VAL  AUC={v['auc']:.4f} AP={v['ap']:.4f}")
        t = block["test"]
        print(
            f"{protocol:16s} TEST AUC={t['auc']:.4f} AP={t['ap']:.4f} "
            f"Macro-F1={t['macro_f1']:.4f}"
        )
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["bitcoinotc", "bitcoinalpha"], default="bitcoinotc")
    p.add_argument(
        "--variant",
        choices=["full", "no_sign", "no_gnn_time", "no_transformer", "vanilla_tgn"],
        default="full",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--neighbor-size", type=int, default=10)
    p.add_argument("--memory-dim", type=int, default=100)
    p.add_argument("--time-dim", type=int, default=100)
    p.add_argument("--embedding-dim", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument(
        "--protocol",
        choices=["streaming", "train_only_test", "both"],
        default="streaming",
        help="Retained for CLI compatibility; v3 always reports best-validation streaming evaluation.",
    )
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--output-dir", type=str, default="./revision_results")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
