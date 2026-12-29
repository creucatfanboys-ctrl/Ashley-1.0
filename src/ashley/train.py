import argparse
import os
from pathlib import Path

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from ashley.model import AshleyLM


def load_tokens(path: str) -> torch.Tensor:
    data = Path(path).read_bytes()
    if len(data) < 2:
        raise ValueError("Training text must contain at least two bytes.")
    return torch.tensor(list(data), dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train-dev.yaml")
    parser.add_argument("--data", required=True, help="UTF-8 text file used as training data")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rank = torch.distributed.get_rank() if distributed else 0
    torch.manual_seed(1234 + rank)
    tokens = load_tokens(args.data)
    m = cfg["model"]
    t = cfg["training"]
    model = AshleyLM(**m).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t["learning_rate"]))
    batch_size, seq_len = int(t["batch_size"]), int(m["max_seq_len"])
    steps = int(t["steps"])
    output_dir = Path(t["output_dir"])

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training {sum(p.numel() for p in model.parameters()):,} parameters on {device}")
        print("WARNING: this development model is not the 251B Ashley target.")

    model.train()
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(tokens) - seq_len - 1, (batch_size,))
        x = torch.stack([tokens[s:s + seq_len] for s in starts]).to(device)
        y = torch.stack([tokens[s + 1:s + seq_len + 1] for s in starts]).to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if rank == 0 and (step % int(t["log_every"]) == 0 or step == 1):
            print(f"step={step}/{steps} loss={loss.item():.4f}")
        if rank == 0 and step % int(t["save_every"]) == 0:
            raw_model = model.module if isinstance(model, DDP) else model
            torch.save({"step": step, "model": raw_model.state_dict()}, output_dir / f"step-{step}.pt")

    if rank == 0:
        raw_model = model.module if isinstance(model, DDP) else model
        torch.save({"step": steps, "model": raw_model.state_dict()}, output_dir / "final.pt")
        print(f"Development checkpoint saved to {output_dir / 'final.pt'}")
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
