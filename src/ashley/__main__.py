from pathlib import Path


def main() -> int:
    config = Path("configs/ashley-1.0.yaml")
    print("Ashley-1.0 — project scaffold")
    print("No trained model weights are available yet.")
    print("This repository is not yet a functioning language model.")
    print(f"Configuration: {config if config.exists() else 'run from repository root'}")
    print("Training and local inference come after architecture, data, and hardware planning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
