"""Replace the FP64 stand-in with the actual upstream Triton forward consumer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single"))
from run import main
from consumer import Engine

if __name__ == "__main__":
    main(Path(sys.argv[1]), Engine)
