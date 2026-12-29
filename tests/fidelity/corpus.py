"""Build raw text from the pinned repository snapshot, with no chat template."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sessions"))
from run import STAGES, packet

if __name__ == "__main__":
    sys.stdout.buffer.write("\n".join(packet(stage[1]) for stage in STAGES).encode("utf-8"))
