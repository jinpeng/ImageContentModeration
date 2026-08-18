"""薄包装：入口调用 scripts/prepare_nemotron.py。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_nemotron import main

if __name__ == "__main__":
    main()
