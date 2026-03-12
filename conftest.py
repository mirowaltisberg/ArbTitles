import sys
from pathlib import Path

# Python 3.14 skips hidden .pth files (those starting with underscore),
# so hatchling's editable install via _arbtitles.pth is ignored.
# This conftest adds src/ to sys.path so pytest can find the package.
sys.path.insert(0, str(Path(__file__).parent / "src"))
