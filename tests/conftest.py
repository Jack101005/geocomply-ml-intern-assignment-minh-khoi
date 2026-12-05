import os
import sys

# Make "from features import ..." work when pytest runs from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
