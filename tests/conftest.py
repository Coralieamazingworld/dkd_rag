import os
import sys

# The project keeps its modules flat in scripts/ (no package); make
# them importable for the unit tests.
sys.path.insert(
    0,
    os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "scripts")))
