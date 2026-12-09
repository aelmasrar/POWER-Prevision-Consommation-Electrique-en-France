"""Lance tous les graphiques d'un coup (Spyder : ouvrir ce fichier puis F5).
Les PNG arrivent dans POWER/code/graphiques/figures/."""
import runpy
from pathlib import Path

import matplotlib.pyplot as plt

ICI = Path(__file__).resolve().parent
for script in sorted(ICI.glob("g0*.py")):
    print(f"\n=== {script.name} ===")
    runpy.run_path(str(script), run_name="__main__")
    plt.close("all")
print("\nTerminé.")
