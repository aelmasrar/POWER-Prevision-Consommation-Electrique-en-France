"""Lance tous les graphiques d'un coup (Spyder : ouvrir ce fichier puis F5).
Les PNG arrivent dans POWER/code/graphiques/figures/."""
import runpy
from pathlib import Path

import matplotlib.pyplot as plt

ICI = Path(__file__).resolve().parent
for script in sorted(ICI.glob("g0*.py")):
    print(f"\n=== {script.name} ===")
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:                     # figure sur 2025 bloquée avant le test final
        print(e)
    plt.close("all")
print("\nTerminé.")
