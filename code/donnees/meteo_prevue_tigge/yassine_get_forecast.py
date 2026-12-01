"""
Météo prévue la veille (ECMWF, archive TIGGE) : part de yassine.
Voir LISEZMOI.md dans ce dossier pour l'installation et la commande.

    python code/donnees/meteo_prevue_tigge/yassine_get_forecast.py
"""
from tigge_commun import lancer

if __name__ == "__main__":
    lancer("yassine")
