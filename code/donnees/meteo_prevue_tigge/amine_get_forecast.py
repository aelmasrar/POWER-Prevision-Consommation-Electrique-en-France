"""
Météo prévue la veille (ECMWF, archive TIGGE) : part de amine.
Voir LISEZMOI.md dans ce dossier pour l'installation et la commande.

    python code/donnees/meteo_prevue_tigge/amine_get_forecast.py
"""
from tigge_commun import lancer

if __name__ == "__main__":
    lancer("amine")
