"""Erreurs de prévision, correction par créneau et intervalles de Pearson."""
import numpy as np
import pandas as pd


RETARDS = (48, 72, 168)


def preparer_residus(reel, previsions, source_meteo, fin_calage, par_creneau=False):
    """Construit les couples sur une grille UTC. Le biais est appris avant le pli."""
    previsions = previsions[~previsions.index.duplicated(keep="last")].sort_index().tz_convert("UTC")
    erreur = reel.reindex(previsions.index) - previsions
    meteo_ok = source_meteo.reindex(erreur.index).isin(["TIGGE", "Open-Meteo"])
    erreur = erreur.where((erreur.index.year < 2022) | meteo_ok).asfreq("h")
    biais = pd.Series(0., index=erreur.index)
    if par_creneau:
        paris = erreur.index.tz_convert("Europe/Paris")
        creneau = pd.Series(paris.dayofweek * 24 + paris.hour, index=erreur.index)
        passe = erreur.loc[erreur.index < fin_calage].dropna()
        if passe.empty:
            raise ValueError("Aucune erreur historique pour estimer le biais.")
        moyennes = passe.groupby(creneau.reindex(passe.index)).mean()
        biais = creneau.map(moyennes).fillna(passe.mean())
    u = erreur - biais
    table = pd.DataFrame({"u": u, "biais": biais})
    emission = u.index.normalize() - pd.Timedelta(hours=12)  # Midi UTC la veille
    for k in RETARDS:
        heure_passee = u.index - pd.Timedelta(hours=k)
        connu = heure_passee + pd.Timedelta(hours=2) <= emission
        if par_creneau:
            # Au passage à 2022, les anciennes simulations utilisaient la météo mesurée.
            connu &= (u.index.year < 2022) | (heure_passee.year >= 2022)
        table[k] = u.shift(k).where(connu)
    return table


def corriger_prevision(table, prevision, fin_calage, degre):
    """Ajoute le biais du créneau, puis l'erreur estimée sur les retards disponibles."""
    delta = table["biais"].reindex(prevision.index).copy()
    if degre == 0:
        return prevision + delta, {}
    if degre not in (1, 2):
        raise ValueError("Le degré du correcteur doit valoir 0, 1 ou 2.")
    passe = table.loc[table.index < fin_calage].dropna()
    if passe.empty:
        raise ValueError("Aucun triplet de retards complet pour ajuster le correcteur.")
    x = passe[list(RETARDS)].to_numpy()
    moyenne, ecart = x.mean(axis=0), x.std(axis=0)
    ecart[ecart == 0] = 1

    def termes(v):
        z = (v - moyenne) / ecart
        colonnes = [np.ones(len(z)), *z.T]
        if degre == 2:
            colonnes.extend([*(z**2).T, z[:, 0]*z[:, 1], z[:, 0]*z[:, 2], z[:, 1]*z[:, 2]])
        return np.column_stack(colonnes)

    coef = np.linalg.lstsq(termes(x), passe["u"].to_numpy(), rcond=None)[0]
    connus = table[list(RETARDS)].reindex(prevision.index).dropna()
    delta.loc[connus.index] += termes(connus.to_numpy()) @ coef
    info = {"n": len(passe), "disponible_pct": 100 * len(connus) / len(prevision),
            "coefficients": coef.tolist()}
    return prevision + delta, info


def pearson_moments(sommes):
    """Calcule Pearson avec les six sommes d'un même ensemble de paires."""
    n, x, y, xx, yy, xy = np.moveaxis(sommes, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vx = np.maximum(xx - x*x/n, 0)
        vy = np.maximum(yy - y*y/n, 0)
        r = (xy - x*y/n) / np.sqrt(vx*vy)
    return np.where((n >= 2) & (vx > 0) & (vy > 0), np.clip(r, -1., 1.), np.nan)


def correlations_annuelles(table, heures_notees, annee, nombre_tests, repetitions=20000):
    """Bootstrap circulaire de blocs de jours UTC sur des paires déjà alignées."""
    debut = pd.Timestamp(f"{annee}-01-01", tz="UTC")
    fin = pd.Timestamp(f"{annee+1}-01-01", tz="UTC")
    grille = pd.date_range(debut, fin, freq="h", inclusive="left")
    an = table.reindex(grille)
    cible = an["u"].where(heures_notees.reindex(grille, fill_value=False)).to_numpy()
    jours = len(grille) // 24
    sommes = []
    for k in RETARDS:
        retard = an[k].to_numpy()
        ok = np.isfinite(cible) & np.isfinite(retard)
        x, y = np.where(ok, cible, 0.), np.where(ok, retard, 0.)
        moments = np.column_stack([ok, x, y, x*x, y*y, x*y])
        sommes.append(moments.reshape(jours, 24, 6).sum(axis=1))
    par_jour = np.stack(sommes, axis=1)
    totaux = par_jour.sum(axis=0)
    r = pearson_moments(totaux)
    resultats = {k: {"paires": int(totaux[i, 0]), "r": float(r[i]) if np.isfinite(r[i]) else None}
                 for i, k in enumerate(RETARDS)}
    queue = .05 / (2 * nombre_tests)
    for longueur in (14, 28):
        rng = np.random.default_rng([42, annee, longueur])
        etendu = np.concatenate([par_jour, par_jour[:longueur]])
        cumul = np.concatenate([np.zeros_like(etendu[:1]), etendu.cumsum(axis=0)])
        blocs = cumul[longueur:longueur+jours] - cumul[:jours]
        nb_blocs, reste = divmod(jours, longueur)
        derniers = cumul[reste:reste+jours] - cumul[:jours]
        tirages = []
        for debut_lot in range(0, repetitions, 500):
            taille = min(500, repetitions - debut_lot)
            indices = rng.integers(jours, size=(taille, nb_blocs))
            echantillon = blocs[indices].sum(axis=1)
            if reste:
                echantillon += derniers[rng.integers(jours, size=taille)]
            tirages.append(pearson_moments(echantillon))
        simulations = np.concatenate(tirages)
        for i, k in enumerate(RETARDS):
            valeurs = simulations[:, i]
            intervalle = None
            if np.isfinite(valeurs).all():
                intervalle = np.quantile(valeurs, [queue, 1-queue]).tolist()
            resultats[k][f"ic_{longueur}j"] = intervalle
    return resultats
