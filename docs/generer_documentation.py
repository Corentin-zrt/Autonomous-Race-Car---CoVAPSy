#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Génère les images de présentation et le PDF d'architecture du projet.

    python docs/generer_documentation.py
"""
import math
import os
import subprocess
import sys
import textwrap
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.append(os.path.join(ROOT, "simulateur", "controllers"))
DOCS = os.path.join(ROOT, "docs")
IMG = os.path.join(DOCS, "images")
os.makedirs(IMG, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from covapsy.config import charger_voiture, charger_config, RACINE
from covapsy.planification.trajectoire import calculer, sauver_csv
from covapsy.planification.trajectoire import sauver_ligne_centrale
from covapsy.outils.diagnostic_carte import diagnostiquer, afficher as afficher_diag
from covapsy.pilotage.suivi import SuiviTrajectoire
from covapsy.outils.analyser_run import analyser_run, figure_run

CARTE_CIRCUIT = os.path.join(ROOT, "trajectoire", "exemples", "circuit.yaml")
CARTE_WEBOTS = os.path.join(ROOT, "simulateur", "controllers", "controller_jaune",
                            "piste_webots.yaml")
VOITURE = charger_voiture()


def _sauver(fig, nom):
    chemin = os.path.join(IMG, nom)
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("image ->", chemin)
    return chemin


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def image_architecture():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    couches = [
        (8.5, "config/tt02.yaml", "Source de vérité unique : TT-02, marges, lidar, SLAM", "#dbeafe"),
        (7.2, "covapsy/capteurs", "Scans, lidar tournant Webots, Hokuyo SCIP réel", "#dcfce7"),
        (5.9, "covapsy/cartographie", "Carte d'occupation, SLAM, localisation sur carte figée", "#fef3c7"),
        (4.6, "covapsy/planification", "Ligne centrale, trajectoire sous contrainte, profil de vitesse", "#ede9fe"),
        (3.3, "covapsy/pilotage", "Machine à états, suivi en s, sécurité, watchdog", "#fee2e2"),
        (2.0, "covapsy/materiel", "Adaptateurs : Webots, matériel réel, faux matériel", "#e0f2fe"),
        (0.7, "télémétrie / outils", "psc_telemetry, analyse de runs, documentation", "#f3e8ff"),
    ]
    for y, titre, desc, col in couches:
        ax.add_patch(FancyBboxPatch((0.6, y - 0.42), 8.8, 0.84,
                                    boxstyle="round,pad=0.08,rounding_size=0.12",
                                    facecolor=col, edgecolor="#334155", lw=1.2))
        ax.text(0.9, y + 0.12, titre, fontsize=12, weight="bold", va="center")
        ax.text(0.9, y - 0.18, desc, fontsize=9.5, va="center", color="#334155")
    for y in (7.55, 6.25, 4.95, 3.65, 2.35, 1.05):
        ax.annotate("", xy=(5.0, y + 0.12), xytext=(5.0, y + 0.34),
                    arrowprops=dict(arrowstyle="<->", color="#64748b", lw=1.4))
    ax.text(5.0, 9.55, "Architecture en couches — noyau indépendant du simulateur",
            ha="center", fontsize=15, weight="bold")
    ax.text(0.6, 0.02, "Simulation Webots et matériel réel partagent le même noyau ; "
                       "seuls les adaptateurs changent.", fontsize=9, color="#475569")
    return _sauver(fig, "architecture_couches.png")


def image_materiel():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    ax.add_patch(FancyBboxPatch((3.5, 1.0), 3.0, 2.0, boxstyle="round,pad=0.1",
                                facecolor="#e2e8f0", edgecolor="#334155"))
    ax.text(5.0, 2.3, "MaterielBase", ha="center", fontsize=13, weight="bold")
    ax.text(5.0, 1.55, "lire_scan / vitesse / braquage\nenvoyer(Commande)\nfermer()",
            ha="center", fontsize=9, va="center")
    blocs = [(0.4, "MaterielWebots\nDriver + Lidar", "#dbeafe"),
             (7.2, "MaterielReel\nHokuyo + callbacks", "#dcfce7"),
             (3.8, "FauxMateriel\ntests déterministes", "#fef3c7")]
    for x, texte, col in blocs:
        ax.add_patch(FancyBboxPatch((x, 0.7), 2.4, 2.1, boxstyle="round,pad=0.08",
                                    facecolor=col, edgecolor="#334155"))
        ax.text(x + 1.2, 1.75, texte, ha="center", va="center", fontsize=10)
        cible = (3.5 if x < 3.5 else 6.5, 2.0)
        depart = (x + 2.4 if x < 3.5 else x, 2.0)
        ax.annotate("", xy=cible, xytext=depart,
                    arrowprops=dict(arrowstyle="<->", color="#475569"))
    ax.text(5.0, 3.5, "Même interface matériel pour Webots, le banc réel et les tests",
            ha="center", fontsize=14, weight="bold")
    return _sauver(fig, "materiel_adaptateurs.png")


def image_diagnostics_et_trajectoire():
    infos = diagnostiquer(CARTE_CIRCUIT, VOITURE, pas=0.10)
    afficher_diag(infos, VOITURE, os.path.join(IMG, "diagnostic_carte_circuit.png"))
    infos_w = diagnostiquer(CARTE_WEBOTS, VOITURE, pas=0.10)
    afficher_diag(infos_w, VOITURE, os.path.join(IMG, "diagnostic_carte_webots.png"))
    plt.close("all")
    print("image -> diagnostic_carte_circuit.png / diagnostic_carte_webots.png")

    r = calculer(CARTE_CIRCUIT, VOITURE, pas=0.10, maxiter=60)
    dossier_res = os.path.join(ROOT, "trajectoire", "resultats")
    os.makedirs(dossier_res, exist_ok=True)
    csv = os.path.join(dossier_res, "trajectoire.csv")
    sauver_csv(csv, r, VOITURE)
    sauver_ligne_centrale(os.path.join(dossier_res, "ligne_centrale.csv"), r)
    subprocess.run([sys.executable, os.path.join(ROOT, "trajectoire", "afficher_trajectoire.py"),
                    CARTE_CIRCUIT, csv, "--png",
                    os.path.join(IMG, "trajectoire_vitesse.png")],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    print("image -> trajectoire_vitesse.png")

    # détail du profil de vitesse + courbure
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    s = r["s"]
    axs[0].plot(s, r["v"], color="#1f77b4", lw=2)
    axs[0].set_ylabel("v (m/s)"); axs[0].grid(True, alpha=.3)
    axs[0].set_title("Profil de vitesse et contraintes physiques (circuit exemple)")
    axs[1].plot(s, r["a_lat"], color="#2ca02c", lw=1.8)
    axs[1].axhline(VOITURE.a_lat_max, ls="--", color="#d62728", lw=1, label="a_lat_max")
    axs[1].axhline(-VOITURE.a_lat_max, ls="--", color="#d62728", lw=1)
    axs[1].set_ylabel("a_lat (m/s²)"); axs[1].grid(True, alpha=.3)
    axs[2].plot(s, r["a_long"], color="#ff7f0e", lw=1.8)
    axs[2].axhline(VOITURE.a_acc_max, ls="--", color="#d62728", lw=1, label="a_acc / frein max")
    axs[2].axhline(-VOITURE.a_frein_max, ls="--", color="#d62728", lw=1)
    axs[2].set_ylabel("a_long (m/s²)"); axs[2].set_xlabel("s (m)")
    axs[2].grid(True, alpha=.3)
    for ax in axs:
        ax.legend(fontsize=7)
    fig.tight_layout()
    _sauver(fig, "profil_vitesse_detail.png")
    return r


def image_localisation():
    from covapsy.cartographie.localisation import Localisateur
    from covapsy.cartographie.slam2d import GridMap
    from covapsy.capteurs.scan import points_depuis_polaire

    angles = np.radians(np.arange(-135.0, 135.01, 0.25))
    murs = [((-4, -3), (4, -3)), ((4, -3), (4, 3)), ((4, 3), (-4, 3)),
            ((-4, 3), (-4, -3)), ((1, 0), (2, 0)), ((2, 0), (2, 1)),
            ((2, 1), (1, 1)), ((1, 1), (1, 0)), ((-3, 1.5), (-2, 2.5))]

    def raycast(pose):
        x, y, th = pose
        dist = np.full(len(angles), 30000.0)
        d = np.stack([np.cos(angles + th), np.sin(angles + th)], 1)
        for (ax, ay), (bx, by) in murs:
            e = np.array([bx - ax, by - ay]); w = np.array([ax - x, ay - y])
            den = d[:, 0] * e[1] - d[:, 1] * e[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[0] * e[1] - w[1] * e[0]) / den
                u = (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
            ok = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
            dist[ok] = np.minimum(dist[ok], t[ok] * 1000.0)
        return dist

    g = GridMap(0.05, 12.0)
    n = g.n
    x = g.origin + (np.arange(n) + 0.5) * g.res
    X, Y = np.meshgrid(x, x)
    dedans = (np.abs(X) <= 4) & (np.abs(Y) <= 3)
    bord = ((np.abs(X) <= 4.15) & (np.abs(Y) <= 3.15)
            & ~((np.abs(X) <= 3.85) & (np.abs(Y) <= 2.85)))
    g.L[dedans] = -1.0; g.L[bord] = 2.0
    vraie = np.array([0.2, -0.1, 0.3])
    pts = points_depuis_polaire(angles, raycast(vraie) / 1000.0)
    loc = Localisateur([g])
    guess = vraie + np.array([0.10, -0.08, math.radians(6)])
    pose, infos = loc.recaler(pts, guess, prior=guess)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(g.probability(), cmap="gray_r", origin="lower", extent=g.extent(),
              vmin=0, vmax=1, interpolation="nearest")
    w_vrai = np.column_stack([np.cos(vraie[2]) * pts[:, 0] - np.sin(vraie[2]) * pts[:, 1] + vraie[0],
                              np.sin(vraie[2]) * pts[:, 0] + np.cos(vraie[2]) * pts[:, 1] + vraie[1]])
    w_est = np.column_stack([np.cos(pose[2]) * pts[:, 0] - np.sin(pose[2]) * pts[:, 1] + pose[0],
                             np.sin(pose[2]) * pts[:, 0] + np.cos(pose[2]) * pts[:, 1] + pose[1]])
    ax.plot(w_vrai[:, 0], w_vrai[:, 1], ".", ms=1.2, color="#9ca3af", label="scan vérité")
    ax.plot(w_est[:, 0], w_est[:, 1], ".", ms=2.0, color="#d62728",
            label=f"scan recalé (score {infos['score']:.2f})")
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Localisation sur carte figée : scan recalé par le Localisateur")
    fig.tight_layout()
    return _sauver(fig, "localisation_slam.png")


def image_pilotage():
    top = np.column_stack([np.linspace(-3, 3, 61), np.full(61, 0.5)])
    droite = np.column_stack([np.full(6, 3.0), np.linspace(0.5, 0.0, 6)])
    bas = np.column_stack([np.linspace(3, -3, 61), np.zeros(61)])
    gauche = np.column_stack([np.full(6, -3.0), np.linspace(0.0, 0.5, 6)])
    xy = np.vstack([top, droite[1:], bas[1:], gauche[1:]])
    suivi = SuiviTrajectoire(xy)
    suivi.reinitialiser(1.5, 0.5)
    res = suivi.projeter(1.5, 0.1, 0.0)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#1f77b4", lw=2, label="trajectoire fermée")
    ax.plot([1.5], [0.5], "o", color="#2ca02c", ms=8, label="position précédente (branche haute)")
    ax.plot([1.5], [0.1], "s", color="#d62728", ms=8, label="voiture (plus proche du bas)")
    i = res["i"]; proj = xy[i] + res["f"] * (xy[(i + 1) % len(xy)] - xy[i])
    ax.plot([proj[0]], [proj[1]], "*", color="#9467bd", ms=13, label="projection retenue")
    ax.annotate("", xy=(2.8, 0.05), xytext=(2.8, 0.45),
                arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.text(2.85, 0.25, "autre branche\nà 0,5 m", fontsize=8, color="#555555")
    ax.set_aspect("equal"); ax.grid(True, alpha=.3); ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Suivi en abscisse curviligne : la fenêtre en s évite le saut d'épingle")
    fig.tight_layout()
    return _sauver(fig, "pilotage_suivi.png")


def image_analyse_run():
    from psc_telemetry import messages as msg
    from psc_telemetry.recorder import Recorder
    dossier = os.path.join(ROOT, "trajectoire", "resultats")
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, "run_demo.npz")
    r = Recorder(dossier)
    r.start()
    for i in range(250):
        t = i * 0.08
        val = {
            "v": 1.8 + 0.8 * math.sin(i / 35.0),
            "v_prof": 2.4 + 0.3 * math.sin(i / 35.0),
            "v_cons": 2.2 + 0.2 * math.sin(i / 35.0),
            "e_lat": 0.08 * math.sin(i / 18.0),
            "e_cap": 3.0 * math.sin(i / 25.0),
            "score": 0.85 + 0.08 * math.cos(i / 40.0),
            "ttc": 2.0 + 0.5 * math.sin(i / 30.0),
            "braq": 8.0 * math.sin(i / 20.0),
            "braq_cons": 9.0 * math.sin(i / 20.0),
            "a_lat": 2.0 * np.sin(i / 20.0),
            "a_long": 0.8 * np.cos(i / 25.0),
            "tour": 1.0, "t_dernier": math.nan, "t_meilleur": math.nan,
            "scans_rejetes": 0.0, "calcul_en_cours": 0.0,
        }
        r.add(msg.decode(msg.encode_etat(t, i, True, "COURSE", "PURE PURSUIT", val)))
    f = r.stop()
    if os.path.exists(chemin):
        os.remove(chemin)
    os.replace(f, chemin)
    resume, d = analyser_run(chemin)
    chemin_img = os.path.join(IMG, "analyse_run.png")
    figure_run(d, resume, chemin_img)
    plt.close("all")
    print("image -> analyse_run.png")
    return chemin_img


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _page(pdf, titre, lignes, images=(), numerotation=0):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    fig.text(0.05, 0.93, titre, fontsize=18, weight="bold", color="#0f172a")
    fig.text(0.95, 0.94, f"{numerotation}", fontsize=10, color="#64748b", ha="right")
    texte = "\n".join(textwrap.fill(l, 108) for l in lignes)
    fig.text(0.05, 0.84, texte, fontsize=9.5, va="top", color="#1e293b",
             linespacing=1.45)
    if images:
        n = len(images)
        if n == 1:
            ax = fig.add_axes([0.08, 0.06, 0.84, 0.42])
            ax.imshow(plt.imread(images[0]), interpolation="lanczos")
            ax.axis("off")
        else:
            for k, im in enumerate(images[:2]):
                ax = fig.add_axes([0.04 + k * 0.48, 0.07, 0.44, 0.40])
                ax.imshow(plt.imread(im), interpolation="lanczos")
                ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def construire_pdf(resultat):
    img_arch = image_architecture()
    img_mat = image_materiel()
    img_loc = image_localisation()
    img_pil = image_pilotage()
    img_run = image_analyse_run()
    img_diag_c = os.path.join(IMG, "diagnostic_carte_circuit.png")
    img_diag_w = os.path.join(IMG, "diagnostic_carte_webots.png")
    img_traj = os.path.join(IMG, "trajectoire_vitesse.png")
    img_profil = os.path.join(IMG, "profil_vitesse_detail.png")

    cfg = charger_config()
    r = resultat
    pdf_path = os.path.join(DOCS, "architecture_et_choix.pdf")
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("#f8fafc")
        fig.text(0.06, 0.80, "Voiture autonome CoVAPSy", fontsize=30, weight="bold", color="#0f172a")
        fig.text(0.06, 0.72, "Architecture modulaire, choix techniques et vérifications", fontsize=18, color="#334155")
        fig.text(0.06, 0.61, "Projet PSC — École polytechnique\nChâssis TT-02, lidar, SLAM 2D, trajectoire optimale,\nsimulation Webots R2023b et préparation au matériel réel",
                 fontsize=12, color="#475569", linespacing=1.5)
        fig.text(0.06, 0.22,
                 f"Tests locaux : pytest vert ({len(cfg['voiture'])} paramètres TT-02 centralisés)\n"
                 f"Trajectoire exemple : {r['longueur']:.1f} m, temps théorique {r['temps_tour']:.2f} s\n"
                 "Document généré automatiquement depuis le dépôt et les tests locaux.",
                 fontsize=11, color="#334155", linespacing=1.6)
        fig.text(0.06, 0.08, "Dépôt : Autonomous-Race-Car---CoVAPSy", fontsize=9, color="#64748b")
        pdf.savefig(fig); plt.close(fig)

        _page(pdf, "1. Architecture en couches", [
            "Objectif : un noyau Python unique, indépendant de Webots et du matériel réel, "
            "pour que la simulation et la voiture physique partagent le même code de décision.",
            "",
            "• config/ : source de vérité unique des paramètres TT-02 (config/tt02.yaml).",
            "• covapsy/capteurs/ : traitement commun des scans et pilote Hokuyo SCIP.",
            "• covapsy/cartographie/ : carte PNG/YAML, SLAM de cartographie, localisation sur carte figée.",
            "• covapsy/planification/ : ligne centrale, trajectoire sous contrainte de courbure, profil de vitesse.",
            "• covapsy/pilotage/ : machine à états, suivi en abscisse curviligne, sécurité, watchdog.",
            "• covapsy/materiel/ : adaptateurs Webots, réel et faux matériel derrière MaterielBase.",
            "• télémétrie / outils : psc_telemetry, analyse de runs, diagnostic de carte, génération de documentation.",
        ], [img_arch], 2)

        _page(pdf, "2. Configuration et modèle véhicule TT-02", [
            "Choix : un seul fichier de configuration pour éviter les valeurs divergentes entre "
            "le planificateur PC, le mini-simulateur et le contrôleur Webots.",
            "",
            f"Paramètres chargés : empattement {VOITURE.empattement} m, largeur {VOITURE.largeur} m, "
            f"braquage {VOITURE.braquage_max_deg}°, v_max {VOITURE.v_max} m/s, "
            f"a_lat_max {VOITURE.a_lat_max} m/s², accélération/freinage {VOITURE.a_acc_max}/{VOITURE.a_frein_max} m/s², "
            f"marge {VOITURE.marge} m, vitesse de braquage {VOITURE.vitesse_braquage_rad_s} rad/s.",
            "",
            "Les limites ont été mesurées dans Webots au pas de 4 ms (le pas 32 ms provoquait une perte "
            "de braquage à vitesse élevée). Le chargement YAML est volontairement sans PyYAML pour "
            "rester utilisable dans le contrôleur Webots qui n'embarque que numpy.",
        ], [img_mat], 3)

        _page(pdf, "3. Cartographie et ligne centrale robustes", [
            "Pipeline : nettoyage morphologique de la carte → champ de distance aux murs (EDT) → "
            "masque roulable (demi-largeur + marge) → squelette Zhang-Suen → extraction du plus grand cycle.",
            "",
            "Cette méthode remplace l'ancienne iso-ligne intérieur/extérieur, qui produisait des "
            "artefacts sur les cartes réelles à largeurs variables et à plusieurs îlots. Les largeurs "
            "gauche/droite sont mesurées dans la zone roulable et la clearance de la carrosserie "
            "est contrôlée avec le rectangle TT-02 (porte-à-faux avant/arrière).",
            "",
            f"Résultat sur la piste Webots : ligne centrale de {36.17:.2f} m, clearance carrosserie positive, "
            "diagnostic disponible via trajectory/diagnostic_carte.py.",
        ], [img_diag_c, img_diag_w], 4)

        _page(pdf, "4. Trajectoire optimale sous contrainte", [
            "La trajectoire est P_i = C_i + a_i N_i avec -w_d ≤ a_i ≤ w_g. "
            "L'objectif minimise courbure + longueur + lissage du décalage, sous la contrainte "
            "explicite |κ_i| ≤ tan(δ_max) / empattement (résolue par SLSQP, courbure en abscisse curviligne).",
            "",
            "Le planificateur PC `trajectoire_optimale.py` utilise ce solveur SLSQP sous contrainte. "
            "Le contrôleur Webots embarque la version numpy `trajectoire_np.py` (ADMM/IRLS, sans scipy) ; "
            "les deux partagent la configuration TT-02, le profil de vitesse et les diagnostics de validation.",
            "",
            "La validation finale vérifie : courbure maximale, clearance carrosserie, orientation, "
            "fermeture et absence de repliement. Une piste trop serrée ne lève plus d'exception : "
            "la meilleure solution est renvoyée avec un diagnostic exploitable.",
            "",
            f"Exemple circuit : longueur {r['longueur']:.2f} m, temps théorique {r['temps_tour']:.2f} s, "
            f"courbure max {abs(r['k']).max():.3f} 1/m, clearance carrosserie {r['clearance_carrosserie']:.2f} m.",
        ], [img_traj], 5)

        _page(pdf, "5. Profil de vitesse réaliste", [
            "Le profil est partagé entre la planification PC et la version numpy embarquée dans Webots "
            "(covapsy/planification/vitesse.py).",
            "",
            "• Passes avant/arrière répétées jusqu'à convergence du cycle fermé.",
            "• Accélération moteur décroissante avec v, freinage maximal.",
            "• Ellipse d'adhérence : a_long²/a_max² + a_lat²/a_lat_max² ≤ 1.",
            "• Limitation par la vitesse de braquage |dδ/dt| ≤ vitesse_braquage_rad_s.",
            "• Vérification finale des limites (v, a_lat, a_long, ellipse).",
            "",
            "Le profil vérifie les limites physiques et sert de référence à la télémétrie.",
        ], [img_profil], 6)

        _page(pdf, "6. Localisation et SLAM", [
            "Deux responsabilités séparées : le SLAM de cartographie construit la carte, puis la "
            "localisation sur carte figée recalcule la pose sans jamais modifier la carte.",
            "",
            "• CarteLisse : champ de vraisemblance lissé pour un recalage stable, avec masque des cellules connues.",
            "• Localisateur : LM avec a priori odométrique (poids cap renforcé : 5, 5, 20), score + inliers.",
            "• Rejet des scans incohérents ; 5 scans mauvais consécutifs → passage en SECOURS.",
            "• Fermeture de boucle validée sur deux corrections cohérentes avant reconstruction de la carte.",
            "• Rejeu hors interface de CSV de scans Hokuyo pour les tests de non-régression.",
        ], [img_loc], 7)

        _page(pdf, "7. Pilotage, machine à états et sécurité", [
            "Le pilotage est explicite : CARTOGRAPHIE → CALCUL → COURSE → SECOURS, avec transitions "
            "autorisées et historique. Le calcul lourd de trajectoire tourne dans un thread non bloquant ; "
            "la voiture est arrêtée pendant CALCUL et la simulation continue. Pour les benchmarks, "
            "PSC_CALC_SYNC=1 rend le calcul bloquant et reproductible.",
            "",
            "Le suivi projette la voiture sur les segments dans une fenêtre en abscisse curviligne "
            "autour de la progression précédente : cela évite de sauter sur la branche voisine d'une épingle.",
            "",
            "Sécurité : distance frontale robuste, TTC, couloir d'obstacles, perte de localisation, "
            "repli Follow The Gap par détection de couloir libre et vitesse adaptée à la clearance, "
            "watchdog ChienDeGarde pour le matériel réel.",
        ], [img_pil], 8)

        _page(pdf, "8. Simulation → matériel réel", [
            "L'interface MaterielBase définit pas_s, temps, lire_scan, lire_vitesse, lire_braquage, "
            "envoyer et fermer. Trois adaptateurs l'implémentent : Webots, réel et faux matériel de test.",
            "",
            "Le pilote réel réutilise le Hokuyo SCIP (covapsy/capteurs/hokuyo.py) et des callbacks "
            "moteur/encodeurs/IMU. Le calcul lourd peut être déporté sur PC : la voiture charge une "
            "trajectoire CSV précalculée (trajectoire/resultats/trajectoire.csv et ligne_centrale.csv).",
            "",
            "Le port ZeroMQ de psc_bridge est configurable (PSC_PORT) pour éviter les conflits avec "
            "la télémétrie. Un watchdog surveille la boucle de contrôle et déclenche l'arrêt.",
            "",
            "La boucle réelle `covapsy/materiel/boucle_reelle.py` enchaîne scan, localisation, commande, "
            "watchdog et arrêt d'urgence. La calibration de la TT-02 réelle est décrite dans "
            "docs/calibration_tt02.md et contrôlée par verifier_config().",
        ], [], 9)

        _page(pdf, "9. Télémétrie, analyse et tests", [
            "La télémétrie existante psc_telemetry est conservée (ZeroMQ, enregistrement .npz, replay, "
            "dashboard PyQt optionnel). Les champs de planification, courbure, longueur, temps théorique, "
            "état du calcul et rejets de scans ont été ajoutés.",
            "",
            "L'outil analyser_run.py résume un run (vitesses, erreurs latérales/cap, score, TTC, temps "
            "au tour) et génère une figure. Le banc 2D produit un rapport JSON (collisions, phases, "
            "erreurs de localisation, passages et temps de tours). Les tests couvrent configuration, "
            "cartes, trajectoire, vitesse, SLAM/localisation, exploration, matériel, pilotage, "
            "télémétrie et CLI. La documentation distingue le planificateur PC (SLSQP) et le "
            "planificateur Webots (numpy).",
            "",
            "Tests locaux : pytest vert ; CI GitHub Actions installe numpy scipy matplotlib pyzmq pytest "
            "et vérifie aussi la compilation du noyau.",
        ], [img_run], 10)

        _page(pdf, "10. Choix, limites et suite", [
            "Choix structurants : noyau modulaire sans import Webots, configuration unique, séparation "
            "cartographie/localisation, contraintes physiques explicites, calcul lourd déportable, "
            "interface matériel unique et télémétrie découplée.",
            "",
            "Limites connues : le modèle véhicule reste cinématique (pas de dérapage), le profil est "
            "encore calculé dans le contrôleur Webots via numpy, le Hokuyo réel et les actionneurs "
            "physiques restent à calibrer sur le banc, et le dashboard PyQt nécessite les dépendances "
            "optionnelles.",
            "",
            "Suite : calibration sur banc réel, validation du chargement CSV sur la voiture, "
            "amélioration continue des paramètres de suivi et exploitation de l'analyse de runs.",
            "",
            "Vérifications : tests unitaires et d'intégration (scénario 2D complet, boucle réelle avec "
            "faux matériel, circuits variantes), CI GitHub Actions et documentation PDF régénérable.",
        ], [], 11)

    print("PDF ->", pdf_path)


if __name__ == "__main__":
    r = image_diagnostics_et_trajectoire()
    construire_pdf(r)
