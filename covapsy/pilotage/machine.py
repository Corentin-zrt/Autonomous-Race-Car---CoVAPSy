# -*- coding: utf-8 -*-
"""Machine à états explicite du pilote (cartographie -> calcul -> course)."""

CARTOGRAPHIE = "CARTOGRAPHIE"
CALCUL = "CALCUL"
COURSE = "COURSE"
SECOURS = "SECOURS"
PHASES = (CARTOGRAPHIE, CALCUL, COURSE, SECOURS)

# Transitions autorisées (une phase peut rester elle-même).
TRANSITIONS = {
    CARTOGRAPHIE: {CARTOGRAPHIE, CALCUL},
    CALCUL: {CALCUL, COURSE, CARTOGRAPHIE},
    COURSE: {COURSE, CALCUL, SECOURS, CARTOGRAPHIE},
    SECOURS: {SECOURS, COURSE, CARTOGRAPHIE},
}


class MachineEtats:
    """Machine à états simple, journalisée et testable."""

    def __init__(self, phase=CARTOGRAPHIE, journal=None):
        if phase not in PHASES:
            raise ValueError(f"phase inconnue : {phase}")
        self._phase = phase
        self.journal = journal
        self.historique = [phase]

    @property
    def phase(self):
        return self._phase

    def transition(self, nouvelle, message=""):
        """Passe à `nouvelle` si la transition est autorisée.

        Renvoie True si la phase a changé (ou est restée identique), False si
        la transition est refusée.
        """
        if nouvelle not in PHASES:
            raise ValueError(f"phase inconnue : {nouvelle}")
        if nouvelle not in TRANSITIONS[self._phase]:
            return False
        if nouvelle != self._phase:
            if self.journal is not None:
                self.journal(f"[machine] {self._phase} -> {nouvelle} {message}".strip())
            self._phase = nouvelle
            self.historique.append(nouvelle)
        return True

    def forcer(self, phase):
        """Réinitialisation / chargement d'un état sauvegardé."""
        if phase not in PHASES:
            raise ValueError(f"phase inconnue : {phase}")
        self._phase = phase
        self.historique.append(phase)
