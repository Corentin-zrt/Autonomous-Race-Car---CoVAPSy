# -*- coding: utf-8 -*-
"""Noyau modulaire du projet CoVAPSy (indépendant de Webots et du matériel)."""

from .config import Voiture, charger_config, charger_voiture, exporter_voiture

__all__ = ["Voiture", "charger_config", "charger_voiture", "exporter_voiture"]
