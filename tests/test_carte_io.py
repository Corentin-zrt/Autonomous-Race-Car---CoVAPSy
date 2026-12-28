import numpy as np

from covapsy.cartographie.carte_io import charger_carte, extent, sauver_carte


def test_aller_retour_png_yaml(tmp_path):
    rng = np.random.default_rng(0)
    P = rng.choice([0.0, 0.5, 1.0], size=(40, 60))
    png, yaml = sauver_carte(str(tmp_path / "carte"), P, 0.05, (-1.5, -1.0))

    P2, res, origine = charger_carte(yaml)

    assert P2.shape == P.shape
    assert np.allclose(P2, P, atol=1 / 255)
    assert res == 0.05
    assert origine == (-1.5, -1.0)


def test_orientation_bas_de_carte(tmp_path):
    """iy = 0 doit rester la ligne du BAS après sauvegarde/chargement."""
    P = np.zeros((10, 10))
    P[0, :] = 1.0  # mur en bas
    sauver_carte(str(tmp_path / "c"), P, 0.1, (0.0, 0.0))
    P2, _, _ = charger_carte(str(tmp_path / "c.png"))
    assert P2[0].min() > 0.99 and P2[-1].max() < 0.01


def test_extent():
    P = np.zeros((20, 30))
    assert extent(P, 0.5, (1.0, 2.0)) == (1.0, 16.0, 2.0, 12.0)
