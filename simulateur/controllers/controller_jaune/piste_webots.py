"""Reconstruit la carte 2D (vue de dessus) de la piste Webots à partir du .wbt
(murs Box + virages Mesh .obj) ; sert au mini-simulateur test_pilote_2d.py.

    python piste_webots.py ../../worlds/Piste_CoVAPSy_2023b.wbt ../../worlds/ImageToStl.com_virage.obj
"""
import re, math, sys
import numpy as np

def tokens(txt):
    txt = re.sub(r"#[^\n]*", "", txt)
    return re.findall(r'"[^"]*"|[{}\[\]]|[^\s{}\[\]]+', txt)

def parse_node(tk, i):
    # tk[i] == '{'
    node = {}
    i += 1
    while tk[i] != '}':
        name = tk[i]; i += 1
        if name in ('hidden',):
            # hidden field value(s): skip until next identifier-like token
            name2 = tk[i]; i += 1
            while i < len(tk) and re.match(r'^-?[\d.eE+-]+$', tk[i]): i += 1
            continue
        if tk[i] == '[':
            i += 1; lst = []
            while tk[i] != ']':
                if re.match(r'^[A-Z]', tk[i]) and tk[i+1] == '{':
                    t = tk[i]; n, i = parse_node(tk, i+1); n['_type'] = t; lst.append(n)
                elif tk[i] in ('DEF', 'USE'):
                    i += 2
                else:
                    lst.append(tk[i]); i += 1
            i += 1; node[name] = lst
        elif re.match(r'^[A-Z]', tk[i]) and tk[i+1] == '{':
            t = tk[i]; n, i = parse_node(tk, i+1); n['_type'] = t; node[name] = n
        elif tk[i] == 'DEF':
            i += 2
            t = tk[i]; n, i = parse_node(tk, i+1); n['_type'] = t; node[name] = n
        else:
            vals = []
            while i < len(tk) and tk[i] not in '{}[]' and (re.match(r'^-?[\d.]+([eE][+-]?\d+)?$', tk[i]) or tk[i] in ('TRUE','FALSE') or tk[i].startswith('"')):
                vals.append(tk[i]); i += 1
            node[name] = vals
    return node, i + 1

def parse(path):
    tk = tokens(open(path, encoding='utf-8').read())
    i = 0; roots = []
    while i < len(tk):
        if re.match(r'^[A-Z]', tk[i]) and i + 1 < len(tk) and tk[i+1] == '{':
            t = tk[i]; n, i = parse_node(tk, i+1); n['_type'] = t; roots.append(n)
        else:
            i += 1
    return roots

def mat(node):
    t = [float(v) for v in node.get('translation', ['0','0','0'])]
    r = [float(v) for v in node.get('rotation', ['0','0','1','0'])]
    ax, ang = np.array(r[:3]), r[3]
    # seulement rotations ~autour de z utiles (2D)
    a = ang * np.sign(ax[2]) if abs(ax[2]) > 0.9 else 0.0
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, t[0]], [s, c, t[1]], [0, 0, 1]])

def obj_xy(path):
    v = [list(map(float, l.split()[1:4])) for l in open(path) if l.startswith('v ')]
    return np.array(v)[:, :2]

def geom_polys(g, objpts):
    if g.get('_type') == 'Box':
        sx, sy = float(g['size'][0]), float(g['size'][1])
        return [('box', sx, sy)]
    if g.get('_type') == 'Mesh':
        return [('pts', objpts)]
    return []

def collect(node, M, out, objpts, in_solid_bo=False):
    typ = node.get('_type')
    if typ in ('Solid', 'Transform', 'Pose', 'Group'):
        M2 = M @ mat(node) if typ != 'Group' else M
        if typ == 'Solid' and 'boundingObject' in node:
            bo = node['boundingObject']
            Mb = M2
            if bo.get('_type') in ('Pose', 'Transform'):
                Mb = M2 @ mat(bo); bo = bo.get('children', [{}])[0] if bo.get('children') else {}
            for gp in geom_polys(bo, objpts):
                out.append((Mb, gp, node.get('name', ['?'])[0]))
        for ch in node.get('children', []):
            if isinstance(ch, dict):
                collect(ch, M2, out, objpts)

def carte(wbt, obj, res=0.02):
    roots = parse(wbt)
    objpts = obj_xy(obj)
    out = []
    for r in roots:
        if r['_type'] in ('Group', 'Solid'):
            collect(r, np.eye(3), out, objpts)
    out = [o for o in out if 'sol' not in o[2].lower() and 'floor' not in o[2].lower()]
    pts = []
    for M, gp, name in out:
        if gp[0] == 'box':
            sx, sy = gp[1], gp[2]
            if sx > 5 and sy > 5:   # sol
                continue
            u, v = np.meshgrid(np.linspace(-sx/2, sx/2, int(sx/0.01)+2), np.linspace(-sy/2, sy/2, int(sy/0.01)+2))
            p = np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        else:
            q = gp[1]
            p = np.stack([q[:, 0], q[:, 1], np.ones(len(q))])
        w = (M @ p)[:2].T
        pts.append(w)
    pts = np.vstack(pts)
    m = 0.5
    x0, y0 = pts.min(0) - m; x1, y1 = pts.max(0) + m
    n = int(math.ceil(max(x1 - x0, y1 - y0) / res))
    mur = np.zeros((n, n), bool)
    ix = ((pts[:, 0] - x0) / res).astype(int); iy = ((pts[:, 1] - y0) / res).astype(int)
    mur[iy, ix] = True
    return mur, res, (x0, y0), out

if __name__ == '__main__':
    # écrit piste_webots.png/.yaml (format carte PSC) ; zone libre = celle
    # qui contient le départ de la voiture jaune
    import os
    racine = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    import sys
    if racine not in sys.path:
        sys.path.insert(0, racine)
    from covapsy.cartographie.carte_io import sauver_carte
    mur, res, o, out = carte(sys.argv[1], sys.argv[2])
    m = mur.copy()            # épaissit d'une cellule (murs fermés)
    m[1:] |= mur[:-1]; m[:-1] |= mur[1:]; m[:, 1:] |= mur[:, :-1]; m[:, :-1] |= mur[:, 1:]
    mur = m
    x0, y0 = -1.87, -1.96
    libre = np.zeros_like(mur)
    pile = [(int((y0 - o[1]) / res), int((x0 - o[0]) / res))]
    while pile:
        j, i = pile.pop()
        if 0 <= j < mur.shape[0] and 0 <= i < mur.shape[1] and not mur[j, i] and not libre[j, i]:
            libre[j, i] = True
            pile += [(j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)]
    P = np.full(mur.shape, 0.5)
    P[libre] = 0.0
    P[mur] = 1.0
    print(sauver_carte("piste_webots", P, res, o))
