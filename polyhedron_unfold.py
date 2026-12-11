# -*- coding: utf-8 -*-
"""
polyhedron_unfold.py — 立体 ⇄ 展開図ビューア(VPython)

凸多面体を3D表示し、スライダーで立体と展開図のあいだを連続的に行き来させる教材。
  - 透視モード(半透明)
  - 重なる頂点の色分けと頂点ラベル(展開図で「どの点とどの点がくっつくか」が分かる)
  - 切断面の表示(3つの辺の上の点で平面を決め、立体を切った断面と面積を出す)
  - 画面のメニューで立体を切り替え、自動再生ボタンで折り畳みを往復させる

外部ライブラリは vpython のみ。使う数学は 内積・外積・vector.rotate・線形補間 まで。

展開の考え方: 面隣接グラフ -> 幅優先探索(BFS)で全域木 -> 各ヒンジの折り角 -> t で補間
断面の考え方: 3点から平面(法線=外積) -> 各頂点の符号付き距離(内積)
              -> 符号が変わる辺の交点(線形補間) -> 重心まわりの角度で並べて多角形

実行:  pip install vpython  ->  python polyhedron_unfold.py [--shape cube]
"""

import argparse
from collections import deque
from math import atan2, acos, pi, sin, cos

from vpython import (vector, canvas, vertex, triangle, curve, sphere, label, color,
                     slider, checkbox, menu, button, wtext, rate, cross, dot, mag)

# ---- 設定(触る場所はここだけ) --------------------------------------------
DEFAULT_SHAPE = "cube"

FACE_COLOR    = color.cyan
EDGE_COLOR    = color.black
CUT_COLOR     = color.red
OPACITY_SOLID = 1.0
OPACITY_SEE   = 0.25          # 透視モード時の面の不透明度
OPACITY_CUT   = 0.75          # 切断面の不透明度
SPHERE_RADIUS = 3.0           # 球のときの半径
EPS           = 1e-9          # 「ほぼ0」とみなす許容誤差
VIEW_FORWARD  = vector(-0.35, -0.6, -1).norm()   # カメラの向き(斜め上から見下ろす)


# ---- 立体のデータ(頂点の座標と、面=頂点番号の並び) -------------------------

def make_cube(a):
    """一辺 a の立方体。面は頂点番号を外周の順に並べる。"""
    h = a / 2.0
    verts = [vector(-h, -h, -h), vector(h, -h, -h), vector(h, -h, h), vector(-h, -h, h),
             vector(-h, h, -h),  vector(h, h, -h),  vector(h, h, h),  vector(-h, h, h)]
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [3, 2, 6, 7],
             [0, 1, 5, 4], [1, 2, 6, 5], [0, 3, 7, 4]]
    return verts, faces


def make_prism(n, a, h):
    """正n角柱。底面の一辺 a・高さ h。n を大きくすると円柱に近づく。"""
    R = a / (2 * sin(pi / n))                # 一辺 a から外接円の半径を逆算
    bottom = [vector(R * cos(2 * pi * k / n), -h / 2, R * sin(2 * pi * k / n)) for k in range(n)]
    top    = [vector(R * cos(2 * pi * k / n),  h / 2, R * sin(2 * pi * k / n)) for k in range(n)]
    verts = bottom + top                     # 0..n-1 が底、n..2n-1 が上
    faces = [list(range(n)), list(range(n, 2 * n))]
    for k in range(n):                       # 側面(長方形)を n 枚
        faces.append([k, (k + 1) % n, (k + 1) % n + n, k + n])
    return verts, faces


def make_pyramid(n, a, h):
    """正n角錐。底面の一辺 a・高さ h。n を大きくすると円錐に近づく。"""
    R = a / (2 * sin(pi / n))
    base = [vector(R * cos(2 * pi * k / n), 0, R * sin(2 * pi * k / n)) for k in range(n)]
    verts = base + [vector(0, h, 0)]         # 最後(番号 n)が頂点
    faces = [list(range(n))]
    for k in range(n):                       # 側面(三角形)を n 枚
        faces.append([k, (k + 1) % n, n])
    return verts, faces


PHI = (1 + 5 ** 0.5) / 2                     # 黄金比(正十二・二十面体の座標に使う)


def make_tetrahedron(a=2.0):
    """正四面体。立方体の対角の4頂点を使う。"""
    verts = [vector(1, 1, 1), vector(1, -1, -1), vector(-1, 1, -1), vector(-1, -1, 1)]
    faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    return [v * a for v in verts], faces


def make_octahedron(a=2.0):
    """正八面体。各軸上の±の6頂点。"""
    verts = [vector(1, 0, 0), vector(-1, 0, 0), vector(0, 1, 0),
             vector(0, -1, 0), vector(0, 0, 1), vector(0, 0, -1)]
    faces = [[4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0],
             [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3]]
    return [v * a for v in verts], faces


def make_icosahedron(a=1.5):
    """正二十面体。黄金比を使う12頂点。"""
    p = PHI
    verts = [vector(-1, p, 0), vector(1, p, 0), vector(-1, -p, 0), vector(1, -p, 0),
             vector(0, -1, p), vector(0, 1, p), vector(0, -1, -p), vector(0, 1, -p),
             vector(p, 0, -1), vector(p, 0, 1), vector(-p, 0, -1), vector(-p, 0, 1)]
    faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
             [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
             [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
             [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    return [v * a for v in verts], faces


def make_dodecahedron(a=1.5):
    """正十二面体。立方体の8頂点+黄金比の12頂点。面リストは総当たりで生成・検算した結果。"""
    p, q = PHI, 1 / PHI
    verts = [vector(1, 1, 1), vector(1, 1, -1), vector(1, -1, 1), vector(1, -1, -1),
             vector(-1, 1, 1), vector(-1, 1, -1), vector(-1, -1, 1), vector(-1, -1, -1),
             vector(0, q, p), vector(0, q, -p), vector(0, -q, p), vector(0, -q, -p),
             vector(q, p, 0), vector(q, -p, 0), vector(-q, p, 0), vector(-q, -p, 0),
             vector(p, 0, q), vector(p, 0, -q), vector(-p, 0, q), vector(-p, 0, -q)]
    faces = [[1, 12, 0, 16, 17], [10, 8, 0, 16, 2], [4, 8, 0, 12, 14], [11, 9, 1, 17, 3],
             [5, 9, 1, 12, 14], [3, 13, 2, 16, 17], [6, 10, 2, 13, 15], [7, 11, 3, 13, 15],
             [5, 14, 4, 18, 19], [10, 8, 4, 18, 6], [11, 9, 5, 19, 7], [7, 15, 6, 18, 19]]
    return [v * a for v in verts], faces


# 画面のメニューに並ぶ順。値は (表示名, 立体を作る関数)。球は展開しないので None。
SHAPES = {
    "cube":               ("立方体",             lambda: make_cube(4.0)),
    "tetrahedron":        ("正四面体",           lambda: make_tetrahedron()),
    "octahedron":         ("正八面体",           lambda: make_octahedron()),
    "dodecahedron":       ("正十二面体",         lambda: make_dodecahedron()),
    "icosahedron":        ("正二十面体",         lambda: make_icosahedron()),
    "triangular_pyramid": ("三角錐",             lambda: make_pyramid(3, 4.0, 5.0)),
    "square_pyramid":     ("四角錐",             lambda: make_pyramid(4, 4.0, 5.0)),
    "triangular_prism":   ("三角柱",             lambda: make_prism(3, 4.0, 5.0)),
    "cylinder":           ("円柱(24角柱で近似)", lambda: make_prism(24, 1.0, 5.0)),
    "cone":               ("円錐(24角錐で近似)", lambda: make_pyramid(24, 1.0, 5.0)),
    "sphere":             ("球(展開なし)",       None),
}


# ---- 幾何の基本 ------------------------------------------------------------

def centroid(points):
    """点群の重心(平均)。"""
    c = vector(0, 0, 0)
    for p in points:
        c = c + p
    return c / len(points)


def face_normal(verts, face, center):
    """面の外向き単位法線。2辺の外積で作り、立体の重心から外を向くよう符号を直す。
    面の頂点の並び順(時計回り/反時計回り)に左右されない。"""
    a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
    n = cross(b - a, c - a).norm()
    if dot(n, centroid([verts[i] for i in face]) - center) < 0:
        n = -n
    return n


def rotate_point(p, angle, axis, origin):
    """点 p を、origin を通る axis まわりに angle だけ回す。"""
    return origin + (p - origin).rotate(angle=angle, axis=axis)


def place_on_floor(verts, faces, root=0):
    """根の面が床(y=0)に接し、立体がその上に乗るように全体を回転・平行移動する。
    こうすると展開図が床の上に広がり、斜め上からの視点で見やすくなる。"""
    center = centroid(verts)
    n0 = face_normal(verts, faces[root], center)
    down = vector(0, -1, 0)
    c = dot(n0, down)
    if c < -1 + EPS:                         # 真上を向いている -> 180度ひっくり返す
        verts = [v.rotate(angle=pi, axis=vector(1, 0, 0)) for v in verts]
    elif c < 1 - EPS:                        # 斜め -> 法線を真下へ向ける回転
        axis = cross(n0, down).norm()
        angle = acos(max(-1.0, min(1.0, c)))
        verts = [v.rotate(angle=angle, axis=axis) for v in verts]
    fc = centroid([verts[i] for i in faces[root]])
    return [v - fc for v in verts]


# ---- 辺の共有 -> 隣接グラフ -> 全域木 ---------------------------------------

def face_edges(face):
    """面の辺を (小さい番号, 大きい番号) のペアで返す。座標でなく番号で比べる(誤差対策)。"""
    n = len(face)
    return [tuple(sorted((face[k], face[(k + 1) % n]))) for k in range(n)]


def edge_faces(faces):
    """辺 -> その辺を持つ面のリスト。"""
    table = {}
    for f, face in enumerate(faces):
        for e in face_edges(face):
            table.setdefault(e, []).append(f)
    return table


def validate_shape(verts, faces):
    """閉じた立体になっているかを確かめ、辺のリストを返す。
    (1) どの辺もちょうど2面で共有されている  (2) オイラーの公式 V - E + F = 2"""
    table = edge_faces(faces)
    bad = [e for e, fl in table.items() if len(fl) != 2]
    if bad:
        raise ValueError("2面で共有されていない辺があります: %s" % bad[:5])
    V, E, F = len(verts), len(table), len(faces)
    if V - E + F != 2:
        raise ValueError("オイラーの公式を満たしません: V-E+F = %d" % (V - E + F))
    return sorted(table)


def build_adjacency(faces):
    """辺を共有する面どうしを結ぶ。adj[f] = [(隣の面, 共有している辺), ...]"""
    adj = [[] for _ in faces]
    for e, fl in edge_faces(faces).items():
        if len(fl) == 2:
            adj[fl[0]].append((fl[1], e))
            adj[fl[1]].append((fl[0], e))
    return adj


def spanning_tree(faces, adj, root=0):
    """根の面から幅優先探索し、各面に「親」と「折り目の辺(ヒンジ)」を1つずつ割り当てる。
    木には閉路がないので、各面は親との1辺だけを軸に折れる。"""
    parent = [None] * len(faces)
    hinge = [None] * len(faces)
    seen = [False] * len(faces)
    order = []
    seen[root] = True
    queue = deque([root])
    while queue:
        f = queue.popleft()
        order.append(f)
        for nb, e in adj[f]:
            if not seen[nb]:
                seen[nb] = True
                parent[nb] = f
                hinge[nb] = e
                queue.append(nb)
    return parent, hinge, order


def fold_angle(verts, faces, center, child, parent, edge):
    """子の面を親の面と同じ平面にする折り角。共有辺を軸に、子の法線を親の法線へ
    重ねる符号付きの角度を atan2 で求める(sin成分=外積と辺の向きの内積、cos成分=内積)。"""
    i, j = edge
    e = (verts[j] - verts[i]).norm()
    nc = face_normal(verts, faces[child], center)
    np_ = face_normal(verts, faces[parent], center)
    return atan2(dot(cross(nc, np_), e), dot(nc, np_))


def compute_positions(verts, faces, parent, hinge, order, angles, t):
    """t(0=立体, 1=展開図)での各面の頂点座標。子は親の回転を受け継いで累積する。
    展開図では同じ頂点も面ごとに別の場所へ動くので、面ごとに座標を返す。"""
    transform = {order[0]: (lambda p: p)}        # 根の面は動かさない
    for f in order[1:]:
        i, j = hinge[f]
        axis = (verts[j] - verts[i]).norm()
        origin = verts[i]
        angle = angles[f] * t                     # 折り角を線形補間
        parent_tf = transform[parent[f]]
        transform[f] = (lambda p, a=angle, ax=axis, o=origin, pt=parent_tf:
                        pt(rotate_point(p, a, ax, o)))
    return {f: [transform[f](verts[k]) for k in face] for f, face in enumerate(faces)}


class Unfolding:
    """1つの立体について、展開に必要なもの(床に置いた頂点・木・折り角)をまとめて持つ。"""

    def __init__(self, verts, faces, root=0):
        self.faces = faces
        self.edges = validate_shape(verts, faces)
        self.verts = place_on_floor(verts, faces, root)
        center = centroid(self.verts)
        adj = build_adjacency(faces)
        self.parent, self.hinge, self.order = spanning_tree(faces, adj, root)
        if len(self.order) != len(faces):
            raise ValueError("つながっていない面があります")
        self.angles = [0.0] * len(faces)
        for f in self.order[1:]:
            self.angles[f] = fold_angle(self.verts, faces, center, f,
                                        self.parent[f], self.hinge[f])

    def positions(self, t):
        return compute_positions(self.verts, self.faces, self.parent, self.hinge,
                                 self.order, self.angles, t)


# ---- 展開図の検査(面の重なり) ------------------------------------------------

def polygons_overlap(A, B):
    """凸多角形 A, B(2D座標のリスト)が面積をもって重なるか。分離軸の判定:
    どちらかの辺の法線方向に投影して区間が離れていれば、重なっていない。辺で接するだけは重ならない扱い。"""
    for poly in (A, B):
        for k in range(len(poly)):
            (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % len(poly)]
            ax, ay = -(y2 - y1), (x2 - x1)
            pa = [ax * x + ay * y for x, y in A]
            pb = [ax * x + ay * y for x, y in B]
            if max(pa) <= min(pb) + 1e-7 or max(pb) <= min(pa) + 1e-7:
                return False
    return True


def net_overlaps(unf):
    """展開図(t=1)で重なっている面のペアを返す。展開図は床(y=0)の上なので x, z で見る。"""
    pos = unf.positions(1.0)
    flat = {f: [(p.x, p.z) for p in pos[f]] for f in pos}
    n = len(unf.faces)
    return [(a, b) for a in range(n) for b in range(a + 1, n)
            if polygons_overlap(flat[a], flat[b])]


# ---- 切断面 ----------------------------------------------------------------

def point_on_edge(verts, edge, s):
    """辺 (i, j) を s : (1-s) に内分する点(線形補間)。s=0 で頂点 i、s=1 で頂点 j。"""
    i, j = edge
    return verts[i] + (verts[j] - verts[i]) * s


def plane_from_points(p1, p2, p3):
    """3点を通る平面を (単位法線 n, 定数 d) で返す。平面は dot(n, x) = d。
    3点が一直線上にあると平面が決まらないので None を返す。"""
    n = cross(p2 - p1, p3 - p1)
    if mag(n) < EPS:
        return None
    n = n.norm()
    return n, dot(n, p1)


def cross_section(verts, edges, n, d):
    """平面 dot(n, x) = d で凸多面体を切ったときの断面の多角形(頂点を順に並べたリスト)。
    1. 各頂点の符号付き距離 dot(n, v) - d を求める(内積)
    2. 両端で符号が変わる辺は平面が横切るので、交点を線形補間で求める
    3. 交点を断面の重心まわりの角度で並べ替えると多角形の順になる"""
    dist = [dot(n, v) - d for v in verts]
    pts = []
    for i, j in edges:
        if abs(dist[i]) < EPS:
            pts.append(verts[i])
        if abs(dist[j]) < EPS:
            pts.append(verts[j])
        if dist[i] * dist[j] < 0 and abs(dist[i]) >= EPS and abs(dist[j]) >= EPS:
            s = dist[i] / (dist[i] - dist[j])
            pts.append(verts[i] + (verts[j] - verts[i]) * s)
    unique = []                                   # 同じ点(頂点を通る場合)をまとめる
    for p in pts:
        if all(mag(p - q) > 1e-7 for q in unique):
            unique.append(p)
    if len(unique) < 3:
        return []
    c = centroid(unique)
    u = (unique[0] - c).norm()
    w = cross(n, u)
    unique.sort(key=lambda p: atan2(dot(p - c, w), dot(p - c, u)))
    return unique


def polygon_area(pts):
    """平面上の凸多角形の面積。1点から扇形の三角形に分け、外積の大きさの半分を足す。"""
    if len(pts) < 3:
        return 0.0
    total = vector(0, 0, 0)
    for k in range(1, len(pts) - 1):
        total = total + cross(pts[k] - pts[0], pts[k + 1] - pts[0])
    return mag(total) / 2


# ---- 頂点の名前と色 ----------------------------------------------------------

def vertex_name(k):
    """頂点の名前。A, B, ..., Z, A2, B2, ...(問題用紙の頂点記号に合わせる)"""
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[k % 26] + ("" if k < 26 else str(k // 26 + 1))


def vertex_colors(n):
    """頂点ごとの色。色相を黄金比ずつずらし、隣どうしの番号でも色が離れるようにする。"""
    return [color.hsv_to_rgb(vector((k * 0.618034) % 1.0, 0.8, 0.95)) for k in range(n)]


def default_cut(unf):
    """初期の切断: カメラに一番近い頂点から出る3本の辺の中点を通る平面(手前の角を切り落とす形)。
    手前の角にするのは、透視モードにしなくても断面が見えるようにするため。"""
    to_camera = -VIEW_FORWARD
    k = max(range(len(unf.verts)), key=lambda i: dot(unf.verts[i], to_camera))
    from_k = [e for e in unf.edges if k in e][:3]
    return [(unf.edges.index(e), 0.5) for e in from_k]


# ---- 描画 ------------------------------------------------------------------

class ShapeView:
    """1つの立体の描画物(面・稜線・頂点マーカー・ラベル・切断面)を持ち、状態に応じて更新する。
    描画物は最初に1回だけ作り、以後は位置・表示/非表示だけを書き換える。"""

    def __init__(self, verts, faces):
        self.unf = Unfolding(verts, faces)
        V = self.unf.verts
        scale = max(mag(v - centroid(V)) for v in V)
        cols = vertex_colors(len(V))

        self.tris, self.vtx, self.lines, self.marks, self.labels = [], {}, {}, {}, {}
        for f, face in enumerate(faces):
            vs = [vertex(pos=V[k], color=FACE_COLOR) for k in face]
            self.vtx[f] = vs
            for k in range(1, len(face) - 1):
                self.tris.append(triangle(vs=[vs[0], vs[k], vs[k + 1]]))
            self.lines[f] = curve(pos=[V[k] for k in face] + [V[face[0]]],
                                  color=EDGE_COLOR, radius=0.015 * scale)
            self.marks[f] = [sphere(pos=V[k], radius=0.05 * scale, color=cols[k])
                             for k in face]
            self.labels[f] = [label(pos=V[k], text=vertex_name(k), height=12, box=False,
                                    opacity=0, color=cols[k] * 0.6, yoffset=10, line=False)
                              for k in face]

        # 切断面: 断面は最大で面の数だけの角を持つので、その分の三角形を先に用意しておく
        nmax = len(faces)
        self.cut_vs = [[vertex(pos=vector(0, 0, 0), color=CUT_COLOR, opacity=OPACITY_CUT)
                        for _ in range(3)] for _ in range(nmax)]
        self.cut_tris = [triangle(vs=vs) for vs in self.cut_vs]
        self.cut_line = curve(color=CUT_COLOR * 0.6, radius=0.02 * scale)
        self.cut_pts = [sphere(pos=vector(0, 0, 0), radius=0.06 * scale,
                               color=color.orange) for _ in range(3)]

        # 光の当たり方用: 外積で作った法線を「外向き」にそろえる符号を面ごとに覚えておく
        c0 = centroid(V)
        self.sign = []
        for face in faces:
            raw = cross(V[face[1]] - V[face[0]], V[face[2]] - V[face[0]])
            self.sign.append(1 if dot(raw, face_normal(V, face, c0)) > 0 else -1)

        flat = self.unf.positions(1.0)
        extent = max(max(abs(p.x), abs(p.z)) for f in flat for p in flat[f])
        self.view_range = max(extent, scale) * 1.15
        self.cut = default_cut(self.unf)          # [(辺の番号, 内分比 s)] を3組

    def edge_names(self):
        return [vertex_name(i) + vertex_name(j) for i, j in self.unf.edges]

    def hide(self):
        for obj in self.tris + self.cut_tris + self.cut_pts:
            obj.visible = False
        for f in self.lines:
            self.lines[f].visible = False
            for m in self.marks[f] + self.labels[f]:
                m.visible = False
        self.cut_line.visible = False

    def update(self, t, see, show_marks, show_labels, show_cut):
        """状態に合わせて描き直す。戻り値は画面に出す切断面の説明文。"""
        pos = self.unf.positions(t)
        # 切断面は立体の内側にできるので、表示中は面を半透明にして見えるようにする
        cut_visible = show_cut and t <= EPS
        opacity = OPACITY_SEE if (see or cut_visible) else OPACITY_SOLID
        for tri in self.tris:
            tri.visible = True
        for f, face in enumerate(self.unf.faces):
            P = pos[f]
            # 光の当たり方を決める法線。立体のときは外向き、展開図に近づくほど上向きにする
            # (展開図は床の上を上から見るので、外向きのままだと裏側=暗く見えるため)
            n_out = cross(P[1] - P[0], P[2] - P[0]).norm() * self.sign[f]
            n = n_out * (1 - t) + vector(0, 1, 0) * t
            n = n.norm() if mag(n) > 1e-6 else vector(0, 1, 0)
            for k, v in enumerate(self.vtx[f]):
                v.pos, v.opacity, v.normal = P[k], opacity, n
            self.lines[f].visible = True
            for k in range(len(face)):
                self.lines[f].modify(k, pos=P[k])
            self.lines[f].modify(len(face), pos=P[0])     # 稜線のループを閉じる
            for k in range(len(face)):
                self.marks[f][k].pos = P[k]
                self.marks[f][k].visible = show_marks
                self.labels[f][k].pos = P[k]
                self.labels[f][k].visible = show_labels
        return self.update_cut(t, show_cut)

    def update_cut(self, t, show_cut):
        for tri in self.cut_tris:
            tri.visible = False
        for p in self.cut_pts:
            p.visible = False
        self.cut_line.visible = False
        if not show_cut:
            return ""
        if t > EPS:
            return "切断面は立体の状態(t=0)のときに表示します"
        V, E = self.unf.verts, self.unf.edges
        points = [point_on_edge(V, E[ei], s) for ei, s in self.cut]
        for sp, p in zip(self.cut_pts, points):
            sp.pos, sp.visible = p, True
        plane = plane_from_points(*points)
        if plane is None:
            return "3点が一直線上にあるため平面が決まりません。別の辺を選んでください"
        poly = cross_section(V, E, *plane)
        if len(poly) < 3:
            return "この平面は立体を切りません"
        for k in range(1, len(poly) - 1):
            vs = self.cut_vs[k - 1]
            for v, p in zip(vs, (poly[0], poly[k], poly[k + 1])):
                v.pos, v.normal = p, plane[0]
            self.cut_tris[k - 1].visible = True
        self.cut_line.clear()
        self.cut_line.append(pos=poly + [poly[0]])
        self.cut_line.visible = True
        return "断面: %d角形、面積 %.2f" % (len(poly), polygon_area(poly))


class App:
    """画面(キャンバスと操作パネル)を作り、操作に応じて ShapeView を更新する。"""

    def __init__(self, shape):
        self.keys = list(SHAPES)
        self.scene = canvas(title="<b>立体 ⇄ 展開図ビューア</b>\n", width=900, height=560,
                            background=color.white)
        self.scene.forward = VIEW_FORWARD
        self.views, self.ball = {}, None
        self.t, self.playing, self.step = 0.0, False, 0.01
        self.menu_sync = 0            # メニューの選択を画面へ送り直す残り回数(下の tick を参照)
        sc = self.scene

        sc.append_to_caption("\n立体: ")
        self.shape_menu = menu(choices=[SHAPES[k][0] for k in self.keys],
                               index=self.keys.index(shape), bind=lambda m: self.set_shape())
        sc.append_to_caption("    ")
        self.play_btn = button(text="▶ 自動再生", bind=lambda b: self.toggle_play())
        sc.append_to_caption(" ")
        button(text="立体に戻す", bind=lambda b: self.jump(0.0))
        sc.append_to_caption(" ")
        button(text="展開図にする", bind=lambda b: self.jump(1.0))
        sc.append_to_caption("\n\n展開 t (0=立体 / 1=展開図): ")
        self.t_slider = slider(min=0, max=1, step=0.01, value=0, length=320, bind=self.on_t)
        self.t_text = wtext(text=" 0.00")
        sc.append_to_caption("\n\n")
        self.see_box = checkbox(text="透視モード(半透明)  ", bind=lambda c: self.refresh())
        self.mark_box = checkbox(text="重なる頂点を色分け  ", checked=True,
                                 bind=lambda c: self.refresh())
        self.label_box = checkbox(text="頂点ラベル(A, B, ...)  ", bind=lambda c: self.refresh())
        self.cut_box = checkbox(text="切断面", bind=lambda c: self.refresh())

        sc.append_to_caption("\n\n切断面を決める3点(辺と、その辺を何対何に分けるか):\n")
        self.cut_menus, self.cut_sliders, self.cut_texts = [], [], []
        for i in range(3):
            sc.append_to_caption("  点%d: 辺 " % (i + 1))
            self.cut_menus.append(menu(choices=["-"], bind=lambda m, i=i: self.on_cut(i)))
            sc.append_to_caption("  位置 ")
            self.cut_sliders.append(slider(min=0, max=1, step=0.05, value=0.5, length=160,
                                           bind=lambda s, i=i: self.on_cut(i)))
            self.cut_texts.append(wtext(text=""))
            sc.append_to_caption("\n")
        self.info = wtext(text="")
        self.set_shape()

    # -- 状態の切り替え --
    def current(self):
        return self.keys[self.shape_menu.index]

    def set_shape(self):
        for v in self.views.values():
            v.hide()
        if self.ball:
            self.ball.visible = False
        key = self.current()
        if SHAPES[key][1] is None:                      # 球: 展開も切断もせず透視だけ
            if self.ball is None:
                self.ball = sphere(pos=vector(0, SPHERE_RADIUS, 0), radius=SPHERE_RADIUS,
                                   color=FACE_COLOR)
            self.ball.visible = True
            self.scene.center, self.scene.range = vector(0, SPHERE_RADIUS, 0), SPHERE_RADIUS * 1.6
        else:
            if key not in self.views:
                self.views[key] = ShapeView(*SHAPES[key][1]())
            view = self.views[key]
            names = view.edge_names()
            for i, (ei, s) in enumerate(view.cut):
                self.cut_menus[i].choices = names
                self.cut_menus[i].index = ei
                self.cut_sliders[i].value = s
            self.menu_sync = 20
            self.scene.center, self.scene.range = vector(0, 0, 0), view.view_range
        self.refresh()

    def on_t(self, s):
        self.t = round(s.value, 2)            # 端まで動かしたとき、ちょうど 0 / 1 になるようにそろえる
        self.refresh()

    def on_cut(self, i):
        view = self.views.get(self.current())
        if view is None:
            return
        view.cut[i] = (self.cut_menus[i].index, self.cut_sliders[i].value)
        self.refresh()

    def jump(self, t):
        """ボタンで t を端(0 か 1)へ。スライダーを1回クリックしただけだと、VPython が
        「前回と同じ値」とみなして送らないことがあるため、確実に戻せるボタンも用意する。"""
        self.playing = False
        self.play_btn.text = "▶ 自動再生"
        self.t = t
        self.t_slider.value = t
        self.refresh()

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.text = "■ 停止" if self.playing else "▶ 自動再生"
        self.t = round(self.t, 2)
        self.t_slider.value = self.t          # 止めた位置をスライダーにもう一度送り、表示と値をそろえる

    def tick(self):
        """毎フレーム呼ばれる。自動再生中は t を 0 -> 1 -> 0 と往復させる。"""
        if self.menu_sync:
            # 選択肢の入れ替えと選択の指定を同時に送ると、ブラウザ側で選択が先頭に戻ることがある。
            # 少し時間をおいて選択を送り直して、表示を正しい辺に合わせる。
            self.menu_sync -= 1
            if self.menu_sync in (10, 0):
                for m in self.cut_menus:
                    m.selected = m.selected
        if not self.playing:
            return
        self.t += self.step
        if self.t >= 1 or self.t <= 0:
            self.t = min(1.0, max(0.0, self.t))
            self.step = -self.step
        self.t_slider.value = self.t
        self.refresh()

    def refresh(self):
        self.t_text.text = " %.2f" % self.t
        key = self.current()
        if SHAPES[key][1] is None:
            self.ball.opacity = OPACITY_SEE if self.see_box.checked else OPACITY_SOLID
            self.info.text = "\n球は平面に展開できない曲面なので、透視表示だけ行います"
            return
        view = self.views[key]
        for i, (ei, s) in enumerate(view.cut):
            a = vertex_name(view.unf.edges[ei][0])
            self.cut_texts[i].text = "  (%sから見て %.2f : %.2f)" % (a, s, 1 - s)
        msg = view.update(self.t, self.see_box.checked, self.mark_box.checked,
                          self.label_box.checked, self.cut_box.checked)
        self.info.text = ("\n" + msg) if msg else ""


def main():
    parser = argparse.ArgumentParser(description="立体 ⇄ 展開図ビューア(VPython)")
    parser.add_argument("--shape", default=DEFAULT_SHAPE, choices=list(SHAPES),
                        help="最初に表示する立体(画面のメニューでも切り替え可)")
    args = parser.parse_args()
    app = App(args.shape)
    while True:                       # VPython はこのループでプロセスを生かし、操作を受け付ける
        rate(30)
        app.tick()


# import されたとき(テストなど)は画面を開かない。直接実行したときだけ起動する。
if __name__ == "__main__":
    main()
