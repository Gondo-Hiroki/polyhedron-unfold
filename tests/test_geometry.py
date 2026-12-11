# -*- coding: utf-8 -*-
"""展開と切断の計算をブラウザなしで確かめるテスト。実行: python -m pytest"""

from math import sqrt

import pytest
from vpython import vector, mag, cross

import polyhedron_unfold as pu

SHAPE_KEYS = [k for k, (_, make) in pu.SHAPES.items() if make is not None]


def unfolding(key):
    return pu.Unfolding(*pu.SHAPES[key][1]())


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_shape_is_closed(key):
    """どの辺もちょうど2面で共有され、オイラーの公式 V-E+F=2 を満たす。"""
    verts, faces = pu.SHAPES[key][1]()
    edges = pu.validate_shape(verts, faces)
    assert len(verts) - len(edges) + len(faces) == 2


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_placed_on_floor(key):
    """根の面が床(y=0)に接し、立体は床より上にある。"""
    unf = unfolding(key)
    assert all(abs(unf.verts[k].y) < 1e-9 for k in unf.faces[0])
    assert min(v.y for v in unf.verts) > -1e-9


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_t0_is_solid(key):
    """t=0 では、どの面の頂点も元の位置から動かない。"""
    unf = unfolding(key)
    pos = unf.positions(0.0)
    for f, face in enumerate(unf.faces):
        for p, k in zip(pos[f], face):
            assert mag(p - unf.verts[k]) < 1e-9


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_t1_is_flat(key):
    """t=1 では、全ての面が床(y=0)の上に平らに広がる。"""
    pos = unfolding(key).positions(1.0)
    assert max(abs(p.y) for f in pos for p in pos[f]) < 1e-9


@pytest.mark.parametrize("key", SHAPE_KEYS)
@pytest.mark.parametrize("t", [0.3, 0.7])
def test_faces_keep_shape(key, t):
    """折っている途中でも面は変形しない(辺の長さが変わらない)。"""
    unf = unfolding(key)
    pos = unf.positions(t)
    for f, face in enumerate(unf.faces):
        n = len(face)
        for k in range(n):
            before = mag(unf.verts[face[(k + 1) % n]] - unf.verts[face[k]])
            after = mag(pos[f][(k + 1) % n] - pos[f][k])
            assert abs(before - after) < 1e-9


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_net_has_no_overlap(key):
    """展開図で面どうしが重ならない。"""
    assert pu.net_overlaps(unfolding(key)) == []


def test_overlap_detector_itself():
    """重なり判定そのものの確認: 同じ正方形は重なる、辺で接するだけ・離れているのは重ならない。"""
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert pu.polygons_overlap(sq, sq)
    assert not pu.polygons_overlap(sq, [(1, 0), (2, 0), (2, 1), (1, 1)])
    assert not pu.polygons_overlap(sq, [(3, 0), (4, 0), (4, 1), (3, 1)])


def cube_section(normal, d):
    verts, faces = pu.make_cube(4.0)
    edges = pu.validate_shape(verts, faces)
    return pu.cross_section(verts, edges, normal.norm(), d)


def test_cube_horizontal_section_is_square():
    poly = cube_section(vector(0, 1, 0), 0.5)
    assert len(poly) == 4 and abs(pu.polygon_area(poly) - 16) < 1e-9


def test_cube_diagonal_section_is_regular_hexagon():
    """立方体を中心を通り対角線に垂直な平面で切ると正六角形。一辺 2√2 なので面積 12√3。"""
    poly = cube_section(vector(1, 1, 1), 0)
    assert len(poly) == 6 and abs(pu.polygon_area(poly) - 12 * sqrt(3)) < 1e-9


def test_plane_outside_gives_nothing():
    assert cube_section(vector(0, 1, 0), 10) == []


def test_cut_through_three_midpoints_of_corner():
    """立方体の1つの角から出る3辺の中点を通る平面: 一辺 2√2 の正三角形。"""
    verts, faces = pu.make_cube(4.0)
    edges = pu.validate_shape(verts, faces)
    pts = [pu.point_on_edge(verts, e, 0.5) for e in [(0, 1), (0, 3), (0, 4)]]
    n, d = pu.plane_from_points(*pts)
    poly = pu.cross_section(verts, edges, n, d)
    assert len(poly) == 3
    assert abs(pu.polygon_area(poly) - sqrt(3) / 4 * 8) < 1e-9


def test_collinear_points_give_no_plane():
    a, b, c = vector(0, 0, 0), vector(1, 1, 1), vector(2, 2, 2)
    assert pu.plane_from_points(a, b, c) is None


@pytest.mark.parametrize("key", SHAPE_KEYS)
def test_default_cut_works(key):
    """どの立体でも、最初に出る切断(頂点Aの角を切る)で断面ができる。"""
    unf = unfolding(key)
    pts = [pu.point_on_edge(unf.verts, unf.edges[ei], s) for ei, s in pu.default_cut(unf)]
    plane = pu.plane_from_points(*pts)
    assert plane is not None
    assert len(pu.cross_section(unf.verts, unf.edges, *plane)) >= 3


def test_vertex_names():
    assert [pu.vertex_name(k) for k in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "A2", "B2"]
