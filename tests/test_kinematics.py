"""Gear geometry and gear-train kinematics against closed-form results."""

import math

import numpy as np
import pytest

from mechsimpy import (
    GearStage,
    GearTrain,
    SpurGear,
    center_distance,
    contact_ratio,
    gear_ratio,
    involute,
    min_teeth_no_undercut,
    output_speed,
    output_torque,
    pitch_line_velocity,
    shaft_power,
    undercut_limit,
)


def test_basic_geometry_20_tooth_module_2():
    g = SpurGear(teeth=20, module=2.0)
    assert g.pitch_diameter == pytest.approx(40.0)
    assert g.outside_diameter == pytest.approx(44.0)          # d + 2m
    assert g.root_diameter == pytest.approx(35.0)             # d - 2.5m
    assert g.base_diameter == pytest.approx(40.0 * math.cos(math.radians(20)))
    assert g.circular_pitch == pytest.approx(2.0 * math.pi)
    assert g.tooth_thickness == pytest.approx(math.pi)
    assert g.diametral_pitch == pytest.approx(12.7)


def test_involute_function():
    assert involute(0.0) == pytest.approx(0.0)
    # inv(20°) = 0.014904 (standard tables)
    assert involute(math.radians(20)) == pytest.approx(0.0149044, abs=1e-7)


def test_involute_profile_starts_on_base_and_ends_on_tip():
    g = SpurGear(24, 3.0)
    x, y = g.involute_profile(100)
    r = np.hypot(x, y)
    assert r[0] == pytest.approx(g.base_radius)
    assert r[-1] == pytest.approx(g.outside_diameter / 2)
    assert np.all(np.diff(r) > 0)


def test_outline_radii_bounded_by_root_and_tip():
    g = SpurGear(17, 1.5)
    x, y = g.outline()
    r = np.hypot(x, y)
    assert r.min() == pytest.approx(min(g.root_diameter, g.base_diameter) / 2)
    assert r.max() == pytest.approx(g.outside_diameter / 2)


def test_undercut_limit_20_degrees():
    assert undercut_limit(20.0) == pytest.approx(2 / math.sin(math.radians(20)) ** 2)
    assert undercut_limit(20.0) == pytest.approx(17.0973, abs=1e-4)
    assert min_teeth_no_undercut(20.0) == 18
    assert min_teeth_no_undercut(14.5) == 32
    assert SpurGear(12, 1.0).has_undercut()
    assert not SpurGear(18, 1.0).has_undercut()


def test_center_distance_and_mesh_check():
    assert center_distance(SpurGear(20, 2.5), SpurGear(45, 2.5)) == pytest.approx(81.25)
    with pytest.raises(ValueError):
        center_distance(SpurGear(20, 2.0), SpurGear(40, 2.5))
    with pytest.raises(ValueError):
        GearStage(SpurGear(20, 2.0, 20.0), SpurGear(40, 2.0, 25.0))


def test_contact_ratio_matches_hand_calculation():
    m, n1, n2, phi = 2.0, 20, 60, math.radians(20)
    ra1, ra2 = m * (n1 + 2) / 2, m * (n2 + 2) / 2
    rb1, rb2 = m * n1 / 2 * math.cos(phi), m * n2 / 2 * math.cos(phi)
    C = m * (n1 + n2) / 2
    expected = (math.sqrt(ra1**2 - rb1**2) + math.sqrt(ra2**2 - rb2**2) - C * math.sin(phi)) / (
        math.pi * m * math.cos(phi))
    cr = contact_ratio(SpurGear(n1, m), SpurGear(n2, m))
    assert cr == pytest.approx(expected)
    assert 1.6 < cr < 1.7


def test_exact_gear_ratio_speed_and_torque():
    assert gear_ratio(20, 60) == 3.0
    assert output_speed(1500.0, 20, 60) == pytest.approx(500.0)
    assert output_torque(12.0, 20, 60) == pytest.approx(36.0)
    assert output_torque(12.0, 20, 60, efficiency=0.95) == pytest.approx(34.2)
    with pytest.raises(ValueError):
        output_torque(12.0, 20, 60, efficiency=1.2)


def test_pitch_line_velocity_equal_on_both_gears():
    g1, g2 = SpurGear(18, 3.0), SpurGear(54, 3.0)
    n1 = 1200.0
    n2 = output_speed(n1, g1.teeth, g2.teeth)
    v1, v2 = pitch_line_velocity(g1, n1), pitch_line_velocity(g2, n2)
    assert v1 == pytest.approx(math.pi * 0.054 * n1 / 60)    # 3.393 m/s
    assert v1 == pytest.approx(v2)


def test_compound_train_ratio_is_product_of_stage_ratios():
    train = GearTrain.from_teeth([(20, 60), (18, 54), (15, 45)], module=[2.0, 2.5, 3.0])
    assert train.ratio == pytest.approx(27.0)
    res = train.solve(input_rpm=2700.0, input_torque=5.0)
    assert res.output.rpm == pytest.approx(100.0)
    assert [s.direction for s in res.shafts] == [1, -1, 1, -1]
    assert res.center_distances == pytest.approx((80.0, 90.0, 90.0))


def test_compound_train_torque_and_power_with_efficiency():
    eff = 0.97
    train = GearTrain.from_teeth([(20, 60), (18, 54)], module=2.0, efficiency=eff)
    res = train.solve(input_rpm=1800.0, input_torque=10.0)
    assert res.overall_efficiency == pytest.approx(eff**2)
    assert res.output.torque == pytest.approx(10.0 * 9.0 * eff**2)
    assert res.output.power == pytest.approx(res.input.power * eff**2)
    assert res.input.power == pytest.approx(shaft_power(10.0, 1800.0))
    assert res.power_loss == pytest.approx(res.input.power * (1 - eff**2))


def test_lossless_train_conserves_power():
    train = GearTrain.from_teeth([(17, 41), (23, 29)], module=1.25, efficiency=1.0)
    res = train.solve(997.0, 3.3)
    for s in res.shafts:
        assert s.power == pytest.approx(res.input.power)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        SpurGear(2, 1.0)
    with pytest.raises(ValueError):
        SpurGear(20, -1.0)
    with pytest.raises(ValueError):
        GearTrain([])
    with pytest.raises(ValueError):
        GearTrain.from_teeth([(20, 40)]).solve(-10, 1)
