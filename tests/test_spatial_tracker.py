"""Unit tests for 5v5 YOLOv8 spatial tracking, affine camera-shake compensation, and VFX occlusion recovery."""

from onmyoji_helper.vision.spatial_tracker import StateParser

MY_DRAFT = ["離", "百羽", "酒吞", "SP吸", "SP貓"]
OPP_DRAFT = ["神", "SP06", "石", "連", "SP熊"]


def _make_initial_boxes(w: int = 1136, h: int = 640) -> list[dict[str, float | int]]:
    opp_xs = [0.48, 0.57, 0.66, 0.75, 0.84]
    my_xs = [0.130, 0.315, 0.495, 0.665, 0.835]
    boxes: list[dict[str, float | int]] = []
    for rx in opp_xs:
        boxes.append({"cls": 0, "cx": w * rx, "cy": h * 0.30})
    for rx in my_xs:
        boxes.append({"cls": 1, "cx": w * rx, "cy": h * 0.62})
    return boxes


def test_enemy_and_ally_occlusion_grace_preserves_nonzero_coordinates() -> None:
    parser = StateParser()
    init_boxes = _make_initial_boxes(1136, 640)

    my_s, opp_s = parser.parse_frame(MY_DRAFT, OPP_DRAFT, init_boxes, 1136, 640, now=100.0)
    assert all(v["alive"] and v["pos"] != (0, 0) for v in opp_s.values())
    assert all(v["alive"] and v["pos"] != (0, 0) for v in my_s.values())
    slot2_initial_pos = opp_s["Slot 2"]["pos"]

    # Simulate ultimate VFX completely occluding Enemy Slot 2 (0.66 * 1136) for 1.8s (< 3.5s grace)
    occluded_boxes = [b for b in init_boxes if not (b["cls"] == 0 and abs(float(b["cx"]) - 1136 * 0.66) < 5)]
    _, opp_during_vfx = parser.parse_frame(MY_DRAFT, OPP_DRAFT, occluded_boxes, 1136, 640, now=101.8)

    assert opp_during_vfx["Slot 2"]["alive"] is True
    # Regression assertion: occluded enemy unit MUST retain valid non-zero coordinates!
    assert opp_during_vfx["Slot 2"]["pos"] != (0, 0)
    assert abs(opp_during_vfx["Slot 2"]["pos"][0] - slot2_initial_pos[0]) <= 3

    # After 4.0s (> 3.5s grace), genuinely defeated unit transitions to alive=False
    _, opp_after_death = parser.parse_frame(MY_DRAFT, OPP_DRAFT, occluded_boxes, 1136, 640, now=104.2)
    assert opp_after_death["Slot 2"]["alive"] is False


def test_affine_camera_pan_and_live_window_resize_rescaling() -> None:
    parser = StateParser()
    base_boxes = _make_initial_boxes(1136, 640)
    parser.parse_frame(MY_DRAFT, OPP_DRAFT, base_boxes, 1136, 640, now=10.0)

    # Shift 4 visible enemy boxes by +22px X, -12px Y while Slot 1 is occluded -> affine predicts Slot 1!
    panned_boxes = []
    for b in base_boxes:
        if b["cls"] == 0 and abs(float(b["cx"]) - 1136 * 0.75) < 5:
            continue  # Occlude Enemy Slot 1
        dx = 22.0 if b["cls"] == 0 else 0.0
        dy = -12.0 if b["cls"] == 0 else 0.0
        panned_boxes.append({"cls": b["cls"], "cx": float(b["cx"]) + dx, "cy": float(b["cy"]) + dy})

    _, opp_panned = parser.parse_frame(MY_DRAFT, OPP_DRAFT, panned_boxes, 1136, 640, now=10.5)
    expected_x = int(round(1136 * 0.75 + 22.0))
    assert opp_panned["Slot 1"]["alive"] is True
    assert abs(opp_panned["Slot 1"]["pos"][0] - expected_x) <= 4

    # Live window resize 1.5x (1704x960) proportionally rescales stored baselines
    resized_boxes = _make_initial_boxes(1704, 960)
    my_res, opp_res = parser.parse_frame(MY_DRAFT, OPP_DRAFT, resized_boxes, 1704, 960, now=11.0)
    assert parser.baseline_w == 1704 and parser.baseline_h == 960
    assert all(v["alive"] for v in opp_res.values())
    assert all(v["alive"] for v in my_res.values())


def test_enemy_edge_slots_perspective_zoom_and_dynamic_missing_edge_backfill() -> None:
    parser = StateParser()
    w, h = 1280, 720

    # 1. Battle entry frame only detects middle 3 enemies (Slot 3, Slot 2, Slot 1); outer Slot 5 & Slot 4 occluded!
    partial_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.57, 0.66, 0.75)
    ]
    _, opp_partial = parser.parse_frame(MY_DRAFT, OPP_DRAFT, partial_boxes, w, h, now=1.0)
    assert opp_partial["Slot 3"]["alive"] and opp_partial["Slot 2"]["alive"] and opp_partial["Slot 1"]["alive"]
    assert not opp_partial["Slot 5"]["alive"] and not opp_partial["Slot 4"]["alive"]

    # 2a. Next frame: only 4 boxes visible — far-left Slot 5 appears at x=0.25*w while Slot 4 is still occluded
    backfill_left_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.25, 0.57, 0.66, 0.75)
    ]
    _, opp_left_filled = parser.parse_frame(MY_DRAFT, OPP_DRAFT, backfill_left_boxes, w, h, now=1.2)
    assert opp_left_filled["Slot 5"]["alive"] is True and opp_left_filled["Slot 5"]["pos"] != (0, 0)
    assert not opp_left_filled["Slot 4"]["alive"]

    # 2b. Following frame: Slot 2 briefly occluded while far-right Slot 4 appears at x=0.95*w (near action bar)
    backfill_right_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * r, "cy": h * 0.30} for r in (0.25, 0.57, 0.75, 0.95)
    ]
    _, opp_full = parser.parse_frame(MY_DRAFT, OPP_DRAFT, backfill_right_boxes, w, h, now=1.4)
    assert all(v["alive"] and v["pos"] != (0, 0) for v in opp_full.values())
    assert parser.is_opp_baseline_set is True

    # 3. Camera push-in causes wider perspective spread on outer edge slots (-95px left, +20px right > old 0.06*w=76px!)
    #    even when 1 middle unit (Slot 2) is past grace at t=6.0s -> outer edge slots MUST NOT drop!
    zoomed_four_boxes: list[dict[str, float | int]] = [
        {"cls": 0, "cx": w * 0.25 - 95.0, "cy": h * 0.29},
        {"cls": 0, "cx": w * 0.57 - 18.0, "cy": h * 0.30},
        {"cls": 0, "cx": w * 0.75 + 15.0, "cy": h * 0.30},
        {"cls": 0, "cx": w * 0.95 + 20.0, "cy": h * 0.31},
    ]
    _, opp_zoomed = parser.parse_frame(MY_DRAFT, OPP_DRAFT, zoomed_four_boxes, w, h, now=6.0)
    assert opp_zoomed["Slot 5"]["alive"] is True and opp_zoomed["Slot 5"]["pos"] != (0, 0)
    assert opp_zoomed["Slot 4"]["alive"] is True and opp_zoomed["Slot 4"]["pos"] != (0, 0)


def test_ally_perspective_refresh_dash_outlier_guard_and_partial_camp_rigid_pan() -> None:
    """Verifies anti-drift tracking fixes:
    1. Ally 5-unit baseline refreshes cleanly across wide -> zoomed camera transitions.
    2. Mid-dash attack animations (vertical outlier) never corrupt canonical baselines.
    3. Rigid ±145 px camera pans with `< 5` alive units preserve exact slot identities (zero off-by-one swap).
    """
    parser = StateParser()
    w, h = 1280, 720

    # 1. Canonical wide formation lock
    wide_opp = [(w * r, h * 0.36) for r in (0.31, 0.40, 0.50, 0.60, 0.69)]
    wide_my = [(w * r, h * 0.68) for r in (0.14, 0.33, 0.50, 0.66, 0.85)]
    boxes_init = [{"cls": 0, "cx": x, "cy": y} for x, y in wide_opp] + [
        {"cls": 1, "cx": x, "cy": y} for x, y in wide_my
    ]
    my_s, opp_s = parser.parse_frame(MY_DRAFT, OPP_DRAFT, boxes_init, w, h, now=1.0)
    assert all(v["alive"] for v in my_s.values()) and all(v["alive"] for v in opp_s.values())

    # 2. Zoomed ally camera angle (Slot 4 shifts +165px right, Slot 5 shifts -140px left) -> MUST refresh cleanly!
    zoomed_my = [(w * r, h * 0.76) for r in (0.27, 0.39, 0.51, 0.62, 0.74)]
    boxes_zoomed = [{"cls": 0, "cx": x, "cy": y} for x, y in wide_opp] + [
        {"cls": 1, "cx": x, "cy": y} for x, y in zoomed_my
    ]
    my_z, _ = parser.parse_frame(MY_DRAFT, OPP_DRAFT, boxes_zoomed, w, h, now=1.4)
    assert abs(my_z["Slot 4"]["pos"][0] - (w * 0.27)) <= 4
    assert abs(my_z["Slot 5"]["pos"][0] - (w * 0.74)) <= 4
    assert abs(parser.baseline_my["Slot 4"][0] - (w * 0.27)) <= 2.0

    # 3. Mid-dash attack frame: Enemy Slot 2 dashes down to y=0.66h (y_span=0.30h > 0.26h) -> MUST NOT overwrite baseline_opp!
    dash_opp = list(wide_opp)
    dash_opp[2] = (w * 0.52, h * 0.66)
    boxes_dash = [{"cls": 0, "cx": x, "cy": y} for x, y in dash_opp] + [
        {"cls": 1, "cx": x, "cy": y} for x, y in zoomed_my
    ]
    parser.parse_frame(MY_DRAFT, OPP_DRAFT, boxes_dash, w, h, now=1.8)
    assert abs(parser.baseline_opp["Slot 2"][1] - (h * 0.36)) <= 2.0

    # 4. Mid-battle 4v4 (Enemy Slot 4 & Ally Slot 5 defeated > 3.5s ago) + sudden +145px camera pan!
    #    Rigid shift pre-alignment + order-preserving DP MUST keep every surviving unit locked with zero slot swap!
    ko_boxes = [{"cls": 0, "cx": x, "cy": y} for x, y in wide_opp[:4]] + [
        {"cls": 1, "cx": x, "cy": y} for x, y in zoomed_my[:4]
    ]
    parser.parse_frame(MY_DRAFT, OPP_DRAFT, ko_boxes, w, h, now=6.0)

    pan_dx, pan_dy = 145.0, -24.0
    panned_4v4 = [{"cls": 0, "cx": x + pan_dx, "cy": y + pan_dy} for x, y in wide_opp[:4]] + [
        {"cls": 1, "cx": x + pan_dx, "cy": y + pan_dy} for x, y in zoomed_my[:4]
    ]
    my_pan, opp_pan = parser.parse_frame(MY_DRAFT, OPP_DRAFT, panned_4v4, w, h, now=6.3)
    assert opp_pan["Slot 5"]["alive"] and abs(opp_pan["Slot 5"]["pos"][0] - (wide_opp[0][0] + pan_dx)) <= 12
    assert opp_pan["Slot 1"]["alive"] and abs(opp_pan["Slot 1"]["pos"][0] - (wide_opp[3][0] + pan_dx)) <= 12
    assert not opp_pan["Slot 4"]["alive"]
    assert my_pan["Slot 4"]["alive"] and abs(my_pan["Slot 4"]["pos"][0] - (zoomed_my[0][0] + pan_dx)) <= 12
    assert my_pan["Slot 3"]["alive"] and abs(my_pan["Slot 3"]["pos"][0] - (zoomed_my[3][0] + pan_dx)) <= 12
    assert not my_pan["Slot 5"]["alive"]


def test_spatial_tracker_p0_uniform_dp_revival_and_summon_guard() -> None:
    """BUG-P0-5: Uniform DP skip cost avoids outer-slot bias, revived/occluded unit is re-acquired,
    and clustered summon + 4 allies never overwrites canonical 5-unit baseline."""
    parser = StateParser()
    w, h = 1280, 720
    # Symmetrical distance test: slot 'Slot 2' (tx=0.50w, radius=0.075w) vs 'Slot 4' (tx=0.60w, radius=0.115w)
    # Box sits at 0.53w -> 38.4px from Slot 2 vs 89.6px from Slot 4 -> Slot 2 MUST win!
    slot_targets = [
        ("Slot 2", w * 0.50, h * 0.30, w * 0.075, True),
        ("Slot 4", w * 0.60, h * 0.30, w * 0.115, True),
    ]
    matches = parser._solve_order_preserving_assignment(
        slot_targets, [{"cx": w * 0.53, "cy": h * 0.30}]
    )
    assert matches and matches[0][0] == "Slot 2"

    # Full 5v5 lock -> Enemy Slot 2 KO past grace (>3.5s) -> Summon + 4 enemies stays rejected -> Revived Slot 2 re-acquired!
    opp_pts = [(w * r, h * 0.30) for r in (0.30, 0.42, 0.54, 0.66, 0.78)]
    my_pts = [(w * r, h * 0.63) for r in (0.14, 0.32, 0.50, 0.67, 0.84)]
    full_boxes = [{"cls": 0, "cx": x, "cy": y} for x, y in opp_pts] + [
        {"cls": 1, "cx": x, "cy": y} for x, y in my_pts
    ]
    parser.parse_frame(MY_DRAFT, OPP_DRAFT, full_boxes, w, h, now=10.0)

    ko_boxes = [
        b
        for b in full_boxes
        if not (b["cls"] == 0 and abs(float(b["cx"]) - opp_pts[2][0]) < 5.0)
    ]
    _, opp_ko = parser.parse_frame(MY_DRAFT, OPP_DRAFT, ko_boxes, w, h, now=14.0)
    assert opp_ko["Slot 2"]["alive"] is False

    # Clustered summon beside Slot 5 creates uneven X-gap ratio > 2.8x -> MUST NOT refresh baseline_opp!
    summon_boxes = [
        {"cls": 0, "cx": opp_pts[0][0], "cy": opp_pts[0][1]},
        {"cls": 0, "cx": opp_pts[0][0] + w * 0.038, "cy": opp_pts[0][1]},
        {"cls": 0, "cx": opp_pts[1][0], "cy": opp_pts[1][1]},
        {"cls": 0, "cx": opp_pts[3][0], "cy": opp_pts[3][1]},
        {"cls": 0, "cx": opp_pts[4][0], "cy": opp_pts[4][1]},
    ] + [{"cls": 1, "cx": x, "cy": y} for x, y in my_pts]
    parser.parse_frame(MY_DRAFT, OPP_DRAFT, summon_boxes, w, h, now=14.5)
    assert abs(parser.baseline_opp["Slot 3"][0] - opp_pts[1][0]) <= 2.0

    # Enemy Slot 2 is revived at its anchor -> Pass 2 re-acquires alive=True!
    _, opp_revived = parser.parse_frame(MY_DRAFT, OPP_DRAFT, full_boxes, w, h, now=15.0)
    assert opp_revived["Slot 2"]["alive"] is True
    assert abs(opp_revived["Slot 2"]["pos"][0] - opp_pts[2][0]) <= 5

