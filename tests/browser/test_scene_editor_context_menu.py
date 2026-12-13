# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Optional native WebGL regression: HERMES_BROWSER_TESTS=1 pytest tests/browser."""

import os
from io import BytesIO
from pathlib import Path
import re
import socket
from threading import Event
import zipfile

import pytest
import numpy as np

pn = pytest.importorskip("panel")
playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from mmWaveRadar.gui.assembly import AppBuilder
from mmWaveRadar.geometry import rotation_matrix

pytestmark = pytest.mark.skipif(
    os.environ.get("HERMES_BROWSER_TESTS") != "1",
    reason="Set HERMES_BROWSER_TESTS=1 to run Chromium UI checks",
)

FIND_EDITOR_PLOT = """() => {
  const find = root => {
    const direct = root.querySelector?.('.js-plotly-plot')
    if (direct?.data?.some(t => t.meta?.editor_kind)) return direct
    for (const node of root.querySelectorAll?.('*') ?? []) {
      if (node.shadowRoot) { const plot = find(node.shadowRoot); if (plot) return plot }
    }
    return null
  }
  window.editorPlot = find(document)
  return editorPlot?._fullLayout != null
}"""


def hover_target(page, box, kind, x_fraction, y_fraction):
    """Find a native WebGL hit near the expected projection, allowing pixel rounding."""
    offsets = (0, 6, -6, 12, -12, 18, -18, 24, -24)
    for dy in offsets:
        for dx in offsets:
            x = box["x"] + x_fraction * box["width"] + dx
            y = box["y"] + y_fraction * box["height"] + dy
            page.evaluate("window.hovered = null")
            page.mouse.move(x, y)
            page.wait_for_timeout(50)
            target = page.evaluate("window.hovered")
            if target and target.get("editor_kind") == kind:
                return x, y, target
    raise AssertionError(f"Could not hit the visible {kind} with a native mouse pointer")


def luminance(color):
    channels = [int(value) / 255 for value in re.findall(r"\d+", color)[:3]]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def project_point(page, point):
    return page.evaluate(
        """point => {
      window.projectEditorPoint = point => {
        const s = editorPlot._fullLayout.scene._scene, gl = s.glplot
        let p = [...point.map((v, i) => v * s.dataScale[i]), 1]
        for (const matrix of [gl.cameraParams.model, gl.cameraParams.view, gl.cameraParams.projection]) {
            p = [0,1,2,3].map(row => p.reduce((sum,v,col) => sum + matrix[col*4+row]*v, 0))
        }
        const b = gl.canvas.getBoundingClientRect()
        return [b.left + (p[0]/p[3]+1)*b.width/2, b.top + (1-p[1]/p[3])*b.height/2]
      }
      return projectEditorPoint(point)
    }""",
        point,
    )


def hover_radar_point(page, point, axis=None):
    x, y = project_point(page, point)
    for dx, dy in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3), (6, 0), (-6, 0)):
        page.evaluate("window.hovered = null")
        page.mouse.move(x + dx, y + dy)
        page.wait_for_timeout(50)
        hit = page.evaluate("window.hovered")
        if hit and hit.get("editor_kind") == "radar" and hit.get("move_axis") == axis:
            return x + dx, y + dy
    raise AssertionError(f"Could not hit radar move handle {axis}")


def wait_canvas(page, condition):
    page.wait_for_function(
        """condition => {
        const model = [...Bokeh.documents[0]._all_models.values()].find(m => m.radar_pose?.key != null)
        return model != null && new Function('model', 'return ' + condition)(model)
    }""",
        arg=condition,
    )


def wait_radar_pose(page, position, orientation=(0, 0, 0)):
    origin = np.asarray(position, dtype=float)
    rotation = rotation_matrix(orientation, degrees=True)
    expected = {
        "Radar": origin.tolist(),
        "Radar boresight": (origin + rotation @ [0.55, 0, 0]).tolist(),
        "Radar up": (origin + rotation @ [0, 0, 0.25]).tolist(),
    }
    page.wait_for_function(
        """({points, axes}) => Object.entries(points).every(([name, point]) => {
        const t = editorPlot.data.find(t => t.name === name)
        if (t == null) return false
        const i = name === 'Radar' ? 0 : 1
        return [t.x[i], t.y[i], t.z[i]].every((value, axis) => Math.abs(value - point[axis]) < 1e-8)
    }) && axes.every((direction, axis) => {
        const t = editorPlot.data.find(t => t.meta?.move_axis === axis)
        if (t == null) return false
        const delta = [t.x[1] - t.x[0], t.y[1] - t.y[0], t.z[1] - t.z[0]]
        const length = Math.hypot(...delta)
        return length > 0 && delta.every((value, i) => Math.abs(value / length - direction[i]) < 1e-8)
            && t.text[1].includes('+' + 'XYZ'[axis])
    })""",
        arg={"points": expected, "axes": rotation.T.tolist()},
    )
    page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )


def open_radar_sections(menu, *, coordinates=False, hardware=False):
    if coordinates and not menu.get_by_label("Room X [m]", exact=True).is_visible():
        menu.get_by_text("Exact coordinates & 3D drag", exact=True).click()
    if hardware and not menu.get_by_label("Hardware preset", exact=True).is_visible():
        menu.get_by_text("Name and hardware", exact=True).click()


def edit_radar_live_and_check_docked_panel(page, menu, initial_size):
    open_radar_sections(menu, coordinates=True)
    page.wait_for_function(
        "width => editorPlot._fullLayout.width === width - 346",
        arg=initial_size[0],
    )
    plot_bounds = page.get_by_role("region", name="Scene viewport").bounding_box()
    menu_bounds = menu.bounding_box()
    assert plot_bounds["x"] + plot_bounds["width"] <= menu_bounds["x"]
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    floor = page.evaluate("""() => {
        const t = editorPlot.data.find(t => t.name === 'Floor')
        return [Array.from(t.x), Array.from(t.y), Array.from(t.z)]
    }""")
    room_point = np.asarray(floor)[:, 0].tolist()
    room_screen = project_point(page, room_point)
    ranges = page.evaluate(
        "['xaxis', 'yaxis', 'zaxis'].map(axis => editorPlot.layout.scene[axis].range)"
    )
    page.evaluate("window.editorSizes = []")
    x = menu.get_by_label("Room X [m]", exact=True)
    x.fill("")
    x.press_sequentially("1.5", delay=100)
    # No blur, Tab, Enter, or Save: the radar moves while the input retains focus.
    wait_canvas(page, "model.radar_pose.position_m[0] === 1.5")
    wait_radar_pose(page, [1.5, 0, 0])
    expect(x).to_be_focused()
    expect(menu).to_be_visible()
    moved_floor = page.evaluate("""() => {
        const t = editorPlot.data.find(t => t.name === 'Floor')
        return [Array.from(t.x), Array.from(t.y), Array.from(t.z)]
    }""")
    np.testing.assert_allclose(moved_floor, floor)
    orientation = [0, 0, 0]
    for label, field, value in (
        ("Yaw [deg]", 0, 30),
        ("Pitch [deg]", 1, -10),
        ("Roll [deg]", 2, 8),
    ):
        widget = menu.get_by_label(label, exact=True)
        widget.fill(str(value))
        wait_canvas(page, f"model.radar_pose.orientation_deg[{field}] === {value}")
        orientation[field] = value
        wait_radar_pose(page, [1.5, 0, 0], orientation)
        expect(widget).to_be_focused()
        expect(menu).to_be_visible()
    np.testing.assert_allclose(
        [menu.bounding_box()[key] for key in ("x", "y", "width", "height")],
        [menu_bounds[key] for key in ("x", "y", "width", "height")],
        atol=1,
    )
    np.testing.assert_allclose(project_point(page, room_point), room_screen, atol=1e-7)
    assert (
        page.evaluate(
            "['xaxis', 'yaxis', 'zaxis'].map(axis => editorPlot.layout.scene[axis].range)"
        )
        == ranges
    )
    radar_screen = project_point(page, [1.5, 0, 0])
    assert radar_screen[0] < menu_bounds["x"]
    current_camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current_camera[component] == pytest.approx(camera[component], abs=1e-8)
    assert {tuple(size) for size in page.evaluate("window.editorSizes")} == {
        (initial_size[0] - 346, initial_size[1]),
    }
    # Restore the initial pose for the subsequent native dragging checks.
    for label in ("Room X [m]", "Yaw [deg]", "Pitch [deg]", "Roll [deg]"):
        menu.get_by_label(label, exact=True).fill("0")
    wait_canvas(
        page,
        "[...model.radar_pose.position_m, ...model.radar_pose.orientation_deg].every(v => v === 0)",
    )
    wait_radar_pose(page, [0, 0, 0])


def check_narrow_radar_panel(page, menu, initial_size, tmp_path):
    page.set_viewport_size({"width": 700, "height": 1300})
    page.wait_for_function("""() => editorPlot._fullLayout.height === 380
        && editorPlot.getBoundingClientRect().height === 380""")
    plot_bounds = page.get_by_role("region", name="Scene viewport").bounding_box()
    menu_bounds = menu.bounding_box()
    assert plot_bounds["y"] + plot_bounds["height"] <= menu_bounds["y"]
    radar = project_point(page, [0, 0, 0])
    assert plot_bounds["x"] <= radar[0] <= plot_bounds["x"] + plot_bounds["width"]
    assert plot_bounds["y"] <= radar[1] <= plot_bounds["y"] + plot_bounds["height"]
    page.evaluate("window.editorSizes = []")
    z = menu.get_by_label("Room Z [m]", exact=True)
    z.fill("")
    z.press_sequentially("-0.25", delay=100)
    wait_canvas(page, "model.radar_pose.position_m[2] === -0.25")
    expect(z).to_be_focused()
    expect(z).to_have_value("-0.25")
    wait_radar_pose(page, [0, 0, -0.25])
    assert {size[1] for size in page.evaluate("window.editorSizes")} == {380}
    assert page.evaluate("editorPlot.getBoundingClientRect().height") == 380
    radar = project_point(page, [0, 0, -0.25])
    assert plot_bounds["y"] <= radar[1] <= plot_bounds["y"] + plot_bounds["height"]
    page.screenshot(path=str(tmp_path / "radar-menu-narrow.png"))
    z.fill("0")
    wait_canvas(page, "model.radar_pose.position_m[2] === 0")
    wait_radar_pose(page, [0, 0, 0])
    page.keyboard.press("Escape")
    expect(menu).to_be_hidden()
    page.set_viewport_size({"width": 1400, "height": 1300})
    page.wait_for_function(
        "size => editorPlot._fullLayout.width === size[0] && editorPlot._fullLayout.height === size[1]",
        arg=initial_size,
    )
    page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )


def drag_radar_and_check_frame(page, editor, tmp_path):
    source = bytes(editor.project.scene_xml)
    floor = next(t for t in editor.preview.object.data if t.name == "Floor")
    original_floor = np.column_stack((floor.x, floor.y, floor.z)).copy()
    full_width = page.evaluate("editorPlot._fullLayout.width")
    page.get_by_role("button", name="Place radar", exact=True).click()
    menu = page.get_by_role("dialog", name="Scene object properties")
    open_radar_sections(menu, coordinates=True)
    move = menu.get_by_role("button", name="Drag radar in 3D", exact=True)
    move.click()
    wait_canvas(page, "model.move_mode === true")
    page.wait_for_function("width => editorPlot._fullLayout.width === width-346", arg=full_width)
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    room_screen = project_point(page, original_floor[0].tolist())
    original_pose = np.asarray(editor.project.radar.position_m)
    x, y = hover_radar_point(page, original_pose.tolist())
    page.mouse.down()
    wait_canvas(page, "model.dragging === true")
    page.mouse.move(x + 40, y - 15, steps=6)
    ghost = page.get_by_role("img", name="Proposed radar position")
    expect(ghost).to_be_visible()
    np.testing.assert_allclose(editor.project.radar.position_m, original_pose)
    page.screenshot(path=str(tmp_path / "radar-drag-preview.png"))
    page.mouse.up()
    wait_canvas(page, "model.radar_drag_result?.ok === true && model.dragging === false")
    placed = np.asarray(editor.project.radar.position_m)
    assert np.linalg.norm(placed - original_pose) > 0.05
    assert placed[2] == pytest.approx(original_pose[2], abs=1e-10)
    wait_radar_pose(page, placed)

    # Local-axis dragging and orientation edits remain available under Advanced.
    for label, value in (("Yaw [deg]", 90), ("Pitch [deg]", 20), ("Roll [deg]", 10)):
        menu.get_by_label(label, exact=True).fill(str(value))
    wait_radar_pose(page, placed, [90, 20, 10])
    rotation = rotation_matrix((90, 20, 10), degrees=True)
    for axis in range(3):
        endpoint = page.evaluate(
            """axis => {
            const t=editorPlot.data.find(t=>t.meta?.move_axis===axis)
            return [t.x[1],t.y[1],t.z[1]]
        }""",
            axis,
        )
        x, y = hover_radar_point(page, endpoint, axis=axis)
        end = project_point(page, (np.asarray(endpoint) + 0.18 * rotation[:, axis]).tolist())
        sequence = editor.canvas.radar_drag_result["sequence"]
        page.mouse.down()
        page.mouse.move(*end, steps=6)
        page.mouse.up()
        wait_canvas(
            page, f"model.radar_drag_result?.sequence > {sequence} && model.dragging === false"
        )
        current = np.asarray(editor.project.radar.position_m)
        delta = current - placed
        distance = float(delta @ rotation[:, axis])
        assert 0.10 < distance < 0.26
        np.testing.assert_allclose(delta, distance * rotation[:, axis], atol=1e-10)
        placed = current
        wait_radar_pose(page, placed, [90, 20, 10])
        np.testing.assert_allclose(
            project_point(page, original_floor[0].tolist()), room_screen, atol=1e-7
        )
    page.screenshot(path=str(tmp_path / "radar-local-axes.png"))
    current_camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current_camera[component] == pytest.approx(camera[component], abs=1e-8)
    assert bytes(editor.project.scene_xml) == source
    page.get_by_role("button", name="Done", exact=True).click()
    wait_canvas(page, "model.move_mode === false")
    page.wait_for_function("width => editorPlot._fullLayout.width === width", arg=full_width)


def check_apply_scene_state_and_navigation(page, owner, tmp_path):
    expect(page.get_by_text("Bundle Comparison", exact=True)).to_have_count(0)
    apply = page.get_by_role("button", name="Apply scene", exact=True)
    expect(apply).to_be_enabled()
    assert "primary" in apply.get_attribute("class")
    # Applying a scene is also valid before a human motion file is loaded.
    owner["editor"].context.default_amass_motion = None
    apply.click()
    page.get_by_role("heading", name="Dynamic Scenes", exact=True).wait_for()
    page.get_by_text("Scene Editor", exact=True).first.click()
    page.get_by_role("heading", name="Scene Editor", exact=True).wait_for()
    applied = page.get_by_role("button", name="Applied", exact=True)
    expect(applied).to_be_disabled()
    assert "primary" not in applied.get_attribute("class")
    page.screenshot(path=str(tmp_path / "scene-applied.png"))
    original_x = owner["editor"].project.radar.position_m[0]
    page.get_by_role("button", name="Place radar", exact=True).click()
    menu = page.get_by_role("dialog", name="Scene object properties")
    x = menu.get_by_label("Room X [m]", exact=True)
    x.fill(str(original_x + 0.1))
    expect(apply).to_be_enabled()
    assert "primary" in apply.get_attribute("class")
    x.fill(str(original_x))
    expect(applied).to_be_disabled()
    assert "primary" not in applied.get_attribute("class")
    page.keyboard.press("Escape")
    # A pre-removal Scene Editor index must restore the new Scene Editor page.
    page.evaluate("""() => {
        const key = 'hermes.gui-session.v1'
        const saved = JSON.parse(sessionStorage.getItem(key))
        delete saved.top_page
        saved.top_tab = 3
        sessionStorage.setItem(key, JSON.stringify(saved))
    }""")
    page.reload(wait_until="domcontentloaded")
    page.get_by_role("heading", name="Scene Editor", exact=True).wait_for()
    expect(page.get_by_text("Bundle Comparison", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Applied", exact=True)).to_be_disabled()


@pytest.mark.parametrize("theme", ["dark", "default"])
def test_canvas_material_and_radar_menus_with_native_pointer_events(tmp_path, theme):
    owner = {}

    def application():
        builder = AppBuilder()
        builder.build()
        editor = builder.context.scene_editor
        builder.context.tabs.active = 2
        owner["editor"] = editor
        return builder.context.template

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = pn.serve(
        application,
        address="127.0.0.1",
        port=port,
        threaded=True,
        show=False,
        verbose=False,
    )
    try:
        with playwright.sync_playwright() as runtime:
            if not Path(runtime.chromium.executable_path).is_file():
                pytest.skip("Playwright Chromium is not installed")
            browser = runtime.chromium.launch(
                headless=True,
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                page = browser.new_page(viewport={"width": 1400, "height": 1300})
                page.set_default_timeout(15000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://localhost:{port}/?theme={theme}", wait_until="domcontentloaded")
                page.get_by_role("heading", name="Scene Editor", exact=True).wait_for()
                toolbar = page.locator(".scene-editor-toolbar")
                expect(
                    toolbar.get_by_role("button", name="Place radar", exact=True)
                ).to_be_visible()
                expect(toolbar.get_by_text("Drag radar in 3D", exact=True)).to_have_count(0)
                expect(page.get_by_role("button", name="Edit radar", exact=True)).to_have_count(0)
                page.wait_for_function(FIND_EDITOR_PLOT)
                page.wait_for_function("() => editorPlot._fullLayout.height === 720")
                box = page.evaluate("""() => {
                    const b = editorPlot.getBoundingClientRect()
                    editorPlot.on('plotly_hover', e => window.hovered = e.points[0].data.meta)
                    editorPlot.on('plotly_unhover', () => window.hovered = null)
                    window.editorSizes = []
                    editorPlot.on('plotly_afterplot', () => editorSizes.push(
                        [editorPlot._fullLayout.width, editorPlot._fullLayout.height]))
                    return {x: b.x, y: b.y, width: b.width, height: b.height}
                }""")
                initial_size = page.evaluate(
                    "[editorPlot._fullLayout.width, editorPlot._fullLayout.height]"
                )
                initial_camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
                x, y, target = hover_target(page, box, "object", 0.63, 0.45)
                page.mouse.click(x, y)
                expect(page.get_by_role("button", name="Edit selected", exact=True)).to_have_count(
                    0
                )
                page.wait_for_function("() => editorPlot.data.some(t => t.color === '#fbbf24')")
                selected_index = target["object_index"]
                assert owner["editor"].selection == {"kind": "object", "index": selected_index}

                page.mouse.click(x, y, button="right")
                menu = page.get_by_role("dialog", name="Scene object properties")
                expect(menu).to_be_visible()
                page.get_by_label("Radio material", exact=True).select_option(
                    label="Custom parameters"
                )
                epsilon = page.get_by_label("Relative permittivity εr", exact=True)
                expect(epsilon).to_be_visible()
                foreground = page.get_by_text("Relative permittivity εr", exact=True).evaluate(
                    "element => getComputedStyle(element).color"
                )
                background = menu.evaluate("element => getComputedStyle(element).backgroundColor")
                light, dark = sorted((luminance(foreground), luminance(background)), reverse=True)
                assert (light + 0.05) / (dark + 0.05) >= 4.5
                epsilon.fill("4.2")
                epsilon.press("Tab")
                conductivity = page.get_by_label("Conductivity [S/m]", exact=True)
                conductivity.fill("0.04")
                conductivity.press("Tab")
                page.screenshot(path=str(tmp_path / "material-menu.png"))
                page.get_by_role("button", name="Save material", exact=True).click()
                expect(menu).to_be_hidden()
                obj = owner["editor"].project.objects[selected_index]
                assert obj["material"] == "custom"
                assert obj["relative_permittivity"] == 4.2
                assert obj["conductivity"] == 0.04

                page.keyboard.down("Shift")
                page.mouse.click(x, y)
                page.keyboard.up("Shift")
                expect(menu).to_be_visible()
                expect(epsilon).to_have_value("4.2")
                page.keyboard.press("Escape")
                expect(menu).to_be_hidden()

                sizes = page.evaluate("window.editorSizes")
                assert sizes
                assert {tuple(size) for size in sizes} == {tuple(initial_size)}
                rx, ry, _ = hover_target(page, box, "radar", 0.43, 0.655)
                page.mouse.click(rx, ry, button="right")
                expect(menu).to_be_visible()
                open_radar_sections(menu, hardware=True)
                hardware = page.get_by_label("Hardware preset", exact=True)
                expect(hardware).to_be_visible()
                hardware.select_option(label="AWRL6844EVM")
                edit_radar_live_and_check_docked_panel(page, menu, initial_size)
                page.screenshot(path=str(tmp_path / "radar-menu.png"))
                page.get_by_role("button", name="Done", exact=True).click()
                expect(menu).to_be_hidden()
                page.wait_for_function(
                    "width => editorPlot._fullLayout.width === width", arg=initial_size[0]
                )
                assert owner["editor"].project.radar.board_model == "AWRL6844EVM"
                rx, ry = hover_radar_point(page, [0, 0, 0])
                page.mouse.click(rx, ry, button="right")
                expect(menu).to_be_visible()
                expect(hardware).to_have_value("AWRL6844EVM")
                assert owner["editor"].selection == {"kind": "radar"}
                page.keyboard.press("Escape")
                expect(menu).to_be_hidden()
                page.wait_for_function(
                    "width => editorPlot._fullLayout.width === width", arg=initial_size[0]
                )

                current_camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
                for component in ("eye", "center", "up"):
                    assert current_camera[component] == pytest.approx(
                        initial_camera[component], abs=1e-10
                    )

                # The toolbar also exposes an obscured radar without a pixel-perfect hit.
                page.get_by_role("button", name="Place radar", exact=True).click()
                expect(menu).to_be_visible()
                expect(hardware).to_be_visible()
                check_narrow_radar_panel(page, menu, initial_size, tmp_path)

                drag_radar_and_check_frame(page, owner["editor"], tmp_path)

                camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
                box = page.evaluate("() => editorPlot.getBoundingClientRect().toJSON()")
                x, y, _ = hover_target(page, box, "object", 0.63, 0.45)
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(x + 40, y + 25, steps=5)
                page.mouse.up()
                assert page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()") != camera
                assert owner["editor"].selection == {"kind": "radar"}
                check_apply_scene_state_and_navigation(page, owner, tmp_path)
                assert not errors
            finally:
                browser.close()
    finally:
        server.stop()
        server.join(timeout=10)


@pytest.fixture
def editor_browser():
    owner = {}

    def application():
        builder = AppBuilder()
        builder.build()
        owner["editor"] = builder.context.scene_editor
        builder.context.tabs.active = 2
        return builder.context.template

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = pn.serve(
        application,
        address="127.0.0.1",
        port=port,
        threaded=True,
        show=False,
        verbose=False,
    )
    try:
        with playwright.sync_playwright() as runtime:
            if not Path(runtime.chromium.executable_path).is_file():
                pytest.skip("Playwright Chromium is not installed")
            browser = runtime.chromium.launch(
                headless=True,
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                page = browser.new_page(viewport={"width": 1400, "height": 1300})
                page.set_default_timeout(15000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://localhost:{port}/", wait_until="domcontentloaded")
                page.get_by_role("heading", name="Scene Editor", exact=True).wait_for()
                page.wait_for_function(FIND_EDITOR_PLOT)
                page.wait_for_function("() => editorPlot._fullLayout.height === 720")
                page.evaluate("""() => {
                    editorPlot.on('plotly_hover', e => window.hovered = e.points[0].data.meta)
                    editorPlot.on('plotly_unhover', () => window.hovered = null)
                }""")
                yield page, owner
                assert not errors
            finally:
                browser.close()
    finally:
        server.stop()
        server.join(timeout=10)


def _scene_zip_for_reload(prefix, *, wall=True):
    vertices = "0 -2 -1\n5 -2 -1\n5 2 -1\n0 2 -1\n"
    ply = (
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\n"
        "property float y\nproperty float z\nelement face 2\n"
        "property list uchar int vertex_indices\nend_header\n" + vertices + "3 0 1 2\n3 0 2 3\n"
    )
    shapes = [
        f'<shape type="ply" id="{prefix}_floor">'
        '<string name="filename" value="meshes/floor.ply"/>'
        '<ref name="bsdf" id="wood"/></shape>'
    ]
    if wall:
        shapes.append(
            f'<shape type="cube" id="{prefix}_wall">'
            '<transform name="to_world"><scale x=".05" y="2" z="1.5"/>'
            '<translate x="5" y="0" z=".5"/></transform>'
            '<ref name="bsdf" id="wood"/></shape>'
        )
    xml = (
        '<scene version="3.0.0"><bsdf type="itu-radio-material" id="wood">'
        '<string name="type" value="wood"/></bsdf>' + "".join(shapes) + "</scene>"
    )
    output = BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("scene.xml", xml)
        archive.writestr("meshes/floor.ply", ply)
    return output.getvalue()


def test_zoomed_selection_preserves_the_live_camera(editor_browser, tmp_path):
    page, owner = editor_browser
    initial_camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    box = page.evaluate("editorPlot.getBoundingClientRect().toJSON()")
    x, y, _ = hover_target(page, box, "object", 0.63, 0.45)
    page.mouse.move(x, y)
    page.mouse.wheel(0, -70)
    # Wheel events arrive before the WebGL camera has finished moving. Wait
    # beyond the Panel roundtrip to catch an echo of the initial camera too.
    page.wait_for_timeout(500)
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    initial_eye = np.asarray(list(initial_camera["eye"].values()))
    zoomed_eye = np.asarray(list(camera["eye"].values()))
    assert np.linalg.norm(zoomed_eye) < 0.99 * np.linalg.norm(initial_eye)

    x, y, target = hover_target(page, box, "object", 0.63, 0.45)
    page.mouse.click(x, y)
    page.wait_for_function("() => editorPlot.data.some(t => t.color === '#fbbf24')")
    assert owner["editor"].selection == {"kind": "object", "index": target["object_index"]}
    current = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current[component] == pytest.approx(camera[component], abs=1e-8)

    # Orbiting and opening an object's properties should retain that new view.
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 35, y + 20, steps=6)
    page.mouse.up()
    page.wait_for_timeout(300)
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    assert camera["eye"] != pytest.approx(current["eye"], abs=1e-5)
    x, y, _ = hover_target(page, box, "object", 0.63, 0.45)
    page.mouse.click(x, y, button="right")
    expect(page.get_by_role("dialog", name="Scene object properties")).to_be_visible()
    current = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current[component] == pytest.approx(camera[component], abs=1e-8)
    page.screenshot(path=str(tmp_path / "zoomed-scene-selection.png"))


def test_scene_zip_can_be_replaced_and_reopened_without_browser_reload(editor_browser):
    page, owner = editor_browser
    upload = page.locator(".scene-editor-toolbar input[type=file]")
    first = _scene_zip_for_reload("first")
    second = _scene_zip_for_reload("second", wall=False)

    def load(payload, prefix, count):
        revision = owner["editor"].revision
        upload.set_input_files(
            {"name": "room.zip", "mimeType": "application/zip", "buffer": payload}
        )
        page.wait_for_function(
            "prefix => editorPlot.data.some(t => t.hovertemplate?.includes(prefix + '_floor'))",
            arg=prefix,
        )
        expect(upload).to_have_value("")
        assert owner["editor"].revision > revision
        assert len(owner["editor"].project.objects) == count

    load(first, "first", 2)
    load(first, "first", 2)
    load(second, "second", 1)
    load(first, "first", 2)
    upload.set_input_files(
        {"name": "room.zip", "mimeType": "application/zip", "buffer": b"not a ZIP"}
    )
    expect(page.get_by_text("Scene edit failed", exact=False)).to_be_visible()
    expect(upload).to_have_value("")
    load(second, "second", 1)
    box = page.evaluate("editorPlot.getBoundingClientRect().toJSON()")
    x, y, target = hover_target(page, box, "object", 0.55, 0.65)
    page.mouse.click(x, y)
    page.wait_for_function("() => editorPlot.data.some(t => t.color === '#fbbf24')")
    assert owner["editor"].selection == {"kind": "object", "index": target["object_index"]}


def test_typing_offset_room_coordinate_preserves_the_invalid_prefix(editor_browser):
    from mmWaveRadar.scene_editing import SceneProject, RadarPlacement
    from mmWaveRadar.tutorial_support import prepared_room_scene_xml_for_boxes

    page, owner = editor_browser
    xml = prepared_room_scene_xml_for_boxes(
        (
            {"id": "floor", "translate": (12, 0, -1.05), "scale": (2, 2, 0.05)},
            {"id": "back_wall", "translate": (14, 0, 0.5), "scale": (0.05, 2, 1.5)},
            {"id": "left_wall", "translate": (12, -2, 0.5), "scale": (2, 0.05, 1.5)},
            {"id": "right_wall", "translate": (12, 2, 0.5), "scale": (2, 0.05, 1.5)},
        )
    ).encode()
    project = SceneProject.load(xml).with_radar(RadarPlacement("Offset radar", (12, 0, 0)))
    page.locator(".scene-editor-toolbar input[type=file]").set_input_files(
        {
            "name": "offset.zip",
            "mimeType": "application/zip",
            "buffer": project.to_zip().getvalue(),
        }
    )
    wait_canvas(page, "model.radar_pose.position_m[0] === 12")
    page.get_by_role("button", name="Place radar", exact=True).click()
    menu = page.get_by_role("dialog", name="Scene object properties")
    x = menu.get_by_label("Room X [m]", exact=True)
    x.fill("")
    x.press_sequentially("1", delay=100)
    expect(x).to_have_value("1")
    expect(menu.get_by_text("Cannot place", exact=False)).to_be_visible()
    assert owner["editor"].project.radar.position_m[0] == 12
    x.press_sequentially("3", delay=100)
    expect(x).to_have_value("13")
    expect(x).to_be_focused()
    wait_canvas(page, "model.radar_pose.position_m[0] === 13")
    page.get_by_role("button", name="Done", exact=True).click()
    expect(menu).to_be_hidden()
    assert owner["editor"].project.radar.position_m[0] == 13


def test_failed_dynamic_upload_can_reselect_identical_file(editor_browser, monkeypatch):
    from mmWaveRadar.gui import app as gui_app

    page, owner = editor_browser
    owner["editor"].context.default_amass_motion = None
    original = gui_app._load_scene_upload
    calls = []

    def load(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("temporary import disk full")
        return original(*args, **kwargs)

    monkeypatch.setattr(gui_app, "_load_scene_upload", load)
    page.get_by_text("Dynamic Scenes", exact=True).first.click()
    upload = page.get_by_label("Static environment scene (.xml or .zip, optional)", exact=True)
    scene = {
        "name": "room.zip",
        "mimeType": "application/zip",
        "buffer": _scene_zip_for_reload("retry"),
    }
    upload.set_input_files(scene)
    expect(
        page.get_by_text("Dynamic input load failed:", exact=False).locator("..")
    ).to_contain_text("temporary import disk full")
    expect(upload).to_have_value("")
    expect(page.get_by_role("button", name="Retry scene import", exact=True)).to_be_visible()
    upload.set_input_files(scene)
    expect(page.get_by_role("button", name="Retry scene import", exact=True)).to_be_hidden()
    page.wait_for_function("""() => {
        const find = root => {
            for (const plot of root.querySelectorAll?.('.js-plotly-plot') ?? [])
                if (plot.data?.some(t=>t.name === 'Retry Floor')) return true
            for (const node of root.querySelectorAll?.('*') ?? [])
                if (node.shadowRoot && find(node.shadowRoot)) return true
            return false
        }
        return find(document)
    }""")
    assert len(calls) == 2
    assert owner["editor"].context.current_human_room_scene()[1] == "room.zip"

    # A failed replacement also leaves the prepared room picker available.
    upload.set_input_files({**scene, "buffer": b"broken replacement ZIP"})
    retry = page.get_by_role("button", name="Retry scene import", exact=True)
    expect(retry).to_be_visible()
    preset = page.get_by_label("Prepared scene fallback", exact=True)
    preset.select_option(label="Tutorial bedroom")
    expect(retry).to_be_hidden()
    expect(page.get_by_text("Human motion required.", exact=True)).to_be_visible()
    assert owner["editor"].context.current_human_room_scene() == (None, None)


@pytest.mark.parametrize("rejection", ["validation", "busy"])
def test_scene_checkbox_rolls_back_in_browser_after_rejected_activation(
    editor_browser, monkeypatch, rejection
):
    from types import SimpleNamespace
    from mmWaveRadar.experiments import human_room

    page, owner = editor_browser
    editor = owner["editor"]
    c = editor.context
    c.default_amass_motion = None
    attempts = []

    def validate(*args, **kwargs):
        attempts.append(1)
        if rejection == "validation" and len(attempts) == 1:
            raise ValueError("invalid scene")
        return SimpleNamespace()

    monkeypatch.setattr(human_room, "_load_environment_scene", validate)
    page.get_by_text("Dynamic Scenes", exact=True).first.click()
    checkbox = page.get_by_text("Use Scene Editor configuration", exact=True).locator(
        "xpath=preceding-sibling::input[@type='checkbox']"
    )
    upload = page.get_by_label("Static environment scene (.xml or .zip, optional)", exact=True)
    if rejection == "busy":
        # Simulate work starting while the click is already on its way to the server.
        c.gui_activity_state["dynamic"] = True
    checkbox.click()
    expect(checkbox).not_to_be_checked()
    assert not editor.enabled.value
    assert editor.applied is None
    if rejection == "busy":
        expect(upload).to_be_disabled()
        assert not attempts
        c.gui_activity_state["dynamic"] = False
    else:
        assert attempts and "invalid scene" in editor.status.object
        message = page.get_by_text("Could not enable the Scene Editor configuration.", exact=True)
        expect(message).to_be_visible()
        expect(message.locator("..")).to_contain_text("invalid scene")
    checkbox.click()
    expect(checkbox).to_be_checked()
    expect(upload).to_be_disabled()
    expect(page.get_by_text("Human motion required.", exact=True)).to_be_visible()
    assert editor.applied is not None


def test_escape_in_settings_leaves_the_radar_proposal_open(editor_browser):
    page, owner = editor_browser
    editor = owner["editor"]
    page.get_by_role("button", name="Place radar", exact=True).click()
    click_plan_point(page, editor, [2.0, 0.5])
    wait_plan(page, "model.draft.position_m?.length === 3")
    draft = editor._placement_draft
    settings = page.locator(".hermes-icon-settings").get_by_role("button")
    settings.click()
    cancel_settings = page.get_by_role("button", name="Cancel", exact=True).last
    expect(cancel_settings).to_be_visible()
    cancel_settings.press("Escape")
    wait_canvas(page, "model.menu_open === true")
    assert editor._placement_draft is draft
    if cancel_settings.is_visible():
        cancel_settings.press("Enter")
    page.get_by_role("application", name="Radar floor plan", exact=True).press("Escape")
    wait_plan(page, "!model.draft.position_m")
    assert editor._placement_draft is None


def test_scene_editor_remains_responsive_while_packaging_download(editor_browser, monkeypatch):
    from mmWaveRadar.scene_editing import SceneProject

    page, owner = editor_browser
    page.locator(".scene-editor-toolbar input[type=file]").set_input_files(
        {
            "name": "room.zip",
            "mimeType": "application/zip",
            "buffer": _scene_zip_for_reload("download"),
        }
    )
    page.wait_for_function(
        "() => editorPlot.data.some(t=>t.hovertemplate?.includes('download_floor'))"
    )
    started = Event()
    release = Event()
    pack = SceneProject.to_zip

    def delayed_pack(project):
        started.set()
        assert release.wait(20)
        return pack(project)

    monkeypatch.setattr(SceneProject, "to_zip", delayed_pack)
    with page.expect_download() as transfer:
        page.get_by_role("button", name="Download scene and radar", exact=True).click()
        try:
            assert started.wait(5)
            page.get_by_role("button", name="Place radar", exact=True).click()
            expect(page.get_by_role("dialog", name="Scene object properties")).to_be_visible()
            assert owner["editor"].canvas.menu_open
        finally:
            release.set()
    with zipfile.ZipFile(transfer.value.path()) as archive:
        assert "meshes/floor.ply" in archive.namelist()
        assert "radars.json" in archive.namelist()


@pytest.mark.parametrize("mode", ["unportable", "download", "retry"])
def test_dynamic_results_bundle_download_in_the_browser(editor_browser, monkeypatch, mode):
    from types import SimpleNamespace

    from mmWaveRadar.gui import app as gui_app
    from mmWaveRadar.scene_io import SceneExportError

    page, owner = editor_browser
    owner["editor"].context.default_amass_motion = None

    def validate(_source):
        raise SceneExportError("Scene assets must remain within the source directory")

    if mode == "unportable":
        monkeypatch.setattr(gui_app, "validate_scene_export", validate)
    monkeypatch.setattr(
        gui_app,
        "run_human_room_experiment",
        lambda **kwargs: SimpleNamespace(adc=np.zeros((1, 1, 1, 1)), runtime_s=0.1),
    )
    monkeypatch.setattr(
        gui_app, "_human_room_results_view", lambda *a, **k: pn.pane.Markdown("Computed results")
    )
    bundle = b"example bundle from the worker"
    monkeypatch.setattr(gui_app, "_human_room_export", lambda *a, **k: BytesIO(bundle))
    page.get_by_text("Dynamic Scenes", exact=True).first.click()
    page.get_by_role("heading", name="Dynamic Scenes", exact=True).wait_for()
    data = BytesIO()
    vertices = np.asarray([[2.0, -0.1, 0.0], [2.0, 0.1, 0.0], [2.0, 0, 0.5]])
    np.savez(
        data,
        vertices=np.stack((vertices, vertices + [0.1, 0, 0])),
        faces=[[0, 1, 2]],
        times=[0.0, 0.1],
    )
    page.get_by_label("AMASS-like human motion (.npz)", exact=True).set_input_files(
        {"name": "demo.npz", "mimeType": "application/octet-stream", "buffer": data.getvalue()}
    )
    page.wait_for_function("""() => [...Bokeh.documents[0]._all_models.values()].some(
      m=>m.title==='Motion playback' && m.end===1 && !m.disabled)""")
    page.get_by_role("button", name=re.compile(r"\bStart$")).click()
    expect(page.get_by_text("SIMULATION READY", exact=True)).to_be_visible(timeout=15000)
    download = page.get_by_role("button", name="Export loadable bundle")
    if mode == "retry":

        def fail(*_args, **_kwargs):
            raise OSError("scene asset is unavailable")

        monkeypatch.setattr(gui_app, "_human_room_export", fail)
        download.click()
        expect(page.get_by_text("Bundle download failed.", exact=True)).to_be_visible()
        expect(page.get_by_text("scene asset is unavailable", exact=True)).to_be_visible()
        expect(download).to_be_enabled()
        monkeypatch.setattr(gui_app, "_human_room_export", lambda *a, **k: BytesIO(bundle))
    if mode != "unportable":
        with page.expect_download() as transfer:
            download.click()
        assert Path(transfer.value.path()).read_bytes() == bundle
        expect(page.get_by_text("Bundle download failed.", exact=True)).to_be_hidden()
    else:
        expect(page.get_by_text("Bundle export unavailable.", exact=True)).to_be_visible()
        expect(download).to_be_disabled()


def plan_point_pixels(page, editor, point):
    canvas = page.get_by_role("application", name="Radar floor plan", exact=True)
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    lower, upper = np.asarray(editor.placement_area.display_bounds)
    span = np.maximum(0.1, upper - lower)
    width, height = box["width"] - 60, box["height"] - 68
    scale = min(width / span[0], height / span[1])
    center = (lower + upper) / 2
    # Native mouse events use integer CSS pixels; choose the nearest pixel.
    return (
        round(box["x"] + 46 + width / 2 + (point[0] - center[0]) * scale),
        round(box["y"] + 26 + height / 2 - (point[1] - center[1]) * scale),
    )


def click_plan_point(page, editor, point):
    page.mouse.click(*plan_point_pixels(page, editor, point))


def wait_plan(page, expression):
    page.wait_for_function(
        """expression => {
      const model=[...Bokeh.documents[0]._all_models.values()].find(m=>m.area?.triangles && m.radar?.position_m)
      return model && new Function('model','return '+expression)(model)
    }""",
        arg=expression,
    )


def test_floor_plan_places_and_aims_without_moving_the_camera(editor_browser, tmp_path):
    page, owner = editor_browser
    editor = owner["editor"]
    page.get_by_role("button", name="Place radar", exact=True).click()
    menu = page.get_by_role("dialog", name="Scene object properties")
    canvas = page.get_by_role("application", name="Radar floor plan", exact=True)
    expect(canvas).to_be_visible()
    assert not editor.move_radar.value
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    original = editor.project.radar
    click_plan_point(page, editor, [1.0, 0.5])
    wait_plan(page, "model.phase === 'aim'")
    assert editor.project.radar == original
    click_plan_point(page, editor, [1.0, 1.5])
    wait_plan(page, "model.phase === 'ready'")
    height = menu.locator(".scene-radar-height input")
    height.fill("1.5")
    height.press("Tab")
    wait_plan(page, "Math.abs(model.draft.position_m[2]-.465) < 1e-8")
    proposal = editor._placement_draft
    np.testing.assert_allclose(proposal.position_m, [1.0, 0.5, 0.465], atol=0.03)
    assert proposal.orientation_deg[0] == pytest.approx(90, abs=2)
    assert editor.project.radar == original
    page.screenshot(path=str(tmp_path / "floor-plan-preview.png"))
    current = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current[component] == pytest.approx(camera[component], abs=1e-8)
    menu.get_by_role("button", name="Place", exact=True).click()
    wait_radar_pose(page, proposal.position_m, proposal.orientation_deg)
    assert not editor.floor_plan.draft
    assert editor.project.radar == proposal
    menu.get_by_role("button", name="Undo move", exact=True).click()
    wait_radar_pose(page, [0, 0, 0])
    assert editor.project.radar == original

    # The map stays fixed while the user orbits the main 3-D view.
    box = page.evaluate("editorPlot.getBoundingClientRect().toJSON()")
    x, y, _ = hover_target(page, box, "object", 0.63, 0.45)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 30, y + 18, steps=6)
    page.mouse.up()
    page.wait_for_timeout(250)
    assert editor.project.radar == original
    assert page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()") != current
    expect(canvas).to_be_visible()


def test_floor_plan_limits_snapping_and_keyboard_in_a_narrow_window(editor_browser, tmp_path):
    page, owner = editor_browser
    editor = owner["editor"]
    page.get_by_role("button", name="Place radar", exact=True).click()
    menu = page.get_by_role("dialog", name="Scene object properties")
    menu.get_by_role("button", name="Snap to 5 cm grid", exact=True).click()
    wait_plan(page, "model.snap === true")
    click_plan_point(page, editor, [1.0, 0.5])
    wait_plan(page, "model.phase === 'aim'")
    np.testing.assert_allclose(editor.floor_plan.draft["position_m"][:2], [1.0, 0.5])
    canvas = page.get_by_role("application", name="Radar floor plan", exact=True)
    canvas.press("ArrowRight")
    canvas.press("Shift+ArrowUp")
    wait_plan(page, "Math.abs(model.draft.position_m[1]-.51)<1e-8")
    np.testing.assert_allclose(editor.floor_plan.draft["position_m"][:2], [1.05, 0.51])
    canvas.press("Escape")
    wait_plan(page, "!model.draft.position_m")
    assert editor.project.radar.position_m == (0.0, 0.0, 0.0)

    # The padded map includes space beyond the floor; invalid previews are red
    # and cannot be committed, even with the keyboard.
    click_plan_point(page, editor, [-0.55, 0.0])
    wait_plan(page, "model.valid === false && !!model.draft.position_m")
    expect(menu.get_by_role("button", name="Place", exact=True)).to_be_disabled()
    canvas.press("Enter")
    assert editor.project.radar.position_m == (0.0, 0.0, 0.0)
    canvas.press("Escape")
    wait_plan(page, "!model.draft.position_m")
    expect(menu.get_by_text("Placement area", exact=True)).to_have_count(0)
    expect(menu.get_by_text("Floor elevation [m]", exact=True)).to_have_count(0)
    page.screenshot(path=str(tmp_path / "floor-plan-room-limits.png"))
    page.set_viewport_size({"width": 700, "height": 1300})
    canvas.scroll_into_view_if_needed()
    expect(canvas).to_be_visible()
    click_plan_point(page, editor, [1.0, 1.0])
    wait_plan(page, "model.phase === 'aim'")
    canvas.press("Enter")
    wait_radar_pose(page, [1, 1, 0])


def test_floor_plan_shows_room_axes_and_live_hover_coordinates(editor_browser, tmp_path):
    page, owner = editor_browser
    editor = owner["editor"]
    page.get_by_role("button", name="Place radar", exact=True).click()
    canvas = page.get_by_role("application", name="Radar floor plan", exact=True)
    readout = page.get_by_role("status", name="Floor plan cursor coordinates", exact=True)
    expect(readout).to_have_text("Room X: — m · Room Y: — m")
    original = editor.project.radar
    camera = page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()")
    # Record actual canvas text painting, including the numerical room ticks.
    canvas.evaluate("""canvas => {
      const context=canvas.getContext('2d'), paint=context.fillText.bind(context)
      window.planLabels=[]
      context.fillText=(label,...args)=>{window.planLabels.push(label);return paint(label,...args)}
    }""")
    for point in ([1.25, -0.5], [2.0, 1.0]):
        page.mouse.move(*plan_point_pixels(page, editor, point))
        expect(readout).to_contain_text("Room X:")
        values = [float(v) for v in re.findall(r"-?\d+\.\d+", readout.inner_text())]
        np.testing.assert_allclose(values, point, atol=0.025)
    labels = page.evaluate("window.planLabels")
    assert "Room X [m] →" in labels
    assert "Room Y [m] →" in labels
    assert "0" in labels
    assert any(re.fullmatch(r"-\d+(?:\.\d+)?", label) for label in labels)
    assert any(re.fullmatch(r"[1-9]\d*(?:\.\d+)?", label) for label in labels)
    assert editor.project.radar == original
    assert not editor.floor_plan.draft
    assert page.evaluate("editorPlot._fullLayout.scene._scene.getCamera()") == camera
    page.screenshot(path=str(tmp_path / "floor-plan-coordinates.png"))

    page.set_viewport_size({"width": 700, "height": 1300})
    page.mouse.move(*plan_point_pixels(page, editor, [1.25, -0.5]))
    values = [float(v) for v in re.findall(r"-?\d+\.\d+", readout.inner_text())]
    np.testing.assert_allclose(values, [1.25, -0.5], atol=0.025)
    page.mouse.move(0, 0)
    expect(readout).to_have_text("Room X: — m · Room Y: — m")
    assert editor.project.radar == original


@pytest.mark.parametrize("scene_source", ["editor", "dynamic"])
def test_mesh_scene_playback_advances_and_preserves_room_and_camera(
    editor_browser,
    scene_source,
    tmp_path,
):
    page, owner = editor_browser
    page.get_by_text("Dynamic Scenes", exact=True).first.click()
    page.get_by_role("heading", name="Dynamic Scenes", exact=True).wait_for()
    times = np.arange(21) / 10
    base = np.asarray([[2.0, -0.2, -0.8], [2.0, 0.2, -0.8], [2.0, 0.0, 0.5]])
    motion = BytesIO()
    np.savez(
        motion,
        vertices=base[None] + np.stack([times * 0.5, times * 0, times * 0], axis=-1)[:, None],
        faces=[[0, 1, 2]],
        times=times,
    )
    page.get_by_label("AMASS-like human motion (.npz)", exact=True).set_input_files(
        {"name": "moving.npz", "mimeType": "application/octet-stream", "buffer": motion.getvalue()}
    )
    page.wait_for_function("""() => [...Bokeh.documents[0]._all_models.values()].some(
      m=>m.title==='Motion playback' && m.end===20 && !m.disabled)""")
    scene = {
        "name": "room.zip",
        "mimeType": "application/zip",
        "buffer": _scene_zip_for_reload("playback"),
    }
    if scene_source == "editor":
        page.get_by_text("Scene Editor", exact=True).first.click()
        page.locator(".scene-editor-toolbar input[type=file]").set_input_files(scene)
        page.wait_for_function(
            "() => editorPlot.data.some(t=>t.hovertemplate?.includes('playback_floor'))"
        )
        page.get_by_role("button", name="Apply scene", exact=True).click()
        page.get_by_role("heading", name="Dynamic Scenes", exact=True).wait_for()
    else:
        page.get_by_label(
            "Static environment scene (.xml or .zip, optional)", exact=True
        ).set_input_files(scene)
    page.wait_for_function("""() => {
      const find = root => {
        for (const plot of root.querySelectorAll?.('.js-plotly-plot') ?? []) {
          if (plot.data?.some(t=>t.name==='Human mesh') &&
              plot.data.some(t=>t.name==='Playback Floor')) return plot
        }
        for (const node of root.querySelectorAll?.('*') ?? []) {
          if (node.shadowRoot) {const plot=find(node.shadowRoot);if (plot) return plot}
        }
        return null
      }
      window.motionPlot=find(document)
      return motionPlot?._fullLayout != null
    }""")
    camera = page.evaluate("motionPlot._fullLayout.scene._scene.getCamera()")
    static_traces = page.evaluate("""() => motionPlot.data.filter(t=>
      t.name!=='Human mesh' && t.name!=='Below-floor vertices').map(t=>
        [t.name, Array.from(t.x), Array.from(t.y), Array.from(t.z)])""")

    def wait_human_x(value):
        page.wait_for_function(
            """value => motionPlot.data.find(t=>t.name==='Human mesh')
          .x.every(x=>Math.abs(x-value)<1e-5)""",
            arg=value,
        )

    wait_human_x(2.0)
    for expected in (2.05, 2.10):
        page.get_by_role("button", name=re.compile(r"\bNext$")).click()
        wait_human_x(expected)
    seconds = page.get_by_label(re.compile(r"^Preview \[s\]"))
    seconds.fill("0.35")
    seconds.press("Tab")
    wait_human_x(2.175)

    page.get_by_role("button", name=re.compile(r"\bPlay$")).click()
    page.wait_for_function(
        "() => Math.abs(motionPlot.data.find(t=>t.name==='Human mesh').x[0]-2.175)>.01"
    )
    first = page.evaluate("motionPlot.data.find(t=>t.name==='Human mesh').x[0]")
    page.wait_for_function(
        "x => Math.abs(motionPlot.data.find(t=>t.name==='Human mesh').x[0]-x)>.01", arg=first
    )
    page.get_by_role("button", name=re.compile(r"\bPause$")).click()
    expect(page.get_by_role("button", name=re.compile(r"\bPlay$"))).to_be_visible()
    paused = page.evaluate("motionPlot.data.find(t=>t.name==='Human mesh').x[0]")
    page.get_by_role("button", name=re.compile(r"\bReverse$")).click()
    page.wait_for_function(
        "x => Math.abs(motionPlot.data.find(t=>t.name==='Human mesh').x[0]-x)>.01", arg=paused
    )
    page.get_by_role("button", name=re.compile(r"\bPause$")).click()
    expect(page.get_by_role("button", name=re.compile(r"\bPlay$"))).to_be_visible()

    current = page.evaluate("motionPlot._fullLayout.scene._scene.getCamera()")
    for component in ("eye", "center", "up"):
        assert current[component] == pytest.approx(camera[component], abs=1e-8)
    assert page.evaluate("""() => motionPlot.data.filter(t=>
      t.name!=='Human mesh' && t.name!=='Below-floor vertices').map(t=>
        [t.name, Array.from(t.x), Array.from(t.y), Array.from(t.z)])""") == static_traces
    assert owner["editor"].context.human_room_state["preview"] is not None
    page.screenshot(path=str(tmp_path / f"mesh-playback-{scene_source}.png"))


def test_restyle_attribute_overload_preserves_trace_indices_on_all_plots(editor_browser):
    page, _ = editor_browser
    result = page.evaluate("""async () => {
      const other=document.createElement('div')
      document.body.appendChild(other)
      try {
        await Plotly.newPlot(other,[{x:[0,1],y:[0,1],opacity:.2},
                                    {x:[0,1],y:[1,0],opacity:.4}])
        await Plotly.restyle(other,'opacity',.8,[1])
        const unrelated=other.data.map(trace=>trace.opacity)
        await Plotly.restyle(other,{opacity:.9},null,[0])
        const unrelatedObject=other.data.map(trace=>trace.opacity)
        const index=editorPlot.data.findIndex(trace=>trace.name==='Radar')
        const before=editorPlot.data.map(trace=>trace.opacity ?? 1)
        await Plotly.restyle(editorPlot,'opacity',.6,[index])
        const after=editorPlot.data.map(trace=>trace.opacity ?? 1)
        await Plotly.restyle(editorPlot,{opacity:.7},null,[0])
        const afterObject=editorPlot.data.map(trace=>trace.opacity ?? 1)
        return {unrelated,unrelatedObject,before,after,afterObject,index}
      } finally {Plotly.purge(other);other.remove()}
    }""")
    assert result["unrelated"] == [0.2, 0.8]
    assert result["unrelatedObject"] == [0.9, 0.8]
    expected = result["before"]
    expected[result["index"]] = 0.6
    assert result["after"] == expected
    expected[0] = 0.7
    assert result["afterObject"] == expected
