# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Canvas picking and context menus for scene objects and the radar."""

from .interaction_scripts import FIND_PLOT_SCRIPT
from .scene_editor_drag import RADAR_DRAG_SCRIPT

SCENE_EDITOR_SCRIPTS = {
    "render": FIND_PLOT_SCRIPT
    + RADAR_DRAG_SCRIPT
    + """
state.removed = false
state.sequence = data.gesture.sequence ?? 0
state.positionMenu = event => {
  const bounds = scene.getBoundingClientRect()
  state.menuX = (event?.clientX ?? bounds.left + 20) - bounds.left
  state.menuY = (event?.clientY ?? bounds.top + 20) - bounds.top
}
state.placeMenu = () => {
  const bounds = scene.getBoundingClientRect()
  const docked = data.menu_open && data.selection.kind === 'radar'
  const layout = docked ? (bounds.width >= 760 ? 'beside' : 'below') : 'popover'
  if (layout !== state.menuLayout) {
    state.menuLayout = layout
    scene.style.gridTemplateColumns = layout === 'beside' ? 'minmax(0, 1fr) 346px' : 'minmax(0, 1fr)'
    scene.style.gridTemplateRows = layout === 'below' ? 'minmax(0, 1fr) 340px' : 'minmax(0, 1fr)'
    Object.assign(menu.style, {
      position: docked ? 'relative' : 'absolute',
      gridColumn: layout === 'beside' ? '2' : '1',
      gridRow: layout === 'below' ? '2' : '1',
      width: layout === 'below' ? 'auto' : '330px',
      margin: docked ? '8px' : '0',
      left: 'auto', top: 'auto',
    })
  }
  if (docked) return
  menu.style.left = Math.max(0, Math.min(state.menuX ?? 20,
    bounds.width - menu.offsetWidth - 8)) + 'px'
  menu.style.top = Math.max(0, Math.min(state.menuY ?? 20,
    bounds.height - menu.offsetHeight - 8)) + 'px'
}
state.pick = point => {
  const meta = point?.data?.meta ?? point?.fullData?.meta
  if (meta?.editor_kind === 'radar') {
    return Number.isInteger(meta.move_axis) ? {kind: 'radar', axis: meta.move_axis} : {kind: 'radar'}
  }
  if (meta?.editor_kind === 'object' && Number.isInteger(meta.object_index)) {
    return {kind: 'object', index: meta.object_index}
  }
  return null
}
state.emitPick = (target, openMenu, event) => {
  if (!data.editable || target == null) return
  state.selected = target
  if (openMenu) state.positionMenu(event)
  data.gesture = {...target, open_menu: openMenu, sequence: ++state.sequence}
}
const install = () => {
  if (state.removed) return
  const plot = state.findPlot(scene)
  if (plot?._fullLayout == null || typeof plot.on !== 'function') {
    state.installTimer = setTimeout(install, 50)
    return
  }
  state.hover = event => { state.hovered = state.pick(event.points?.[0]) }
  state.unhover = () => { state.hovered = null }
  // Mesh opacity/color changes can rebuild Plotly's WebGL scene using its
  // stale layout camera. Include the actual live camera in the same update.
  // Scope this adapter to editor plots; other Plotly panes keep their behavior.
  const registryKey = '__hermesSceneEditorRestyleGuard'
  let guard = window[registryKey]
  if (guard == null) {
    const restyle = window.Plotly.restyle.bind(window.Plotly)
    const update = window.Plotly.update.bind(window.Plotly)
    const plots = new WeakSet()
    guard = {plots}
    window.Plotly.restyle = (target, ...args) => {
      const camera = plots.has(target) ? target?._fullLayout?.scene?._scene?.getCamera?.() : null
      if (camera == null) return restyle(target, ...args)
      const changes = typeof args[0] === 'string' ? {[args[0]]: args[1]} : args[0]
      const indices = typeof args[0] === 'string' || args.length > 2 ? args[2] : args[1]
      return update(target, changes, {'scene.camera': JSON.parse(JSON.stringify(camera))}, indices)
    }
    window[registryKey] = guard
  }
  state.restyleGuard = guard
  state.bindPlot = activePlot => {
    if (activePlot == null || typeof activePlot.on !== 'function' || state.plot === activePlot) return
    state.plot?.removeListener?.('plotly_hover', state.hover)
    state.plot?.removeListener?.('plotly_unhover', state.unhover)
    guard.plots.delete(state.plot)
    state.plot = activePlot
    guard.plots.add(activePlot)
    state.hovered = null
    activePlot.on('plotly_hover', state.hover)
    activePlot.on('plotly_unhover', state.unhover)
  }
  state.openContext = event => {
    if (!data.editable) return
    event.preventDefault()
    event.stopImmediatePropagation()
    const position = {clientX: event.clientX, clientY: event.clientY}
    // WebGL picking runs on the next frame. A fast move followed by a right
    // click must not reuse the object that was under the previous position.
    cancelAnimationFrame(state.contextFrame)
    state.contextFrame = requestAnimationFrame(() => {
      state.contextFrame = requestAnimationFrame(() => {
        state.emitPick(state.hovered ?? state.selected, true, position)
      })
    })
  }
  state.isContextGesture = event => event.button === 2 || (
    event.button === 0 && (event.shiftKey || event.ctrlKey)
  )
  state.pointerDown = event => {
    if (event.composedPath().includes(menu)) return
    state.bindPlot(state.findPlot(scene))
    state.suppressContextMenu = false
    if (event.button === 0 && !state.isContextGesture(event)) {
      if (data.move_mode && state.startRadarDrag(event, state.hovered)) {
        scene.focus({preventScroll: true})
        return
      }
      state.press = {target: state.hovered, x: event.clientX, y: event.clientY, moved: false}
      return
    }
    // Shift+primary-click, secondary-click and macOS Control+click all edit.
    // Handle them before Plotly can turn the gesture into camera panning.
    if (!state.isContextGesture(event)) return
    state.press = null
    state.suppressContextMenu = true
    state.openContext(event)
  }
  state.mouseDown = event => {
    if (state.drag != null) {
      event.preventDefault()
      event.stopImmediatePropagation()
      return
    }
    if (event.composedPath().includes(menu) || !state.isContextGesture(event) || !data.editable) return
    event.preventDefault()
    event.stopImmediatePropagation()
    if (!state.suppressContextMenu) {
      state.suppressContextMenu = true
      state.openContext(event)
    }
  }
  state.pointerMove = event => {
    if (state.drag != null) {
      state.moveRadarDrag(event)
      return
    }
    if (state.pointerPosition != null && Math.hypot(
        event.clientX - state.pointerPosition.x, event.clientY - state.pointerPosition.y) > 2) {
      state.hovered = null
    }
    state.pointerPosition = {x: event.clientX, y: event.clientY}
    if (state.press != null && Math.hypot(
        event.clientX - state.press.x, event.clientY - state.press.y) > 4) {
      state.press.moved = true
    }
  }
  state.pointerUp = event => {
    if (state.drag != null) {
      state.finishRadarDrag(true, event)
      return
    }
    const press = state.press
    state.press = null
    if (event.button !== 0 || press == null || press.moved) return
    if (Math.hypot(event.clientX - press.x, event.clientY - press.y) > 4) return
    data.menu_open = false
    state.emitPick(state.hovered ?? press.target, false, event)
  }
  state.contextMenu = event => {
    if (event.composedPath().includes(menu) || !data.editable) return
    event.preventDefault()
    event.stopImmediatePropagation()
    if (!state.suppressContextMenu) state.openContext(event)
    state.suppressContextMenu = false
  }
  state.outside = event => {
    if (!data.menu_open) return
    const path = event.composedPath()
    if (path.includes(menu)) return
    // Keep the docked placement open while using the viewport or other pages.
    if (data.selection.kind === 'radar' && (path.includes(plot_region) || !path.includes(scene))) return
    data.menu_open = false
  }
  state.liveRadarInput = event => {
    if (!data.editable) return
    const path = event.composedPath()
    const numeric = path.some(node => node.classList?.contains('scene-radar-pose'))
    const name = path.some(node => node.classList?.contains('scene-radar-name'))
    if (!numeric && !name) return
    const input = path.find(node => node instanceof HTMLInputElement)
    if (input == null) return
    const text = input.value, start = input.selectionStart, end = input.selectionEnd
    if (numeric && (text.trim() === '' || !Number.isFinite(Number(text)))) return
    // Panel's numeric inputs normally commit on blur. Send valid keystrokes
    // through the same change handler, preserving partial decimals and caret.
    input.dispatchEvent(new Event('change', {bubbles: true}))
    input.value = text
    if (start != null) input.setSelectionRange(start, end)
  }
  state.keyDown = event => {
    // The floor-plan canvas owns Enter, Escape and arrow-key placement.
    if (event.composedPath().some(node => node.getAttribute?.('aria-label') === 'Radar floor plan')) return
    if (event.key === 'Escape') {
      state.finishRadarDrag(false, event)
      cancelAnimationFrame(state.contextFrame)
      data.menu_open = false
    }
    if (event.key === 'ContextMenu' || (event.shiftKey && event.key === 'F10')) {
      state.openContext(event)
    }
  }
  state.bindPlot(plot)
  state.cancelDrag = event => state.finishRadarDrag(false, event)
  scene.addEventListener('pointerdown', state.pointerDown, true)
  scene.addEventListener('mousedown', state.mouseDown, true)
  scene.addEventListener('contextmenu', state.contextMenu, true)
  scene.addEventListener('keydown', state.keyDown, true)
  menu.addEventListener('input', state.liveRadarInput)
  window.addEventListener('pointerdown', state.outside, true)
  window.addEventListener('pointermove', state.pointerMove, true)
  window.addEventListener('pointerup', state.pointerUp, true)
  window.addEventListener('pointercancel', state.cancelDrag, true)
  window.addEventListener('blur', state.cancelDrag, true)

  state.resize = () => {
    cancelAnimationFrame(state.resizeFrame)
    state.resizeFrame = requestAnimationFrame(() => {
      if (state.removed || !scene.isConnected ||
          getComputedStyle(scene).visibility === 'hidden') return
      const activePlot = state.plot
      if (activePlot?._fullLayout == null) return
      state.placeMenu()
      const bounds = plot_region.getBoundingClientRect()
      if (bounds.width <= 0 || bounds.height <= 0) return
      const size = [Math.round(bounds.width), Math.round(bounds.height)]
      // Panel sets this div's CSS height only on its initial render.
      if (activePlot.style.height !== size[1] + 'px') activePlot.style.height = size[1] + 'px'
      if (data.viewport_height !== size[1]) data.viewport_height = size[1]
      if (Math.round(activePlot._fullLayout.width) === size[0]
          && Math.round(activePlot._fullLayout.height) === size[1]) return
      state.size = size
      Promise.resolve(window.Plotly.relayout(activePlot, {width: size[0], height: size[1]}))
        .catch(error => console.warn('Scene editor resize failed', error))
    })
  }
  state.resizeObserver = new ResizeObserver(state.resize)
  state.resizeObserver.observe(scene)
  state.resizeObserver.observe(plot_region)
  state.visibilityObserver = new MutationObserver(state.resize)
  let ancestor = scene
  while (ancestor != null) {
    state.visibilityObserver.observe(ancestor, {
      attributes: true, attributeFilter: ['style', 'class', 'hidden'],
    })
    ancestor = ancestor.parentElement ?? ancestor.getRootNode()?.host
  }
  state.resize()
}
state.installTimer = setTimeout(install, 0)
""",
    "after_layout": "state.bindPlot?.(state.findPlot?.(scene)); state.placeMenu?.(); state.resize?.()",
    "selection": "state.selected = data.selection.kind == null ? null : data.selection; state.placeMenu?.(); state.resize?.()",
    "radar_drag_result": "state.awaitingCommit = false; data.dragging = false",
    "radar_pose": "if (state.drag != null && state.drag.poseKey !== data.radar_pose.key) state.finishRadarDrag(false)",
    "menu_open": """
menu.style.display = data.menu_open ? 'block' : 'none'
if (data.menu_open && !scene.matches(':focus-within')) scene.focus({preventScroll: true})
if (!data.menu_open) data.move_mode = false
requestAnimationFrame(() => { state.placeMenu?.(); state.resize?.() })
""",
    "editable": "if (!data.editable) { state.finishRadarDrag?.(false); data.menu_open = false }",
    "remove": """
state.removed = true
state.finishRadarDrag?.(false)
clearTimeout(state.installTimer)
cancelAnimationFrame(state.resizeFrame)
cancelAnimationFrame(state.contextFrame)
state.resizeObserver?.disconnect()
state.visibilityObserver?.disconnect()
if (state.plot != null) {
  state.restyleGuard?.plots.delete(state.plot)
  state.plot.removeListener?.('plotly_hover', state.hover)
  state.plot.removeListener?.('plotly_unhover', state.unhover)
}
if (state.pointerDown != null) scene.removeEventListener('pointerdown', state.pointerDown, true)
if (state.mouseDown != null) scene.removeEventListener('mousedown', state.mouseDown, true)
if (state.contextMenu != null) scene.removeEventListener('contextmenu', state.contextMenu, true)
if (state.keyDown != null) scene.removeEventListener('keydown', state.keyDown, true)
if (state.liveRadarInput != null) menu.removeEventListener('input', state.liveRadarInput)
if (state.outside != null) window.removeEventListener('pointerdown', state.outside, true)
if (state.pointerMove != null) window.removeEventListener('pointermove', state.pointerMove, true)
if (state.pointerUp != null) window.removeEventListener('pointerup', state.pointerUp, true)
if (state.cancelDrag != null) {
  window.removeEventListener('pointercancel', state.cancelDrag, true)
  window.removeEventListener('blur', state.cancelDrag, true)
}
""",
}


def scene_editor_canvas(pn, plot, inspector, *, foreground="#e7eef8", background="#101b2d"):
    """Context menus for surfaces, with a radar inspector beside the viewport."""
    import param

    class SceneEditorCanvas(pn.reactive.ReactiveHTML):
        children = param.List(default=[])
        inspector = param.List(default=[])
        gesture = param.Dict(default={})
        selection = param.Dict(default={})
        menu_open = param.Boolean(default=False)
        viewport_height = param.Integer(default=720, bounds=(1, None))
        editable = param.Boolean(default=True)
        move_mode = param.Boolean(default=False)
        dragging = param.Boolean(default=False)
        radar_pose = param.Dict(default={})
        radar_drag = param.Dict(default={})
        radar_drag_result = param.Dict(default={})
        placement_limits = param.Dict(default={})

        _template = """
<div id="scene" tabindex="0" aria-label="Interactive scene editor"
     style="height:100%; position:relative; width:100%; display:grid;
            grid-template-columns:minmax(0, 1fr); grid-template-rows:minmax(0, 1fr);">
  <div id="plot_region" role="region" aria-label="Scene viewport"
       style="position:relative; min-width:0; min-height:0;
       height:100%; overflow:hidden; grid-column:1; grid-row:1;">
    ${children}
  </div>
  <div id="drag_overlay" style="position:absolute; inset:0; pointer-events:none;
       touch-action:none; z-index:900;"></div>
  <div id="drag_ghost" role="img" aria-label="Proposed radar position"
       style="display:none; position:absolute; width:24px; height:24px; z-index:925;
       background:rgba(251,191,36,.7); border:2px solid #fbbf24;
       transform:translate(-50%, -50%) rotate(45deg); pointer-events:none;
       box-shadow:0 0 12px rgba(251,191,36,.5);"></div>
  <div id="drag_feedback" role="status" aria-label="Radar drag preview"
       style="display:none; position:absolute; left:12px; top:52px; z-index:950;
       padding:10px 14px; border-radius:8px; background:__MENU_BACKGROUND__;
       color:__MENU_FOREGROUND__; border:1px solid #64748b; pointer-events:none;"></div>
  <div id="menu" role="dialog" aria-label="Scene object properties"
       style="display:none; position:absolute; z-index:1000; width:330px;
              max-width:calc(100% - 16px); max-height:calc(100% - 16px); overflow:auto;
              align-self:start;
              background:__MENU_BACKGROUND__;
              color:__MENU_FOREGROUND__;
              border:1px solid var(--hermes-border, #64748b); border-radius:10px;
              box-shadow:0 12px 40px rgba(0,0,0,.4);">
    ${inspector}
  </div>
</div>
""".replace("__MENU_BACKGROUND__", background).replace("__MENU_FOREGROUND__", foreground)
        _scripts = dict(SCENE_EDITOR_SCRIPTS)

    return SceneEditorCanvas(
        children=[plot],
        inspector=[inspector],
        height=720,
        min_height=720,
        margin=0,
        sizing_mode="stretch_width",
        name="Scene editor canvas",
    )
