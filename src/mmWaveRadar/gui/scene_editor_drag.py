# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Radar translation gestures using Plotly's current projection matrices."""

RADAR_DRAG_SCRIPT = """
state.dragSequence = data.radar_drag.sequence ?? 0
state.awaitingCommit = false
const allowedPosition = position => {
  const limits = data.placement_limits
  if (!limits.enabled) return true
  const margin = limits.clearance ?? .025
  if (position[2] < limits.floor_z+margin || position[2] > limits.ceiling_z-margin) return false
  const onFloor = p => (limits.triangles ?? []).some(t => {
    const crosses = t.map((a,i) => {
      const b=t[(i+1)%3], dx=b[0]-a[0], dy=b[1]-a[1]
      return [(dx*(p[1]-a[1])-dy*(p[0]-a[0])), .005*Math.hypot(dx,dy)]
    })
    return crosses.every(([c,e]) => c>=-e) || crosses.every(([c,e]) => c<=e)
  })
  return Array.from({length:8},(_,i) => {
    const a=i*Math.PI/4
    return onFloor([position[0]+margin*Math.cos(a),position[1]+margin*Math.sin(a)])
  }).every(Boolean)
}
const multiply4 = (a, b) => Array.from({length: 16}, (_, i) => {
  const row = i % 4, column = Math.floor(i / 4)
  return [0, 1, 2, 3].reduce((s, k) => s + a[k * 4 + row] * b[column * 4 + k], 0)
})
const vector4 = (matrix, vector) => [0, 1, 2, 3].map(row =>
  vector.reduce((sum, value, column) => sum + matrix[column * 4 + row] * value, 0))
const inverse4 = matrix => {
  const rows = [0, 1, 2, 3].map(row => [
    ...[0, 1, 2, 3].map(column => matrix[column * 4 + row]),
    ...[0, 1, 2, 3].map(column => Number(row === column)),
  ])
  for (let column = 0; column < 4; column++) {
    let pivot = column
    for (let row = column + 1; row < 4; row++) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row
    }
    if (Math.abs(rows[pivot][column]) < 1e-14) return null
    ;[rows[column], rows[pivot]] = [rows[pivot], rows[column]]
    const divisor = rows[column][column]
    rows[column] = rows[column].map(value => value / divisor)
    for (let row = 0; row < 4; row++) {
      if (row === column) continue
      const factor = rows[row][column]
      rows[row] = rows[row].map((value, i) => value - factor * rows[column][i])
    }
  }
  return Array.from({length: 16}, (_, i) => rows[i % 4][4 + Math.floor(i / 4)])
}
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0)
const projectionSnapshot = plot => {
  const scene3d = plot?._fullLayout?.scene?._scene
  const gl = scene3d?.glplot
  const camera = gl?.cameraParams
  if (camera?.projection == null || camera.view == null || camera.model == null) return null
  const matrix = multiply4(camera.projection, multiply4(camera.view, camera.model))
  for (let column = 0; column < 3; column++) {
    for (let row = 0; row < 4; row++) matrix[column * 4 + row] *= scene3d.dataScale[column]
  }
  const inverse = inverse4(matrix)
  if (inverse == null) return null
  return {matrix, inverse, bounds: gl.canvas.getBoundingClientRect()}
}
const dragPoint = (projection, x, y, axisDirection, anchor) => {
  const b = projection.bounds
  const sx = 2 * (x - b.left) / b.width - 1
  const sy = 1 - 2 * (y - b.top) / b.height
  const unproject = z => {
    const p = vector4(projection.inverse, [sx, sy, z, 1])
    return p.slice(0, 3).map(value => value / p[3])
  }
  const origin = unproject(-1), far = unproject(1)
  const direction = far.map((value, i) => value - origin[i])
  let point
  if (axisDirection == null) {
    if (Math.abs(direction[2]) < 1e-10) return null
    const distance = (anchor[2] - origin[2]) / direction[2]
    point = origin.map((value, i) => value + distance * direction[i])
  } else {
    const d2 = dot(direction, direction), b = dot(direction, axisDirection)
    const denominator = 1 - b * b / d2
    if (denominator < 1e-4) return null
    const offset = origin.map((value, i) => value - anchor[i])
    const distance = (dot(offset, axisDirection) - b * dot(direction, offset) / d2) / denominator
    point = anchor.map((value, i) => value + distance * axisDirection[i])
  }
  return point.every(Number.isFinite) ? point : null
}
state.startRadarDrag = (event, target) => {
  if (!data.editable || state.awaitingCommit || data.dragging || data.radar_pose.key == null) return false
  const projection = projectionSnapshot(state.plot)
  const axis = Number.isInteger(target?.axis) ? target.axis : null
  const anchor = data.radar_pose.position_m
  if (projection == null || anchor?.length !== 3 || !anchor.every(Number.isFinite)) return false
  let axisDirection = null
  if (axis != null) {
    const direction = data.radar_pose.axis_directions?.[axis]
    if (direction?.length !== 3 || !direction.every(Number.isFinite)) return false
    const length = Math.hypot(...direction)
    if (length < 1e-10) return false
    axisDirection = direction.map(value => value / length)
  }
  const point = dragPoint(projection, event.clientX, event.clientY, axisDirection, anchor)
  if (point == null) return false
  event.preventDefault()
  event.stopImmediatePropagation()
  if (data.selection.kind !== 'radar') data.menu_open = false
  state.press = null
  state.drag = {
    projection, axis, axisDirection, anchor: [...anchor], point, pointerId: event.pointerId,
    x: event.clientX, y: event.clientY, delta: [0, 0, 0], moved: false,
    poseKey: data.radar_pose.key,
  }
  data.dragging = true
  drag_overlay.style.pointerEvents = 'auto'
  drag_overlay.style.cursor = 'grabbing'
  drag_overlay.setPointerCapture?.(event.pointerId)
  return true
}
state.moveRadarDrag = event => {
  if (state.drag == null) return
  event.preventDefault()
  event.stopImmediatePropagation()
  const drag = state.drag
  if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) > 4) drag.moved = true
  if (!drag.moved) return
  const point = dragPoint(drag.projection, event.clientX, event.clientY, drag.axisDirection, drag.anchor)
  if (point == null) return
  drag.delta = point.map((value, i) => value - drag.point[i])
  const position = drag.anchor.map((value, i) => value + drag.delta[i])
  drag.valid = allowedPosition(position)
  const clip = vector4(drag.projection.matrix, [...position, 1])
  const bounds = drag.projection.bounds, parent = scene.getBoundingClientRect()
  drag_ghost.style.left = (bounds.left + (clip[0] / clip[3] + 1) * bounds.width / 2 - parent.left) + 'px'
  drag_ghost.style.top = (bounds.top + (1 - clip[1] / clip[3]) * bounds.height / 2 - parent.top) + 'px'
  drag_ghost.style.display = 'block'
  drag_ghost.style.background = drag.valid ? 'rgba(251,191,36,.7)' : 'rgba(239,68,68,.7)'
  drag_ghost.style.borderColor = drag.valid ? '#fbbf24' : '#ef4444'
  drag_feedback.style.display = 'block'
  drag_feedback.textContent = (drag.axis == null ? 'Room XY' : 'Radar ' + 'XYZ'[drag.axis])
    + ' · Room ' + drag.delta.map((value, i) =>
    'Δ' + 'XYZ'[i] + ' ' + (value >= 0 ? '+' : '') + value.toFixed(2) + ' m'
  ).join(' · ') + (drag.valid ? ' — release to place; Esc cancels' : ' — outside room limits; release cancels')
}
state.finishRadarDrag = (commit, event) => {
  const drag = state.drag
  if (drag == null) return
  if (commit && event != null) state.moveRadarDrag(event)
  event?.preventDefault?.()
  event?.stopImmediatePropagation?.()
  state.drag = null
  drag_feedback.style.display = 'none'
  drag_ghost.style.display = 'none'
  drag_overlay.style.pointerEvents = 'none'
  if (drag_overlay.hasPointerCapture?.(drag.pointerId)) {
    drag_overlay.releasePointerCapture(drag.pointerId)
  }
  const moved = drag.moved && Math.hypot(...drag.delta) > 1e-9
  state.awaitingCommit = commit && moved && drag.valid !== false && data.editable && !state.removed
  if (state.awaitingCommit) {
    data.radar_drag = {
      sequence: ++state.dragSequence, pose_key: drag.poseKey, delta_room_m: drag.delta,
    }
  } else {
    data.dragging = false
    if (commit && data.editable && !state.removed) {
      state.emitPick({kind: 'radar'}, data.menu_open, event)
    }
  }
}
"""
