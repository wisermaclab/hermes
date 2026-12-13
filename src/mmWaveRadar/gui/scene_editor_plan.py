# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""A fixed top-down radar placement map, independent of the 3-D camera."""

PLAN_SCRIPTS = {
    "render": """
state.sequence = data.gesture.sequence ?? 0
state.hover = null
state.localDraft = null
state.nudgeSequence = 0
state.emit = payload => {
  if (!data.editable) return
  const sequence=++state.sequence
  data.gesture = {...payload, pose_key:data.radar.key, sequence}
  return sequence
}
state.projection = () => {
  const b = map.getBoundingClientRect(), limits = data.area.bounds ?? [[-1,-1],[1,1]]
  const span = [Math.max(.1,limits[1][0]-limits[0][0]), Math.max(.1,limits[1][1]-limits[0][1])]
  // Reserve space for numbered world-coordinate axes, keeping metres equal on X and Y.
  const width=Math.max(1,b.width-60), height=Math.max(1,b.height-68)
  const scale = Math.min(width/span[0],height/span[1])
  return {b, limits, scale, px:46+width/2, py:26+height/2,
    cx:(limits[0][0]+limits[1][0])/2, cy:(limits[0][1]+limits[1][1])/2}
}
state.roomPoint = event => {
  const {b,scale,cx,cy,px,py} = state.projection()
  return [cx+(event.clientX-b.left-px)/scale, cy-(event.clientY-b.top-py)/scale]
}
state.draw = () => {
  const {b,limits,scale,cx,cy,px,py} = state.projection()
  if (b.width < 1 || b.height < 1) return
  const format = value => (Math.abs(value)<.0005 ? 0 : value).toFixed(3)
  coordinates.style.color=data.foreground
  coordinates.textContent=state.hover
    ? `Room X: ${format(state.hover[0])} m · Room Y: ${format(state.hover[1])} m`
    : 'Room X: — m · Room Y: — m'
  const ratio = window.devicePixelRatio || 1
  map.width = Math.round(b.width*ratio); map.height = Math.round(b.height*ratio)
  const ctx = map.getContext('2d'); ctx.scale(ratio,ratio)
  const point = p => [px+(p[0]-cx)*scale, py-(p[1]-cy)*scale]
  const path = points => {
    ctx.beginPath(); points.forEach((p,i) => {const s=point(p); i?ctx.lineTo(...s):ctx.moveTo(...s)})
    ctx.closePath()
  }
  ctx.fillStyle = data.background; ctx.fillRect(0,0,b.width,b.height)
  ctx.fillStyle = 'rgba(56,189,248,.16)'
  for (const t of data.area.triangles ?? []) {path(t);ctx.fill()}
  const lower=point(limits[0]), upper=point(limits[1])
  const rawStep=55/scale, magnitude=10**Math.floor(Math.log10(rawStep))
  const fraction=rawStep/magnitude
  const step=(fraction<1.5?1:fraction<3.5?2:fraction<7.5?5:10)*magnitude
  const decimals=Math.max(0,-Math.floor(Math.log10(step)))
  const ticks=limits[0].map((start,axis) => {
    const values=[]
    for (let i=Math.ceil(start/step);i<=Math.floor(limits[1][axis]/step);i++) values.push(i*step)
    return values
  })
  // World-coordinate guides are always visible; zero is emphasized when in view.
  for (let axis=0;axis<2;axis++) for (const value of ticks[axis]) {
    const a=[...limits[0]], c=[...limits[1]];a[axis]=value;c[axis]=value
    ctx.strokeStyle=Math.abs(value)<step/100 ? 'rgba(148,163,184,.65)' : 'rgba(148,163,184,.23)'
    ctx.lineWidth=Math.abs(value)<step/100 ? 1 : .5
    ctx.beginPath();ctx.moveTo(...point(a));ctx.lineTo(...point(c));ctx.stroke()
  }
  if (data.snap) {
    ctx.strokeStyle='rgba(148,163,184,.18)';ctx.lineWidth=.5
    // Major grid at 25 cm; position snapping still uses the finer 5 cm grid.
    for (let axis=0;axis<2;axis++) {
      for (let v=Math.ceil(limits[0][axis]/.25)*.25;v<=limits[1][axis];v+=.25) {
        const a=[...limits[0]], c=[...limits[1]];a[axis]=v;c[axis]=v
        ctx.beginPath();ctx.moveTo(...point(a));ctx.lineTo(...point(c));ctx.stroke()
      }
    }
  }
  for (const shape of data.area.footprints ?? []) {
    path(shape.points);ctx.fillStyle='rgba(148,163,184,.20)';ctx.fill()
    ctx.strokeStyle='rgba(148,163,184,.65)';ctx.lineWidth=1;ctx.stroke()
  }
  if (state.hover) {
    const p=point(state.hover)
    if (p[0]>=lower[0] && p[0]<=upper[0] && p[1]>=upper[1] && p[1]<=lower[1]) {
      ctx.strokeStyle=data.foreground;ctx.globalAlpha=.5;ctx.lineWidth=.75
      ctx.setLineDash([3,3]);ctx.beginPath()
      ctx.moveTo(lower[0],p[1]);ctx.lineTo(upper[0],p[1])
      ctx.moveTo(p[0],upper[1]);ctx.lineTo(p[0],lower[1]);ctx.stroke()
      ctx.setLineDash([]);ctx.globalAlpha=1
    }
  }
  const marker = (pose,color,draft=false) => {
    if (pose?.position_m == null) return
    const p=point(pose.position_m), yaw=pose.orientation_deg[0]*Math.PI/180
    let angle=yaw
    if (draft && !state.localDraft && data.phase==='aim' && state.hover) angle=Math.atan2(
      state.hover[1]-pose.position_m[1],state.hover[0]-pose.position_m[0])
    const end=[p[0]+28*Math.cos(angle),p[1]-28*Math.sin(angle)]
    ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2.5
    ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...end);ctx.stroke()
    ctx.beginPath();ctx.moveTo(...end)
    ctx.lineTo(end[0]-8*Math.cos(angle-.4),end[1]+8*Math.sin(angle-.4))
    ctx.lineTo(end[0]-8*Math.cos(angle+.4),end[1]+8*Math.sin(angle+.4));ctx.closePath();ctx.fill()
    ctx.beginPath();ctx.arc(...p,draft?7:5,0,2*Math.PI);ctx.fill()
    if (draft) {ctx.strokeStyle=data.foreground;ctx.lineWidth=1;ctx.stroke()}
  }
  marker(data.radar,'#22c55e')
  marker(state.localDraft ?? data.draft,data.valid?'#fbbf24':'#ef4444',true)
  ctx.strokeStyle=data.foreground;ctx.lineWidth=.75
  ctx.beginPath();ctx.moveTo(lower[0],upper[1]);ctx.lineTo(...lower)
  ctx.lineTo(upper[0],lower[1]);ctx.stroke()
  ctx.fillStyle=data.foreground;ctx.font='11px sans-serif';ctx.textAlign='center'
  ticks[0].forEach(value => {
    const x=point([value,limits[0][1]])[0]
    ctx.beginPath();ctx.moveTo(x,lower[1]);ctx.lineTo(x,lower[1]+4);ctx.stroke()
    ctx.fillText(value.toFixed(decimals),x,lower[1]+16)
  })
  ctx.textAlign='right'
  ticks[1].forEach(value => {
    const y=point([limits[0][0],value])[1]
    ctx.beginPath();ctx.moveTo(lower[0]-4,y);ctx.lineTo(lower[0],y);ctx.stroke()
    ctx.fillText(value.toFixed(decimals),lower[0]-7,y+4)
  })
  ctx.textAlign='center';ctx.fillText('Room X [m] →',px,b.height-6)
  ctx.save();ctx.translate(11,py);ctx.rotate(-Math.PI/2)
  ctx.fillText('Room Y [m] →',0,0);ctx.restore()
  ctx.textAlign='left';ctx.fillText('Green: current   Gold: proposed',10,16)
}
state.click = event => {
  map.focus();state.localDraft=null
  state.emit({kind:'point',point:state.roomPoint(event)})
}
state.move = event => {state.hover=state.roomPoint(event);state.draw()}
state.leave = () => {state.hover=null;state.draw()}
state.key = event => {
  const directions={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}
  if (event.key in directions) {
    event.preventDefault();event.stopPropagation()
    if (!data.editable) return
    const base=state.localDraft ?? (data.draft.position_m ? data.draft : data.radar)
    const pose=JSON.parse(JSON.stringify(base)), step=event.shiftKey ? .01 : .05
    directions[event.key].forEach((v,i)=>pose.position_m[i]+=v*step)
    state.localDraft=pose
    // Send the cumulative position so rapid keys survive Bokeh event coalescing.
    state.nudgeSequence=state.emit({kind:'nudge',direction:directions[event.key],
      step_m:step,position_xy:pose.position_m.slice(0,2)})
    state.draw()
  } else if (event.key==='Enter' || event.key==='Escape' || ((event.ctrlKey || event.metaKey) && event.key.toLowerCase()==='z')) {
    event.preventDefault();event.stopPropagation()
    const pending=state.localDraft?.position_m.slice(0,2)
    if (event.key!=='Enter') state.localDraft=null
    state.emit({kind:event.key==='Enter'?'confirm':event.key==='Escape'?'cancel':'undo',
      pending_nudge_xy:event.key==='Enter'?(pending ?? null):null})
  }
}
state.syncDraft = () => {
  if (data.event_ack >= state.nudgeSequence) state.localDraft=null
  state.draw()
}
map.addEventListener('click',state.click)
map.addEventListener('pointermove',state.move)
map.addEventListener('pointerleave',state.leave)
map.addEventListener('keydown',state.key)
state.observer=new ResizeObserver(state.draw);state.observer.observe(map)
state.draw()
""",
    "area": "state.hover=null; state.draw?.()",
    "radar": "state.draw?.()",
    "draft": "state.syncDraft?.()",
    "event_ack": "state.syncDraft?.()",
    "phase": "state.draw?.()",
    "valid": "state.draw?.()",
    "snap": "state.draw?.()",
    "after_layout": "state.draw?.()",
    "editable": "if (!data.editable) state.localDraft=null; state.draw?.()",
    "remove": """
state.observer?.disconnect()
map.removeEventListener('click',state.click)
map.removeEventListener('pointermove',state.move)
map.removeEventListener('pointerleave',state.leave)
map.removeEventListener('keydown',state.key)
""",
}


def radar_floor_plan(pn, *, foreground, background):
    import param

    class RadarFloorPlan(pn.reactive.ReactiveHTML):
        area = param.Dict(default={})
        radar = param.Dict(default={})
        draft = param.Dict(default={})
        gesture = param.Dict(default={})
        event_ack = param.Integer(default=0)
        phase = param.String(default="pick")
        valid = param.Boolean(default=True)
        snap = param.Boolean(default=False)
        editable = param.Boolean(default=True)
        foreground = param.String()
        background = param.String()

        _template = """
<div id="plan" style="width:100%;height:100%;">
  <canvas id="map" tabindex="0" role="application" aria-label="Radar floor plan"
        title="Click a location, then a direction. Enter confirms; Escape cancels. Arrow keys move 5 cm; Shift moves 1 cm."
        style="width:100%;height:calc(100% - 24px);display:block;box-sizing:border-box;
               border:1px solid #64748b;border-radius:8px;cursor:crosshair;outline-offset:2px;"></canvas>
  <div id="coordinates" role="status" aria-live="off" aria-label="Floor plan cursor coordinates"
       style="height:24px;line-height:24px;font-size:12px;font-variant-numeric:tabular-nums;
              text-align:center;white-space:nowrap;">Room X: — m · Room Y: — m</div>
</div>
"""
        _scripts = PLAN_SCRIPTS

    return RadarFloorPlan(
        foreground=foreground,
        background=background,
        height=300,
        sizing_mode="stretch_width",
        margin=0,
    )
