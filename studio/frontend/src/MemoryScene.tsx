import { Component, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useInView, useReducedMotion } from 'motion/react'
import { Color, DynamicDrawUsage, Object3D, Quaternion, Vector3 } from 'three'
import type { InstancedMesh } from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { Memory, MemoryEvent } from './api'
import { usePageVisible } from './Design'
import { StudioAtmosphere } from './StudioAtmosphere'

const palette = { active: '#146b65', dormant: '#ae764a', recovery: '#c1944a', reactivation: '#39795d' }
type Signal = { kind: 'recovery' | 'reactivation'; start: number }
type StateChange = { from?: Memory['status']; start: number }
type Point = { memory: Memory; fading?: number }
const origin = new Vector3()
const nodeSize = { active: .27, dormant: .171 }

function CameraControls() {
  const { camera, gl, invalidate } = useThree()
  const reduced = useReducedMotion()
  const instance = useRef<OrbitControls | null>(null)
  useFrame(() => instance.current?.update())
  useEffect(() => {
    const controls = new OrbitControls(camera, gl.domElement)
    controls.minDistance = 3
    controls.maxDistance = 45
    controls.enableDamping = !reduced
    controls.dampingFactor = 0.13
    instance.current = controls
    const redraw = () => invalidate()
    controls.addEventListener('change', redraw)
    return () => { instance.current = null; controls.removeEventListener('change', redraw); controls.dispose() }
  }, [camera, gl, invalidate, reduced])
  return null
}

function positionFor(memory: Memory) {
  // The ID determines a stable display position. Distance carries no semantic meaning.
  const a = parseInt(memory.id.slice(0, 8), 16) / 0xffffffff
  const b = parseInt(memory.id.slice(8, 16), 16) / 0xffffffff
  const c = parseInt(memory.id.slice(16, 24), 16) / 0xffffffff
  const angle = a * Math.PI * 2
  const radius = 0.8 + Math.sqrt(b) * 4.35
  return new Vector3(Math.cos(angle) * radius, (c - 0.5) * 4.6, Math.sin(angle) * radius)
}

function NodeField({ points, signals, transitions, selected, onSelect, reduced, retrieved, ambient }: {
  points: Point[]; signals: Map<string, Signal>; selected: string | null
  transitions: Map<string, StateChange>
  onSelect: (id: string) => void; reduced: boolean; retrieved: ReadonlySet<string>; ambient: boolean
}) {
  const [hover, setHover] = useState<string | null>(null)
  const mesh = useRef<InstancedMesh>(null)
  const halos = useRef<InstancedMesh>(null)
  const reticles = useRef<InstancedMesh>(null)
  const { camera, gl, invalidate } = useThree()
  const pose = useMemo(() => new Object3D(), [])
  const ringOrientation = useMemo(() => new Quaternion(), [])
  const color = useMemo(() => new Color(), [])
  const highlight = useMemo(() => new Color(), [])
  const positions = useMemo(() => points.map(({ memory }) => positionFor(memory)), [points])

  function writeInstances(now: number) {
    if (!mesh.current || !halos.current || !reticles.current) return false
    ringOrientation.copy(camera.quaternion)
    let animating = false
    points.forEach(({ memory, fading }, index) => {
      let scale = nodeSize[memory.status]
      const transition = transitions.get(memory.id)
      const progress = !reduced && transition ? Math.min(1, Math.max(0, (now - transition.start) / 520)) : 1
      const blend = 1 - (1 - progress) ** 3
      if (transition && progress < 1) {
        const previousScale = transition.from ? nodeSize[transition.from] : 0
        scale = previousScale + (scale - previousScale) * blend
        animating = true
      }
      const signal = signals.get(memory.id)
      const match = retrieved.has(memory.id)
      const focused = selected === memory.id || hover === memory.id
      const signalStrength = signal ? (reduced ? 1 : Math.max(0, Math.min(1, (2600 - (now - signal.start)) / 700))) : 0
      if (signal && signalStrength && !reduced) {
        const swell = Math.sin(Math.min(1, (now - signal.start) / 740) * Math.PI)
        scale *= 1 + 0.24 * signalStrength + 0.32 * Math.max(0, swell)
        animating = true
      }
      if (match) scale *= 1.18
      if (focused) scale *= 1.38
      if (fading !== undefined) {
        const remaining = Math.max(0, 1 - (now - fading) / 550)
        scale *= remaining ** 2
        animating ||= remaining > 0
      }
      pose.position.copy(positions[index] ?? origin)
      if (ambient && points.length <= 160) {
        pose.position.y += Math.sin(now * .00105 + pose.position.x * .7 + pose.position.z) * .11
      }
      pose.quaternion.identity()
      pose.scale.setScalar(scale)
      pose.updateMatrix()
      mesh.current!.setMatrixAt(index, pose.matrix)
      color.set(palette[transition?.from ?? memory.status])
      if (transition) color.lerp(highlight.set(palette[memory.status]), blend)
      if (focused) color.set('#21466d')
      if (signal) color.lerp(highlight.set(palette[signal.kind]), signalStrength)
      mesh.current!.setColorAt(index, color)
      pose.scale.setScalar(scale * (1.24 + (focused || match ? .69 : memory.status === 'active' ? .45 : 0) + signalStrength * 1.55))
      pose.updateMatrix()
      halos.current!.setMatrixAt(index, pose.matrix)
      halos.current!.setColorAt(index, color)
      const marked = signalStrength > 0 || focused || match
      pose.quaternion.copy(camera.quaternion)
      pose.scale.setScalar(marked ? scale * (1.4 + signalStrength * .9) : 0)
      pose.updateMatrix()
      reticles.current!.setMatrixAt(index, pose.matrix)
      if (match && !signalStrength && !focused) color.set('#376591')
      reticles.current!.setColorAt(index, color)
    })
    for (const layer of [mesh.current, halos.current, reticles.current]) {
      layer.instanceMatrix.needsUpdate = true
      if (layer.instanceColor) layer.instanceColor.needsUpdate = true
    }
    return animating
  }

  useLayoutEffect(() => {
    mesh.current?.instanceMatrix.setUsage(DynamicDrawUsage)
    halos.current?.instanceMatrix.setUsage(DynamicDrawUsage)
    reticles.current?.instanceMatrix.setUsage(DynamicDrawUsage)
    writeInstances(performance.now())
    invalidate()
  })

  useEffect(() => {
    const canvas = gl.domElement
    if (hover) canvas.style.cursor = 'pointer'
    return () => { canvas.style.cursor = '' }
  }, [gl, hover])

  const hasEffects = !reduced && (transitions.size > 0 || signals.size > 0 || points.some(({ fading }) => fading !== undefined))
  useFrame(() => {
    const turnRings = (selected || hover || retrieved.size) && !ringOrientation.equals(camera.quaternion)
    if ((hasEffects || turnRings || (ambient && points.length <= 160)) && writeInstances(performance.now()) && hasEffects) invalidate()
  })
  if (!points.length) return null

  return (
    <>
      <instancedMesh ref={reticles} args={[undefined, undefined, points.length]} frustumCulled={false} raycast={() => null}>
        <ringGeometry args={[.91, 1, 32]} />
        <meshBasicMaterial transparent opacity={.64} depthWrite={false} />
      </instancedMesh>
      <instancedMesh ref={halos} args={[undefined, undefined, points.length]} frustumCulled={false} raycast={() => null}>
        <sphereGeometry args={[1, 10, 8]} />
        <meshBasicMaterial transparent opacity={0.075} depthWrite={false} />
      </instancedMesh>
      <instancedMesh ref={mesh} args={[undefined, undefined, points.length]} frustumCulled={false}
        onPointerMove={(event) => {
          const point = event.instanceId === undefined ? undefined : points[event.instanceId]
          const next = point && point.fading === undefined ? point.memory.id : null
          if (next) event.stopPropagation()
          setHover(next)
        }} onPointerOut={() => setHover(null)}
        onClick={(event) => {
          if (event.delta > 4 || event.instanceId === undefined) return
          const point = points[event.instanceId]
          if (point && point.fading === undefined) { event.stopPropagation(); onSelect(point.memory.id) }
        }}>
        <sphereGeometry args={[1, 12, 9]} />
        <meshPhysicalMaterial roughness={0.41} metalness={0.16} clearcoat={.32} clearcoatRoughness={.45} />
      </instancedMesh>
    </>
  )
}

class SceneBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() {
    return this.state.failed
      ? <p className="scene-fallback">3D rendering is unavailable. Select a memory from the list below.</p>
      : this.props.children
  }
}

const noResults = new Set<string>()

export default function MemoryScene({ memories, events, selected, onSelect, retrieved = noResults, empty }: {
  memories: Memory[]; events: MemoryEvent[]; selected: string | null; onSelect: (id: string) => void
  retrieved?: ReadonlySet<string>; empty?: ReactNode
}) {
  const reduced = Boolean(useReducedMotion())
  const scene = useRef<HTMLDivElement>(null)
  const inView = useInView(scene, { amount: .15 })
  const pageVisible = usePageVisible()
  const ambient = !reduced && inView && pageVisible
  const [revision, resetView] = useState(0)
  const previous = useRef<{ memories: Memory[]; count: number } | null>(null)
  const [ghosts, setGhosts] = useState<Point[]>([])
  const [signals, setSignals] = useState<Map<string, Signal>>(new Map())
  const [transitions, setTransitions] = useState<Map<string, StateChange>>(new Map())
  const ghostTimer = useRef<number>(undefined)
  const flashTimer = useRef<number>(undefined)
  const transitionTimer = useRef<number>(undefined)

  useEffect(() => {
    const prior = previous.current
    const newer = prior ? events.slice(prior.count)
      : events.filter((event) => Date.now() - Date.parse(event.time) < 2600)
    previous.current = { memories, count: events.length }
    const flash = new Map<string, Signal>()
    for (const event of newer) {
      if (event.node_id && (event.type === 'recovery' || event.type === 'reactivation')) {
        flash.set(event.node_id, { kind: event.type, start: performance.now() })
      }
    }
    if (flash.size) {
      setSignals(flash)
      window.clearTimeout(flashTimer.current)
      flashTimer.current = window.setTimeout(() => setSignals(new Map()), 2600)
    }
    if (prior && !reduced) {
      const past = new Map(prior.memories.map(({ id, status }) => [id, status]))
      const changes = new Map<string, StateChange>()
      for (const memory of memories) {
        const from = past.get(memory.id)
        if (from !== memory.status) changes.set(memory.id, { from, start: performance.now() })
      }
      if (changes.size) {
        setTransitions(changes)
        window.clearTimeout(transitionTimer.current)
        transitionTimer.current = window.setTimeout(() => setTransitions(new Map()), 540)
      }
      const retained = new Set(memories.map(({ id }) => id))
      const deleted = new Set(newer.filter((event) => event.type === 'permanent_deletion').map(({ node_id }) => node_id))
      const fading = performance.now()
      const removed = prior.memories.filter(({ id }) => deleted.has(id) && !retained.has(id))
      if (removed.length) {
        setGhosts(removed.map((memory) => ({ memory, fading })))
        window.clearTimeout(ghostTimer.current)
        ghostTimer.current = window.setTimeout(() => setGhosts([]), 570)
      }
    }
  }, [memories, events, reduced])

  useEffect(() => () => {
    window.clearTimeout(flashTimer.current)
    window.clearTimeout(ghostTimer.current)
    window.clearTimeout(transitionTimer.current)
    previous.current = null
  }, [])

  const points = useMemo(() => [...memories.map((memory) => ({ memory })), ...(reduced ? [] : ghosts)], [memories, ghosts, reduced])

  return (
    <div className="scene" ref={scene}>
      <div className="scene-label"><span>Retained memory field</span><span>Illustrative orbits</span></div>
      <SceneBoundary>
        <Canvas key={revision} camera={{ position: [8, 6, 11], fov: 46 }} frameloop="demand"
          dpr={[1, 1.6]} fallback={<p className="scene-fallback">WebGL is unavailable. Use the memory list below.</p>}>
          <color attach="background" args={['#e9ece3']} />
          <fog attach="fog" args={['#e9ece3', 16, 31]} />
          <hemisphereLight args={['#fff3df', '#617f82', 1.30]} />
          <directionalLight position={[1, 8, 5]} color="#fdf6e8" intensity={2} />
          <CameraControls />
          <StudioAtmosphere moving={ambient} />
          <NodeField key={points.length} points={points} signals={signals} transitions={transitions} selected={selected} onSelect={onSelect} reduced={reduced} retrieved={retrieved} ambient={ambient} />
        </Canvas>
      </SceneBoundary>
      {points.length === 0 && <div className="scene-empty">{empty ?? <><strong>No retained memories</strong><span>Add a memory in Playground to populate the field.</span></>}</div>}
      <div className="scene-footer">
        <span>Drag to orbit · Scroll to zoom · Right-drag to pan</span>
        <button type="button" className="quiet" onClick={() => resetView((value) => value + 1)}>Reset camera</button>
      </div>
    </div>
  )
}
