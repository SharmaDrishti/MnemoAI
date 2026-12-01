import { Component, useLayoutEffect, useMemo, useRef } from 'react'
import type { ReactNode, RefObject } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { motion, useMotionValueEvent, useTransform } from 'motion/react'
import type { MotionValue } from 'motion/react'
import { Color, DoubleSide, Vector2 } from 'three'
import type { Group, MeshBasicMaterial, PerspectiveCamera } from 'three'
import type { PointerPosition } from './Home'
import { StaticField } from './Design'
import { sampleHero } from './heroTimeline'

const vertex = `
  uniform float uPixelRatio;
  uniform float uDisperse;
  uniform vec2 uPointer;
  attribute float dotSize;
  varying vec3 vColor;
  varying float vLight;
  void main() {
    vColor = color;
    vec3 dispersed = position * (1.0 + uDisperse * (.12 + dotSize * .34));
    vec4 p = modelViewMatrix * vec4(dispersed, 1.0);
    float nearSide = clamp((p.z + 15.0) / 9.0, 0.0, 1.0);
    p.xy += uPointer * mix(.07, .23, nearSide);
    gl_Position = projectionMatrix * p;
    gl_PointSize = clamp(49.0 * dotSize / -p.z, 1.3, 8.8) * uPixelRatio;
    vLight = .18 + .20 * nearSide;
  }
`

const fragment = `
  uniform float uOpacity;
  varying vec3 vColor;
  varying float vLight;
  void main() {
    vec2 p = (gl_PointCoord - .5) * 2.0;
    float r = length(p);
    float a = (1.0 - smoothstep(.67, 1.0, r)) * .94 * uOpacity;
    float light = vLight * (1.0 - smoothstep(.02, .8, distance(p, vec2(-.26, -.30))));
    gl_FragColor = vec4(mix(vColor * (.93 - .22 * r), vec3(.93, .77, .53), light), a);
    #include <colorspace_fragment>
  }
`

// The seeded point layout, ripple and inner shell come from the original dark-theme hero.
function originalSphere() {
  const position = new Float32Array(4400 * 3)
  const colors = new Float32Array(position.length)
  const sizes = new Float32Array(4400)
  const shades = ['#14574e', '#008681', '#be8845', '#164b80', '#963f4a'].map((shade) => new Color(shade))
  let seed = 36
  function sample() {
    seed = (1664525 * seed + 1013904223) >>> 0
    return seed / 4294967296
  }
  for (let i = 0; i < 4400; i++) {
    const y = sample() * 2 - 1
    const angle = sample() * Math.PI * 2
    const wave = Math.sin(angle * 5 + y * 8) * 0.09 + Math.sin(y * 17 - angle * 3) * 0.05
    const radius = (2.4 + wave + sample() * 0.14) * (i > 3660 ? 0.5 + sample() * 0.47 : 1)
    const plane = Math.sqrt(1 - y * y)
    position.set([radius * plane * Math.cos(angle), radius * y * 0.94, radius * plane * Math.sin(angle)], i * 3)
    const random = sample()
    const color = y > 0.28 && random > 0.64 ? shades[4] : Math.cos(angle * 2 + y * 5) > 0.4 && random > 0.46 ? shades[3]
      : shades[random > 0.87 ? 2 : random > 0.58 ? 1 : 0]
    color.toArray(colors, i * 3)
    // Derive size separately to preserve the original random sequence and every position.
    sizes[i] = .52 + random * .79 + Number(i % 13 === 0) * .44 + Number(i % 241 === 0) * .08
  }
  return { position, colors, sizes }
}

const cameraOptions = { position: [0, 0, 12] as [number, number, number], fov: 42, near: .1, far: 60 }
type HeroFieldProps = { moving: boolean; reduced: boolean; pointer: RefObject<PointerPosition>; progress: MotionValue<number> }

function OrbField({ moving, reduced, pointer, progress }: HeroFieldProps) {
  const { camera, invalidate, size } = useThree()
  const field = useRef<Group>(null)
  const orbit = useRef<Group>(null)
  const rings = useRef<Array<MeshBasicMaterial | null>>([])
  const cue = useRef(new Vector2())
  const rotation = useRef(-.2)
  const narrow = size.width <= 690
  const halfWidth = 12 * Math.tan(21 * Math.PI / 180) * size.width / Math.max(1, size.height)
  const targetRadius = halfWidth * (narrow ? .87 : .58)
  const restingScale = Math.min(1.79, targetRadius / Math.hypot(1, targetRadius / 12) / 2.52)
  const { position, colors, sizes } = useMemo(originalSphere, [])
  const uniforms = useMemo(() => ({
    uOpacity: { value: 1 }, uDisperse: { value: 0 },
    uPixelRatio: { value: 1 }, uPointer: { value: new Vector2() },
  }), [])

  useLayoutEffect(() => {
    if (!size.width || !size.height) return
    const lens = camera as PerspectiveCamera
    lens.setViewOffset(size.width, size.height, narrow ? 0 : -size.width * .183,
      narrow ? -size.height * .225 : 0, size.width, size.height)
    invalidate()
  }, [camera, invalidate, narrow, size.width, size.height])

  useMotionValueEvent(progress, 'change', () => {
    if (!moving && !reduced) invalidate()
  })

  useFrame(({ gl }, delta) => {
    if (!field.current || !orbit.current) return
    const timeline = sampleHero(reduced ? 0 : progress.get())
    if (reduced) cue.current.set(0, 0)
    else if (moving) {
      const dt = Math.min(delta, .05)
      rotation.current += dt * .135
      const blend = 1 - Math.exp(-dt * 3.6)
      cue.current.x += (pointer.current.x - cue.current.x) * blend
      cue.current.y += (-pointer.current.y - cue.current.y) * blend
    }
    field.current.scale.setScalar(restingScale * (1 + (timeline.scale - 1) * .66))
    field.current.position.z = timeline.push
    orbit.current.rotation.set(.15 + cue.current.y * .09, rotation.current + cue.current.x * .10, -.17)
    uniforms.uPointer.value.copy(cue.current)
    uniforms.uPixelRatio.value = gl.getPixelRatio()
    uniforms.uDisperse.value = timeline.disperse
    uniforms.uOpacity.value = timeline.opacity
    rings.current.forEach((ring, index) => {
      if (ring) ring.opacity = (.27 - index * .045) * timeline.opacity * (1 - timeline.disperse)
    })
  })

  return <group ref={field}>
    <group ref={orbit}>
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[position, 3]} />
          <bufferAttribute attach="attributes-color" args={[colors, 3]} />
          <bufferAttribute attach="attributes-dotSize" args={[sizes, 1]} />
        </bufferGeometry>
        <shaderMaterial vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms} vertexColors transparent depthWrite={false} />
      </points>
      {[2.91, 3.27, 3.7].map((radius, index) => <mesh key={radius} rotation={[Math.PI / 2 + .13 * index, .27, 0]}>
        <ringGeometry args={[radius, radius + .006, 128]} />
        <meshBasicMaterial ref={(material) => { rings.current[index] = material }} color={index === 1 ? '#936539' : '#2d665f'}
          side={DoubleSide} transparent depthWrite={false} />
      </mesh>)}
    </group>
  </group>
}

class FieldBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? this.props.fallback : this.props.children }
}

export default function HeroField(props: HeroFieldProps) {
  const opacity = useTransform(props.progress, (value) => sampleHero(value).opacity)
  const scale = useTransform(props.progress, (value) => 1 + (sampleHero(value).scale - 1) * .66)
  const fallback = <motion.div className="hero-static" style={props.reduced ? undefined : { opacity, scale }}><StaticField /></motion.div>
  return <FieldBoundary fallback={fallback}>
    <Canvas camera={cameraOptions} dpr={[1, 1.45]} frameloop={props.moving ? 'always' : 'demand'} fallback={fallback}>
      <OrbField {...props} />
    </Canvas>
  </FieldBoundary>
}
