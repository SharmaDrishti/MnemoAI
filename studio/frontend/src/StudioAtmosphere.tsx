import { useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import type { Group } from 'three'

// Instrument markings and distant dust are decoration. They are outside the node picker.
export function StudioAtmosphere({ moving }: { moving: boolean }) {
  const dust = useRef<Group>(null)
  const arcs = useRef<Group>(null)
  const { invalidate } = useThree()
  const { marks, orbits, particles } = useMemo(() => {
    const marks: number[] = []
    const orbits: number[] = []
    const particles = new Float32Array(280 * 3)
    const radii = [1.75, 3.5, 5.35, 6.7, 7.35, 8.15]
    for (const radius of radii) {
      for (let segment = 0; segment < 144; segment++) {
        if (radius > 6.7 && segment % 12 < 3) continue
        const angle = segment * Math.PI / 72
        const next = (segment + 1) * Math.PI / 72
        marks.push(radius * Math.cos(angle), -2.5, radius * Math.sin(angle),
          radius * Math.cos(next), -2.5, radius * Math.sin(next))
      }
    }
    for (let tick = 0; tick < 120; tick++) {
      const angle = tick * Math.PI / 60
      const inner = tick % 5 === 0 ? 6.42 : 6.55
      marks.push(inner * Math.cos(angle), -2.49, inner * Math.sin(angle),
        6.67 * Math.cos(angle), -2.49, 6.67 * Math.sin(angle))
    }
    for (let i = 0; i < particles.length / 3; i++) {
      const angle = i * 2.399963
      const radius = 5.75 + ((i * 43) % 79) / 8
      particles.set([Math.cos(angle) * radius, ((i * 71) % 103) / 11 - 4.3, Math.sin(angle) * radius], i * 3)
    }
    for (const [radius, span, tilt, height] of [[4.35, 4.35, .41, -.7], [6.12, 2.75, -.21, .45], [7.22, 2.2, -.12, 1.35]]) {
      for (let i = 0; i < 100; i++) {
        const start = i * span / 100
        const end = (i + 1) * span / 100
        orbits.push(radius * Math.cos(start), height + Math.sin(start) * tilt * radius, radius * Math.sin(start),
          radius * Math.cos(end), height + Math.sin(end) * tilt * radius, radius * Math.sin(end))
      }
    }
    return { marks: new Float32Array(marks), orbits: new Float32Array(orbits), particles }
  }, [])

  useEffect(() => {
    if (!moving) return
    // The idle field samples at 24 Hz. Camera and event animation can request additional frames.
    const timer = window.setInterval(invalidate, 1000 / 24)
    return () => window.clearInterval(timer)
  }, [moving, invalidate])

  useFrame((_, delta) => {
    if (!moving) return
    const step = Math.min(delta, .08)
    if (dust.current) dust.current.rotation.y += step * .044
    if (arcs.current) arcs.current.rotation.y -= step * .066
  })

  return <>
    <lineSegments raycast={() => null}>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[marks, 3]} /></bufferGeometry>
      <lineBasicMaterial color="#40796f" transparent opacity={.33} depthWrite={false} />
    </lineSegments>
    <group ref={arcs} rotation={[0, .9, 0]}>
      <lineSegments raycast={() => null}>
        <bufferGeometry><bufferAttribute attach="attributes-position" args={[orbits, 3]} /></bufferGeometry>
        <lineBasicMaterial color="#386580" transparent opacity={.38} depthWrite={false} />
      </lineSegments>
    </group>
    <group ref={dust}>
      <points raycast={() => null}>
        <bufferGeometry><bufferAttribute attach="attributes-position" args={[particles, 3]} /></bufferGeometry>
        <pointsMaterial color="#99633a" size={.035} transparent opacity={.44} depthWrite={false} />
      </points>
    </group>
    <mesh position={[0, -2.54, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={() => null}>
      <circleGeometry args={[5.35, 96]} />
      <meshBasicMaterial color="#d6e7df" transparent opacity={.47} depthWrite={false} />
    </mesh>
  </>
}
