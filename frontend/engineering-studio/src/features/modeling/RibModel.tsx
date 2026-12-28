import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { supportsIllustrativeRibPreview } from './specification'
import type { ModelSpecification } from '../../types'

function roundedRectPath(cx: number, cy: number, width: number, height: number, radius: number): THREE.Path {
  const path = new THREE.Path()
  const left = cx - width / 2
  const right = cx + width / 2
  const bottom = cy - height / 2
  const top = cy + height / 2
  const r = Math.min(radius, width / 2, height / 2)

  path.moveTo(left + r, bottom)
  path.lineTo(right - r, bottom)
  path.quadraticCurveTo(right, bottom, right, bottom + r)
  path.lineTo(right, top - r)
  path.quadraticCurveTo(right, top, right - r, top)
  path.lineTo(left + r, top)
  path.quadraticCurveTo(left, top, left, top - r)
  path.lineTo(left, bottom + r)
  path.quadraticCurveTo(left, bottom, left + r, bottom)
  return path
}

function buildRibGeometry(spec: ModelSpecification): THREE.ExtrudeGeometry {
  const chord = Math.max(2.5, spec.dimensions.length / 90)
  const halfHeight = Math.max(0.7, spec.dimensions.width / 180)
  const depth = Math.max(0.16, Math.min(0.5, spec.dimensions.thickness / 45))
  const visible = (id: string) => spec.features.find((feature) => feature.id === id)?.visible ?? true

  const shape = new THREE.Shape()
  shape.moveTo(0, 0)
  shape.bezierCurveTo(chord * 0.06, halfHeight * 0.72, chord * 0.34, halfHeight * 1.05, chord, halfHeight * 0.1)
  shape.bezierCurveTo(chord * 0.82, -halfHeight * 0.42, chord * 0.42, -halfHeight * 0.92, chord * 0.08, -halfHeight * 0.62)
  shape.bezierCurveTo(chord * 0.015, -halfHeight * 0.48, 0, -halfHeight * 0.2, 0, 0)

  if (visible('spar-openings')) {
    shape.holes.push(roundedRectPath(chord * 0.19, 0, chord * 0.105, halfHeight * 1.02, halfHeight * 0.16))
    shape.holes.push(roundedRectPath(chord * 0.76, 0, chord * 0.09, halfHeight * 0.78, halfHeight * 0.14))
  }

  if (visible('lightening-holes')) {
    const positions = [0.35, 0.48, 0.61]
    positions.forEach((ratio, index) => {
      const hole = new THREE.Path()
      hole.absarc(chord * ratio, index === 1 ? halfHeight * 0.06 : -halfHeight * 0.04, halfHeight * 0.28, 0, Math.PI * 2, true)
      shape.holes.push(hole)
    })
    const trailing = new THREE.Path()
    trailing.absarc(chord * 0.9, 0, halfHeight * 0.14, 0, Math.PI * 2, true)
    shape.holes.push(trailing)
  }

  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: 0.018,
    bevelSize: 0.018,
    bevelSegments: 2,
    curveSegments: 22,
  })
  geometry.center()
  geometry.computeVertexNormals()
  return geometry
}

function buildCapCurve(spec: ModelSpecification): THREE.CatmullRomCurve3 {
  const chord = Math.max(2.5, spec.dimensions.length / 90)
  const halfHeight = Math.max(0.7, spec.dimensions.width / 180)
  const points: THREE.Vector3[] = []
  for (let index = 0; index <= 12; index += 1) {
    const t = index / 12
    const x = -chord / 2 + t * chord
    const normalized = t
    const y = halfHeight * (0.1 + 0.85 * Math.sin(Math.PI * Math.pow(normalized, 0.78))) - halfHeight * 0.03
    points.push(new THREE.Vector3(x, y, 0.02))
  }
  return new THREE.CatmullRomCurve3(points)
}

function disposeObject(root: THREE.Object3D): void {
  root.traverse((object) => {
    const mesh = object as THREE.Mesh
    if (mesh.geometry) mesh.geometry.dispose()
  })
}

function ProceduralRibModel({ spec }: { spec: ModelSpecification }) {
  const geometry = useMemo(() => buildRibGeometry(spec), [spec.dimensions, spec.features])
  const capGeometry = useMemo(
    () => new THREE.TubeGeometry(buildCapCurve(spec), 48, 0.026, 8, false),
    [spec.dimensions],
  )
  const edges = useMemo(() => new THREE.EdgesGeometry(geometry, 24), [geometry])

  useEffect(() => {
    return () => {
      geometry.dispose()
      capGeometry.dispose()
      edges.dispose()
    }
  }, [geometry, capGeometry, edges])

  const mode = spec.displayMode
  const isVisible = (id: string) => spec.features.find((feature) => feature.id === id)?.visible ?? true

  return (
    <group rotation={[0, 0, 0]}>
      <mesh geometry={geometry} castShadow receiveShadow>
        {mode === 'wireframe' ? (
          <meshBasicMaterial color="#4da3ff" wireframe transparent opacity={0.9} />
        ) : (
          <meshStandardMaterial
            color={mode === 'mesh' ? '#2b8cff' : '#5b9bd5'}
            metalness={0.58}
            roughness={0.34}
            side={THREE.DoubleSide}
            transparent={mode === 'mesh'}
            opacity={mode === 'mesh' ? 0.78 : 1}
          />
        )}
      </mesh>

      {(mode === 'mesh' || mode === 'wireframe') && (
        <lineSegments geometry={edges}>
          <lineBasicMaterial color="#7fd4ff" transparent opacity={0.55} />
        </lineSegments>
      )}

      {isVisible('cap-flange') && (
        <mesh geometry={capGeometry} castShadow>
          <meshStandardMaterial color="#4fd8e8" metalness={0.7} roughness={0.25} />
        </mesh>
      )}

      {isVisible('stiffener-ribs') &&
        [0.3, 0.5, 0.7].map((ratio) => (
          <mesh key={ratio} position={[(ratio - 0.5) * (spec.dimensions.length / 90), 0, 0]} castShadow>
            <boxGeometry args={[0.045, spec.dimensions.width / 110, 0.34]} />
            <meshStandardMaterial color="#4da3ff" metalness={0.5} roughness={0.4} transparent opacity={0.85} />
          </mesh>
        ))}

      {isVisible('fastener-pattern') &&
        Array.from({ length: 9 }, (_, index) => {
          const ratio = index / 8
          const x = -Math.max(2.5, spec.dimensions.length / 90) / 2 + ratio * Math.max(2.5, spec.dimensions.length / 90)
          const y = -Math.max(0.7, spec.dimensions.width / 180) * 0.42
          return (
            <mesh key={index} position={[x, y, 0.16]}>
              <sphereGeometry args={[0.028, 10, 10]} />
              <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.2} />
            </mesh>
          )
        })}
    </group>
  )
}

function GlbRibModel({ buffer, mode, onError }: { buffer: ArrayBuffer; mode: ModelSpecification['displayMode']; onError?: (message: string) => void }) {
  const [scene, setScene] = useState<THREE.Group | null>(null)

  useEffect(() => {
    setScene(null)
    let cancelled = false
    let parsed: THREE.Group | null = null
    const loader = new GLTFLoader()
    try {
      loader.parse(buffer.slice(0), '', (gltf) => {
        try {
          if (cancelled) {
            disposeObject(gltf.scene)
            return
          }
          const box = new THREE.Box3().setFromObject(gltf.scene)
          const center = box.getCenter(new THREE.Vector3())
          const size = box.getSize(new THREE.Vector3())
          const maxDimension = Math.max(size.x, size.y, size.z) || 1
          const scale = 4.2 / maxDimension
          const wrapper = new THREE.Group()
          gltf.scene.position.sub(center)
          wrapper.add(gltf.scene)
          wrapper.scale.setScalar(scale)
          parsed = wrapper
          setScene(wrapper)
        } catch (error) {
          onError?.(error instanceof Error ? error.message : 'Unable to display the geometry GLB artifact.')
        }
      }, (error) => {
        if (!cancelled) {
          const message = error instanceof Error ? error.message : String(error)
          onError?.(message || 'Unable to parse the geometry GLB artifact.')
        }
      })
    } catch (error) {
      onError?.(error instanceof Error ? error.message : 'Unable to parse the geometry GLB artifact.')
    }
    return () => {
      cancelled = true
      if (parsed) disposeObject(parsed)
    }
  }, [buffer])

  const material = useMemo(() => {
    if (mode === 'wireframe') {
      return new THREE.MeshBasicMaterial({ color: '#4da3ff', wireframe: true, transparent: true, opacity: 0.9 })
    }
    if (mode === 'mesh') {
      return new THREE.MeshStandardMaterial({
        color: '#2b8cff',
        metalness: 0.42,
        roughness: 0.38,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.62,
      })
    }
    return new THREE.MeshStandardMaterial({
      color: '#5b9bd5',
      metalness: 0.58,
      roughness: 0.34,
      side: THREE.DoubleSide,
    })
  }, [mode])

  useEffect(() => () => material.dispose(), [material])

  useEffect(() => {
    if (!scene) return
    const edgeMaterial = mode === 'mesh'
      ? new THREE.LineBasicMaterial({ color: '#7fd4ff', transparent: true, opacity: 0.55 })
      : null
    const overlays: THREE.LineSegments[] = []
    scene.traverse((object) => {
      const mesh = object as THREE.Mesh
      if (!mesh.isMesh) return
      mesh.material = material
      mesh.castShadow = mode !== 'wireframe'
      mesh.receiveShadow = mode !== 'wireframe'
      if (edgeMaterial && mode === 'mesh') {
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 24), edgeMaterial)
        edges.userData.aeroguardEdgeOverlay = true
        mesh.add(edges)
        overlays.push(edges)
      }
    })
    return () => {
      for (const overlay of overlays) {
        overlay.parent?.remove(overlay)
        overlay.geometry.dispose()
      }
      edgeMaterial?.dispose()
    }
  }, [scene, mode, material])

  if (!scene) return null
  return <primitive object={scene} />
}

export interface RibModelProps {
  spec: ModelSpecification
  /** Validated canonical GLB bytes from the Geometry Agent artifact endpoint. */
  glbBuffer?: ArrayBuffer | null
  /** When true, never display illustrative procedural geometry in place of the canonical artifact. */
  canonicalRequired?: boolean
  onGlbError?: (message: string) => void
  /** Geometry kind from the canonical specification. Used to avoid showing
   *  wing-rib geometry for non-rib component types. */
  geometryKind?: string | null
}

export function RibModel({ spec, glbBuffer = null, canonicalRequired = false, onGlbError, geometryKind }: RibModelProps) {
  if (glbBuffer) {
    return <GlbRibModel buffer={glbBuffer} mode={spec.displayMode} onError={onGlbError} />
  }
  if (canonicalRequired) {
    return null
  }
  // Only show illustrative geometry for wing rib or unknown geometry kinds.
  // For other geometry types (i_beam, box_beam, rectangular_plate), render
  // nothing from inside the R3F Canvas: DOM elements like <div>/<span> are not
  // valid three.js objects and crash the Canvas. ModelingStudio shows the
  // explanatory placeholder overlay outside the Canvas instead.
  if (!supportsIllustrativeRibPreview(geometryKind)) {
    return null
  }
  return <ProceduralRibModel spec={spec} />
}
