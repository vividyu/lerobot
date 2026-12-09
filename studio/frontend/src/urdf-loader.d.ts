declare module 'urdf-loader' {
  import * as THREE from 'three'

  export interface URDFJoint extends THREE.Object3D {
    urdfNode?: Element
    jointType?: string
    axis?: THREE.Vector3
    limit?: { lower: number; upper: number }
    angle?: number
    jointValue?: number[]
    setJointValue: (...values: number[]) => boolean
  }

  export interface URDFRobot extends THREE.Object3D {
    robotName: string
    urdfRobotNode: Element
    frames: Record<string, THREE.Object3D>
    links: Record<string, THREE.Object3D>
    joints: Record<string, URDFJoint>
    setJointValue: (jointName: string, ...angle: number[]) => boolean
    setJointValues: (values: Record<string, number>) => boolean
  }

  export default class URDFLoader {
    manager: THREE.LoadingManager
    packages: string | Record<string, string> | ((pkg: string) => string)
    workingPath: string
    fetchOptions: RequestInit
    parseVisual: boolean
    parseCollision: boolean
    loadMeshCb?: (
      path: string,
      manager: THREE.LoadingManager,
      onComplete: (obj: THREE.Object3D | null, err?: unknown) => void,
    ) => void

    constructor(manager?: THREE.LoadingManager)
    load(
      urdf: string,
      onComplete: (robot: URDFRobot) => void,
      onProgress?: (event: ProgressEvent) => void,
      onError?: (error: unknown) => void,
    ): void
    parse(content: string | Document, workingPath?: string): URDFRobot
  }
}
