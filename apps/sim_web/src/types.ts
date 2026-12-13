/**
 * types.ts -- the shapes the simulator returns.
 *
 * These mirror `sim/world.py` and `sim/params.py` exactly. They are written out here
 * rather than generated because the two sides change together and a mismatch shows up
 * immediately as a broken canvas, which is cheaper than a codegen step.
 */

export interface Wall {
  x1: number
  y1: number
  x2: number
  y2: number
  thickness: number
  height: number
}

export interface SimObject {
  kind: string
  x: number
  y: number
  yaw: number
  state?: string
  id?: string
}

export interface World {
  walls: Wall[]
  objects: SimObject[]
}

export interface CatalogEntry {
  kind: string
  label: string
  width_m: number
  depth_m: number
  height_m: number
  parts: number
  color: [number, number, number]
}

export interface GodSnapshot {
  true: { x: number; y: number; yaw_deg: number }
  odom: { x: number; y: number; yaw_deg: number }
  yaw_error_deg: number
  posture: string
  velocity: [number, number, number]
  stats: {
    commands: number
    dropped: number
    collisions: number
    distance_m: number
    turned_deg: number
  }
  lidar: { voxels: number; frames: number; voxel_m: number; decay_s: number }
  battery: number
  camera_height_m: number | null
  cloud: [number, number, number][]
  cloud_total: number
}

export interface LidarParams {
  elev_min_deg: number
  elev_max_deg: number
  elev_steps: number
  azimuth_step_deg: number
  max_range_m: number
  voxel_m: number
  decay_s: number
  dedupe: boolean
  noise_m: number
  dropout: number
  min_width_m: number
  thin_loss: number
}

export interface MotionParams {
  max_speed_ms: number
  max_vyaw: number
  accel_ms2: number
  yaw_accel: number
  drift_over_m: number
  drift_lateral_m: number
  drift_sign: number
  publish_hz: number
  enforce_publish_hz: boolean
  starve_after_s: number
  drop_probability: number
  drop_duration_s: number
  yaw_bias_deg: number
  yaw_drift_deg_per_min: number
}

export interface CameraParams {
  width_px: number
  height_px: number
  fov_deg: number
  standing_height_m: number
  sitting_height_m: number
  pitch_deg: number
  render_scale: number
  shade: boolean
  floor_texture: boolean
}

export interface SimParams {
  seed: number
  lidar: LidarParams
  motion: MotionParams
  camera: CameraParams
  collision_stops: boolean
  allow_collision: boolean
  enforce_safety: boolean
}

/** Editor modes. */
export type Mode = 'select' | 'wall' | 'object'
