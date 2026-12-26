//! Vehicle dynamics, tyre model, suspension and collision simulation.
//!
//! All physics runs in SI units in a top-down plane:
//!   x = east, y = north, z = up (out of the screen).
//! Body frame: x = forward, y = left, z = up.
//! See MATH.md for the derivation and the Stewart *Calculus* references.

use std::f64::consts::PI;

pub const GRAVITY: f64 = 9.81;
/// Smallest reference speed used for slip ratios / slip angles (m/s).
/// This regularises the tyre model at standstill so the ODE is not stiff.
const V_MIN: f64 = 2.0;
/// Implicit wheel-spin linearisation step (rad/s).
const DW_PROBE: f64 = 0.25;

/// Semi-trailer fifth-wheel / kingpin geometry (body-frame x, metres).
pub const SEMI_JOINT_X: f64 = -1.0;
pub const SEMI_KINGPIN_X: f64 = 4.2;
/// Centre of the trailer tandem axles in the trailer frame.
pub const SEMI_TRAILER_AXLE_X: f64 = -6.05;
pub const SEMI_TRAILER_MASS: f64 = 16_000.0;

/// Fraction of the trailer weight carried by its tandem wheels; the rest is
/// carried by the tractor fifth wheel.  Computed from the lever arms about the
/// trailer centre of mass: N_axles = x_kingpin / (x_kingpin - x_axles) * m g.
pub fn semi_trailer_axle_share() -> f64 {
    SEMI_KINGPIN_X / (SEMI_KINGPIN_X - SEMI_TRAILER_AXLE_X)
}
pub fn semi_kingpin_load() -> f64 {
    SEMI_TRAILER_MASS * GRAVITY * (1.0 - semi_trailer_axle_share())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

impl V2 {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn add(self, o: V2) -> V2 {
        V2::new(self.x + o.x, self.y + o.y)
    }
    pub fn sub(self, o: V2) -> V2 {
        V2::new(self.x - o.x, self.y - o.y)
    }
    pub fn mul(self, s: f64) -> V2 {
        V2::new(self.x * s, self.y * s)
    }
    pub fn dot(self, o: V2) -> f64 {
        self.x * o.x + self.y * o.y
    }
    /// 2-D scalar cross product a x b = a.x*b.y - a.y*b.x.
    pub fn cross(self, o: V2) -> f64 {
        self.x * o.y - self.y * o.x
    }
    pub fn len(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    pub fn rotate(self, angle: f64) -> V2 {
        let (s, c) = angle.sin_cos();
        V2::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }
}

pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

/// Smoothly move `current` toward `target` by at most `max_delta`.
pub fn approach(current: f64, target: f64, max_delta: f64) -> f64 {
    if target > current {
        (current + max_delta).min(target)
    } else {
        (current - max_delta).max(target)
    }
}

/// Wrap an angle into (-pi, pi].
pub fn wrap_angle(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a <= -PI {
        a += 2.0 * PI;
    }
    a
}

// ---------------------------------------------------------------------------
// Vehicle specification
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct WheelSpec {
    pub name: &'static str,
    /// Position in the body frame: x forward, y left (metres).
    pub pos: V2,
    pub steerable: bool,
    pub driven: bool,
    pub handbrake: bool,
    pub radius: f64,
    pub inertia: f64,
    /// Static normal load at rest (N), computed from the weight distribution.
    pub static_load: f64,
    pub spring_k: f64,
    pub damper_comp: f64,
    pub damper_reb: f64,
    /// Maximum drive torque delivered to this wheel (N m).
    pub max_drive_torque: f64,
    /// Maximum brake torque on this wheel at full brake input (N m).
    pub max_brake_torque: f64,
    pub handbrake_torque: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VehicleKind {
    Car,
    Bus,
    Truck,
    Semi,
}

impl VehicleKind {
    pub const ALL: [VehicleKind; 4] = [
        VehicleKind::Car,
        VehicleKind::Bus,
        VehicleKind::Truck,
        VehicleKind::Semi,
    ];
    pub fn next(self) -> VehicleKind {
        match self {
            VehicleKind::Car => VehicleKind::Bus,
            VehicleKind::Bus => VehicleKind::Truck,
            VehicleKind::Truck => VehicleKind::Semi,
            VehicleKind::Semi => VehicleKind::Car,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            VehicleKind::Car => "CAR",
            VehicleKind::Bus => "BUS",
            VehicleKind::Truck => "TRUCK",
            VehicleKind::Semi => "SEMI",
        }
    }
}

#[derive(Clone, Debug)]
pub struct VehicleSpec {
    pub kind: VehicleKind,
    pub name: &'static str,
    pub mass: f64,
    pub izz: f64,
    pub ipitch: f64,
    pub iroll: f64,
    /// Height of the centre of mass above the road (m) - arm of the
    /// longitudinal / lateral forces producing pitch and roll moments.
    pub h_cg: f64,
    pub length: f64,
    pub width: f64,
    pub wheelbase: f64,
    pub max_steer: f64,
    pub steer_rate: f64,
    /// Speed-dependent steering limit: maximum lateral acceleration used to
    /// choose the steering limit (m/s^2).
    pub max_lat_accel: f64,
    /// Tyre-road friction coefficient (dry asphalt).
    pub mu: f64,
    /// tanh slope of the longitudinal slip curve.
    pub k_kappa: f64,
    /// tanh slope of the lateral slip-angle curve.
    pub k_alpha: f64,
    pub rolling_res: f64,
    /// F_drag = drag_coeff * v^2  (i.e. 0.5 * rho * Cd * A).
    pub drag_coeff: f64,
    pub v_max: f64,
    pub v_reverse: f64,
    /// Collision hull: circles along the body x axis + common radius.
    pub collision_offsets: Vec<f64>,
    pub collision_radius: f64,
    pub wheels: Vec<WheelSpec>,
    // Colours for the renderer (linear RGB, 0..1).
    pub body_color: [f32; 3],
    pub accent_color: [f32; 3],
}

/// Compute static normal loads N0_i = c0 + c1 * x_i such that
///   sum N_i = m g        and        sum x_i N_i = 0
/// (symmetric left/right layout, centre of mass at x = 0).
fn apply_static_loads_with(spec: &mut VehicleSpec, total: f64, moment: f64) {
    let n = spec.wheels.len() as f64;
    let sum_x: f64 = spec.wheels.iter().map(|w| w.pos.x).sum();
    let sum_x2: f64 = spec.wheels.iter().map(|w| w.pos.x * w.pos.x).sum();
    // n*c0 + sum_x*c1 = total,   sum_x*c0 + sum_x2*c1 = moment
    let det = n * sum_x2 - sum_x * sum_x;
    if det.abs() < 1e-9 {
        for w in &mut spec.wheels {
            w.static_load = (total / n).max(0.0);
        }
        return;
    }
    let c0 = (total * sum_x2 - sum_x * moment) / det;
    let c1 = (n * moment - sum_x * total) / det;
    for w in &mut spec.wheels {
        w.static_load = (c0 + c1 * w.pos.x).max(0.0);
    }
}

fn apply_static_loads(spec: &mut VehicleSpec) {
    let mg = spec.mass * GRAVITY;
    apply_static_loads_with(spec, mg, 0.0);
}

fn fill_collision_hull(spec: &mut VehicleSpec) {
    let half_len = spec.length * 0.5;
    let radius = spec.collision_radius;
    let half_span = (half_len - radius).max(0.0);
    let n = ((2.0 * half_span) / (0.9 * radius)).ceil() as usize + 1;
    let n = n.clamp(2, 12);
    spec.collision_offsets = if n == 2 {
        vec![-half_span, half_span]
    } else {
        (0..n)
            .map(|i| -half_span + 2.0 * half_span * i as f64 / (n - 1) as f64)
            .collect()
    };
}

pub fn build_spec(kind: VehicleKind) -> VehicleSpec {
    let mut spec = match kind {
        VehicleKind::Car => {
            let mut wheels = Vec::new();
            let defs = [
                ("FL", 1.10, 0.78, true, false),
                ("FR", 1.10, -0.78, true, false),
                ("RL", -1.60, 0.78, false, true),
                ("RR", -1.60, -0.78, false, true),
            ];
            for (name, x, y, steer, drive) in defs {
                wheels.push(WheelSpec {
                    name,
                    pos: V2::new(x, y),
                    steerable: steer,
                    driven: drive,
                    handbrake: !steer,
                    radius: 0.32,
                    inertia: 1.2,
                    static_load: 0.0,
                    spring_k: 23_000.0,
                    damper_comp: 1_500.0,
                    damper_reb: 2_200.0,
                    max_drive_torque: if drive { 1_400.0 } else { 0.0 },
                    max_brake_torque: if steer { 1_750.0 } else { 1_100.0 },
                    handbrake_torque: if drive { 3_200.0 } else { 0.0 },
                });
            }
            VehicleSpec {
                kind,
                name: "SPORT SEDAN",
                mass: 1_500.0,
                izz: 2_400.0,
                ipitch: 2_600.0,
                iroll: 620.0,
                h_cg: 0.55,
                length: 4.4,
                width: 1.8,
                wheelbase: 2.7,
                max_steer: 0.56,
                steer_rate: 3.2,
                max_lat_accel: 0.78 * GRAVITY,
                mu: 1.05,
                k_kappa: 9.0,
                k_alpha: 8.0,
                rolling_res: 0.014,
                drag_coeff: 0.42,
                v_max: 48.0,
                v_reverse: 9.0,
                collision_offsets: Vec::new(),
                collision_radius: 0.92,
                wheels,
                body_color: [0.86, 0.20, 0.18],
                accent_color: [0.98, 0.72, 0.22],
            }
        }
        VehicleKind::Bus => {
            let mut wheels = Vec::new();
            let defs = [
                ("FL", 3.00, 1.03, true, false),
                ("FR", 3.00, -1.03, true, false),
                ("RL", -3.00, 1.03, false, true),
                ("RR", -3.00, -1.03, false, true),
            ];
            for (name, x, y, steer, drive) in defs {
                wheels.push(WheelSpec {
                    name,
                    pos: V2::new(x, y),
                    steerable: steer,
                    driven: drive,
                    handbrake: !steer,
                    radius: 0.50,
                    inertia: 14.0,
                    static_load: 0.0,
                    spring_k: 190_000.0,
                    damper_comp: 20_000.0,
                    damper_reb: 28_000.0,
                    max_drive_torque: if drive { 9_500.0 } else { 0.0 },
                    max_brake_torque: if steer { 7_800.0 } else { 6_200.0 },
                    handbrake_torque: if drive { 45_000.0 } else { 0.0 },
                });
            }
            VehicleSpec {
                kind,
                name: "CITY BUS",
                mass: 12_500.0,
                izz: 140_000.0,
                ipitch: 160_000.0,
                iroll: 16_800.0,
                h_cg: 1.35,
                length: 12.0,
                width: 2.55,
                wheelbase: 6.0,
                max_steer: 0.50,
                steer_rate: 2.2,
                max_lat_accel: 0.42 * GRAVITY,
                mu: 0.92,
                k_kappa: 8.5,
                k_alpha: 7.5,
                rolling_res: 0.015,
                drag_coeff: 2.7,
                v_max: 27.0,
                v_reverse: 6.0,
                collision_offsets: Vec::new(),
                collision_radius: 1.30,
                wheels,
                body_color: [0.95, 0.67, 0.12],
                accent_color: [0.20, 0.32, 0.55],
            }
        }
        VehicleKind::Truck => {
            let mut wheels = Vec::new();
            let defs = [
                ("FL", 3.40, 1.05, true, false),
                ("FR", 3.40, -1.05, true, false),
                ("R1L", -1.80, 1.05, false, true),
                ("R1R", -1.80, -1.05, false, true),
                ("R2L", -3.20, 1.05, false, true),
                ("R2R", -3.20, -1.05, false, true),
            ];
            for (name, x, y, steer, drive) in defs {
                wheels.push(WheelSpec {
                    name,
                    pos: V2::new(x, y),
                    steerable: steer,
                    driven: drive,
                    handbrake: !steer,
                    radius: 0.50,
                    inertia: 16.0,
                    static_load: 0.0,
                    spring_k: 230_000.0,
                    damper_comp: 22_000.0,
                    damper_reb: 30_000.0,
                    max_drive_torque: if drive { 7_200.0 } else { 0.0 },
                    max_brake_torque: if steer { 9_000.0 } else { 5_200.0 },
                    handbrake_torque: if drive { 40_000.0 } else { 0.0 },
                });
            }
            VehicleSpec {
                kind,
                name: "BOX TRUCK",
                mass: 18_000.0,
                izz: 145_000.0,
                ipitch: 150_000.0,
                iroll: 23_000.0,
                h_cg: 1.45,
                length: 9.6,
                width: 2.55,
                wheelbase: 5.9,
                max_steer: 0.52,
                steer_rate: 2.2,
                max_lat_accel: 0.38 * GRAVITY,
                mu: 0.90,
                k_kappa: 8.5,
                k_alpha: 7.5,
                rolling_res: 0.015,
                drag_coeff: 3.0,
                v_max: 28.0,
                v_reverse: 6.0,
                collision_offsets: Vec::new(),
                collision_radius: 1.30,
                wheels,
                body_color: [0.25, 0.62, 0.42],
                accent_color: [0.85, 0.87, 0.90],
            }
        }
        VehicleKind::Semi => {
            // 6x4 tractor unit; the trailer is a separate rigid body joined at
            // the fifth wheel (see Trailer and Vehicle::step_semi).
            let mut wheels = Vec::new();
            let defs = [
                ("FL", 2.00, 1.05, true, false),
                ("FR", 2.00, -1.05, true, false),
                ("R1L", -1.30, 1.05, false, true),
                ("R1R", -1.30, -1.05, false, true),
                ("R2L", -2.60, 1.05, false, true),
                ("R2R", -2.60, -1.05, false, true),
            ];
            for (name, x, y, steer, drive) in defs {
                wheels.push(WheelSpec {
                    name,
                    pos: V2::new(x, y),
                    steerable: steer,
                    driven: drive,
                    handbrake: !steer,
                    radius: 0.52,
                    inertia: 16.0,
                    static_load: 0.0,
                    spring_k: 140_000.0,
                    damper_comp: 11_000.0,
                    damper_reb: 15_000.0,
                    max_drive_torque: if drive { 7_500.0 } else { 0.0 },
                    max_brake_torque: if steer { 7_000.0 } else { 5_200.0 },
                    handbrake_torque: if drive { 45_000.0 } else { 0.0 },
                });
            }
            VehicleSpec {
                kind,
                name: "SEMI TRUCK",
                mass: 8_000.0,
                izz: 34_000.0,
                ipitch: 34_000.0,
                iroll: 10_000.0,
                h_cg: 1.25,
                length: 6.4,
                width: 2.5,
                wheelbase: 3.95,
                max_steer: 0.55,
                steer_rate: 2.2,
                max_lat_accel: 0.36 * GRAVITY,
                mu: 0.90,
                k_kappa: 8.5,
                k_alpha: 7.5,
                rolling_res: 0.015,
                drag_coeff: 3.2,
                v_max: 26.0,
                v_reverse: 5.0,
                collision_offsets: Vec::new(),
                collision_radius: 1.30,
                wheels,
                body_color: [0.16, 0.36, 0.72],
                accent_color: [0.90, 0.92, 0.96],
            }
        }
    };
    if kind == VehicleKind::Semi {
        // The tractor carries its own weight plus the static fifth-wheel load.
        let kp = semi_kingpin_load();
        let tractor_weight = spec.mass * GRAVITY;
        apply_static_loads_with(&mut spec, tractor_weight + kp, SEMI_JOINT_X * kp);
    } else {
        apply_static_loads(&mut spec);
    }
    fill_collision_hull(&mut spec);
    spec
}

/// Build the trailer rigid body belonging to the semi (tandem-axle box trailer).
pub fn build_trailer_spec() -> VehicleSpec {
    let mut wheels = Vec::new();
    let defs = [
        ("T1L", -5.40, 1.05),
        ("T1R", -5.40, -1.05),
        ("T2L", -6.70, 1.05),
        ("T2R", -6.70, -1.05),
    ];
    for (name, x, y) in defs {
        wheels.push(WheelSpec {
            name,
            pos: V2::new(x, y),
            steerable: false,
            driven: false,
            handbrake: false,
            radius: 0.50,
            inertia: 18.0,
            static_load: 0.0,
            spring_k: 180_000.0,
            damper_comp: 14_000.0,
            damper_reb: 19_000.0,
            max_drive_torque: 0.0,
            max_brake_torque: 3_800.0,
            handbrake_torque: 0.0,
        });
    }
    let mut spec = VehicleSpec {
        kind: VehicleKind::Semi,
        name: "SEMI TRAILER",
        mass: SEMI_TRAILER_MASS,
        izz: 230_000.0,
        ipitch: 250_000.0,
        iroll: 22_000.0,
        h_cg: 1.60,
        length: 13.5,
        width: 2.55,
        wheelbase: 0.0,
        max_steer: 0.0,
        steer_rate: 0.0,
        max_lat_accel: 0.36 * GRAVITY,
        mu: 0.90,
        k_kappa: 8.5,
        k_alpha: 7.5,
        rolling_res: 0.015,
        drag_coeff: 0.8,
        v_max: 26.0,
        v_reverse: 5.0,
        collision_offsets: Vec::new(),
        collision_radius: 1.30,
        wheels,
        body_color: [0.86, 0.87, 0.90],
        accent_color: [0.18, 0.38, 0.74],
    };
    let axle_total = SEMI_TRAILER_MASS * GRAVITY * semi_trailer_axle_share();
    apply_static_loads_with(&mut spec, axle_total, SEMI_TRAILER_AXLE_X * axle_total);
    fill_collision_hull(&mut spec);
    spec
}

// ---------------------------------------------------------------------------
// Course: obstacles, checkpoints, walls
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BoxObstacle {
    pub x: f64,
    pub y: f64,
    pub hx: f64,
    pub hy: f64,
}

#[derive(Clone, Debug)]
pub struct CircleObstacle {
    pub x: f64,
    pub y: f64,
    pub r: f64,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub x: f64,
    pub y: f64,
    pub r: f64,
}

#[derive(Clone, Debug)]
pub struct Course {
    pub half_x: f64,
    pub half_y: f64,
    pub start_x: f64,
    pub start_y: f64,
    pub start_theta: f64,
    pub boxes: Vec<BoxObstacle>,
    pub circles: Vec<CircleObstacle>,
    pub checkpoints: Vec<Checkpoint>,
}

impl Course {
    pub fn default_course() -> Self {
        Self {
            half_x: 34.0,
            half_y: 21.0,
            start_x: -19.0,
            start_y: -8.0,
            start_theta: 0.0,
            boxes: vec![
                BoxObstacle {
                    x: 0.0,
                    y: 2.0,
                    hx: 5.5,
                    hy: 3.5,
                },
                BoxObstacle {
                    x: 4.0,
                    y: 18.5,
                    hx: 3.0,
                    hy: 1.0,
                },
                BoxObstacle {
                    x: 14.0,
                    y: -11.0,
                    hx: 3.0,
                    hy: 1.0,
                },
                BoxObstacle {
                    x: 21.0,
                    y: 15.0,
                    hx: 2.5,
                    hy: 2.0,
                },
                BoxObstacle {
                    x: -22.0,
                    y: -13.0,
                    hx: 3.5,
                    hy: 1.0,
                },
                BoxObstacle {
                    x: 8.0,
                    y: 16.0,
                    hx: 3.0,
                    hy: 1.0,
                },
            ],
            circles: vec![
                CircleObstacle {
                    x: 12.0,
                    y: 5.5,
                    r: 1.0,
                },
                CircleObstacle {
                    x: -15.0,
                    y: -17.0,
                    r: 1.1,
                },
                CircleObstacle {
                    x: 22.0,
                    y: 1.0,
                    r: 1.5,
                },
                CircleObstacle {
                    x: -8.0,
                    y: -15.0,
                    r: 0.8,
                },
                CircleObstacle {
                    x: 8.5,
                    y: -15.0,
                    r: 0.8,
                },
                CircleObstacle {
                    x: -30.0,
                    y: -18.0,
                    r: 1.0,
                },
                CircleObstacle {
                    x: 26.0,
                    y: 13.0,
                    r: 1.1,
                },
            ],
            checkpoints: vec![
                Checkpoint {
                    x: -13.0,
                    y: -12.0,
                    r: 4.0,
                },
                Checkpoint {
                    x: 0.0,
                    y: -11.5,
                    r: 4.0,
                },
                Checkpoint {
                    x: 18.0,
                    y: -8.0,
                    r: 4.0,
                },
                Checkpoint {
                    x: 27.0,
                    y: 3.0,
                    r: 4.0,
                },
                Checkpoint {
                    x: 16.0,
                    y: 12.5,
                    r: 4.0,
                },
                Checkpoint {
                    x: 0.0,
                    y: 14.5,
                    r: 4.0,
                },
                Checkpoint {
                    x: -16.0,
                    y: 12.5,
                    r: 4.0,
                },
                Checkpoint {
                    x: -27.0,
                    y: 4.0,
                    r: 4.0,
                },
            ],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub next_cp: usize,
    pub lap_time: f64,
    pub best_lap: Option<f64>,
    pub laps: u32,
    pub cp_flash: f64,
}

impl Progress {
    pub fn new() -> Self {
        Self {
            next_cp: 0,
            lap_time: 0.0,
            best_lap: None,
            laps: 0,
            cp_flash: 0.0,
        }
    }
    pub fn reset(&mut self) {
        self.next_cp = 0;
        self.lap_time = 0.0;
        self.cp_flash = 0.0;
    }
    /// Advance the checkpoint / lap logic. Returns true when a lap just ended.
    pub fn update(&mut self, vehicle: &Vehicle, course: &Course, dt: f64) -> bool {
        self.lap_time += dt;
        self.cp_flash = (self.cp_flash - dt).max(0.0);
        if course.checkpoints.is_empty() {
            return false;
        }
        let cp = &course.checkpoints[self.next_cp];
        let dx = vehicle.x - cp.x;
        let dy = vehicle.y - cp.y;
        if dx * dx + dy * dy <= cp.r * cp.r {
            self.next_cp += 1;
            self.cp_flash = 0.6;
            if self.next_cp >= course.checkpoints.len() {
                self.next_cp = 0;
                self.laps += 1;
                let t = self.lap_time;
                self.lap_time = 0.0;
                if self.best_lap.map(|b| t < b).unwrap_or(true) {
                    self.best_lap = Some(t);
                }
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// -1..1: positive = forward drive torque, negative = reverse.
    pub throttle: f64,
    /// 0..1 brake pedal.
    pub brake: f64,
    /// -1..1 steering (positive = left).
    pub steer: f64,
    pub handbrake: bool,
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct WheelState {
    pub spec: WheelSpec,
    pub steer: f64,
    pub omega: f64,
    pub kappa: f64,
    pub slip_angle: f64,
    pub vx_w: f64,
    pub vy_w: f64,
    /// Tyre forces in the wheel frame (N).
    pub fx: f64,
    pub fy: f64,
    /// Tyre forces in the body frame (N).
    pub fx_body: f64,
    pub fy_body: f64,
    pub grip_limit: f64,
    pub drive_torque: f64,
    pub brake_torque: f64,
    /// Net torque acting to spin the wheel (N m).
    pub net_torque: f64,
    /// Suspension displacement of the body attachment point (m, + up).
    pub d: f64,
    pub dd: f64,
    pub spring_force: f64,
    pub damper_force: f64,
    pub normal_load: f64,
    pub a_lat: f64,
    /// World position of the wheel hub (for rendering).
    pub world_pos: V2,
}

#[derive(Clone, Debug)]
pub struct Trailer {
    pub spec: VehicleSpec,
    pub x: f64,
    pub y: f64,
    pub theta: f64,
    pub u: f64,
    pub v: f64,
    pub yaw_rate: f64,
    pub ax: f64,
    pub ay: f64,
    pub yaw_acc: f64,
    pub z: f64,
    pub pitch: f64,
    pub roll: f64,
    pub vz: f64,
    pub vpitch: f64,
    pub vroll: f64,
    pub wheels: Vec<WheelState>,
    /// World-frame force exerted by the tractor on the trailer at the kingpin.
    pub joint_force: V2,
    /// Articulation angle theta_trailer - theta_tractor (rad).
    pub articulation: f64,
    pub articulation_rate: f64,
    pub collisions: u32,
    pub impact_speed: f64,
    pub trail: Vec<V2>,
    pub trail_timer: f64,
}

fn fresh_wheels(spec: &VehicleSpec) -> Vec<WheelState> {
    spec.wheels
        .iter()
        .map(|w| WheelState {
            spec: w.clone(),
            steer: 0.0,
            omega: 0.0,
            kappa: 0.0,
            slip_angle: 0.0,
            vx_w: 0.0,
            vy_w: 0.0,
            fx: 0.0,
            fy: 0.0,
            fx_body: 0.0,
            fy_body: 0.0,
            grip_limit: 0.0,
            drive_torque: 0.0,
            brake_torque: 0.0,
            net_torque: 0.0,
            d: 0.0,
            dd: 0.0,
            spring_force: 0.0,
            damper_force: 0.0,
            normal_load: w.static_load,
            a_lat: 0.0,
            world_pos: V2::default(),
        })
        .collect()
}

impl Trailer {
    fn new(spec: VehicleSpec, joint_world: V2, theta: f64) -> Self {
        let kingpin = V2::new(SEMI_KINGPIN_X, 0.0).rotate(theta);
        let wheels = fresh_wheels(&spec);
        let mut tr = Self {
            spec,
            x: joint_world.x - kingpin.x,
            y: joint_world.y - kingpin.y,
            theta,
            u: 0.0,
            v: 0.0,
            yaw_rate: 0.0,
            ax: 0.0,
            ay: 0.0,
            yaw_acc: 0.0,
            z: 0.0,
            pitch: 0.0,
            roll: 0.0,
            vz: 0.0,
            vpitch: 0.0,
            vroll: 0.0,
            wheels,
            joint_force: V2::default(),
            articulation: 0.0,
            articulation_rate: 0.0,
            collisions: 0,
            impact_speed: 0.0,
            trail: Vec::new(),
            trail_timer: 0.0,
        };
        tr.refresh_world_positions();
        tr
    }

    fn reset_at(&mut self, joint_world: V2, theta: f64) {
        let kingpin = V2::new(SEMI_KINGPIN_X, 0.0).rotate(theta);
        self.x = joint_world.x - kingpin.x;
        self.y = joint_world.y - kingpin.y;
        self.theta = theta;
        self.u = 0.0;
        self.v = 0.0;
        self.yaw_rate = 0.0;
        self.ax = 0.0;
        self.ay = 0.0;
        self.yaw_acc = 0.0;
        self.z = 0.0;
        self.pitch = 0.0;
        self.roll = 0.0;
        self.vz = 0.0;
        self.vpitch = 0.0;
        self.vroll = 0.0;
        self.joint_force = V2::default();
        self.articulation = 0.0;
        self.articulation_rate = 0.0;
        self.collisions = 0;
        self.impact_speed = 0.0;
        self.trail.clear();
        for w in &mut self.wheels {
            w.steer = 0.0;
            w.omega = 0.0;
            w.kappa = 0.0;
            w.slip_angle = 0.0;
            w.fx = 0.0;
            w.fy = 0.0;
            w.fx_body = 0.0;
            w.fy_body = 0.0;
            w.drive_torque = 0.0;
            w.brake_torque = 0.0;
            w.net_torque = 0.0;
            w.d = 0.0;
            w.dd = 0.0;
            w.spring_force = 0.0;
            w.damper_force = 0.0;
            w.normal_load = w.spec.static_load;
            w.a_lat = 0.0;
        }
        self.refresh_world_positions();
    }

    pub fn heading_dir(&self) -> V2 {
        V2::new(self.theta.cos(), self.theta.sin())
    }
    pub fn left_dir(&self) -> V2 {
        V2::new(-self.theta.sin(), self.theta.cos())
    }
    pub fn body_to_world(&self, local: V2) -> V2 {
        V2::new(self.x, self.y).add(local.rotate(self.theta))
    }
    pub fn world_velocity(&self) -> V2 {
        self.heading_dir()
            .mul(self.u)
            .add(self.left_dir().mul(self.v))
    }
    fn refresh_world_positions(&mut self) {
        for i in 0..self.wheels.len() {
            let p = self.wheels[i].spec.pos;
            self.wheels[i].world_pos = self.body_to_world(p);
        }
    }
}

/// One compact telemetry sample used by the live HUD strip charts.
#[derive(Clone, Copy, Debug, Default)]
pub struct TelemSample {
    pub speed: f32,
    pub ay: f32,
    pub steer: f32,
    /// Minimum / maximum normal load divided by static load across all wheels.
    pub load_min: f32,
    pub load_max: f32,
    /// Largest friction-circle utilisation (|F| / mu N) across all wheels.
    pub grip_max: f32,
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub spec: VehicleSpec,
    pub x: f64,
    pub y: f64,
    pub theta: f64,
    /// Body-frame velocities: u = forward, v = left, yaw_rate = CCW (rad/s).
    pub u: f64,
    pub v: f64,
    pub yaw_rate: f64,
    /// Specific forces (accelerations without gravity) in the body frame.
    pub ax: f64,
    pub ay: f64,
    pub yaw_acc: f64,
    /// Suspension body modes: heave z, pitch p (front up +), roll (left up +).
    pub z: f64,
    pub pitch: f64,
    pub roll: f64,
    pub vz: f64,
    pub vpitch: f64,
    pub vroll: f64,
    pub steer: f64,
    pub wheels: Vec<WheelState>,
    /// Optional articulated trailer (only for VehicleKind::Semi).
    pub trailer: Option<Trailer>,
    pub throttle: f64,
    pub brake: f64,
    pub steer_input: f64,
    pub handbrake: bool,
    pub collisions: u32,
    pub impact_speed: f64,
    /// Trail of the centre of gravity (world coordinates).
    pub trail: Vec<V2>,
    pub trail_timer: f64,
    /// Rolling telemetry history for the HUD strip charts (20 Hz, 12 s).
    pub history: Vec<TelemSample>,
    history_timer: f64,
}

/// Summary of all wheel forces and moments acting on one rigid body.
#[derive(Clone, Copy, Debug, Default)]
struct WheelAgg {
    fz_sum: f64,
    pitch_moment: f64,
    roll_moment: f64,
    tire_fx_sum: f64,
    tire_fy_sum: f64,
    yaw_torque: f64,
}

#[allow(clippy::too_many_arguments)]
fn process_wheels(
    spec: &VehicleSpec,
    wheels: &mut [WheelState],
    u: f64,
    v: f64,
    yaw_rate: f64,
    throttle: f64,
    brake: f64,
    handbrake: bool,
    z: f64,
    pitch: f64,
    roll: f64,
    vz: f64,
    vpitch: f64,
    vroll: f64,
    dt: f64,
) -> WheelAgg {
    let mut agg = WheelAgg::default();
    for i in 0..wheels.len() {
        // Suspension: deviation from static equilibrium.
        let pos = wheels[i].spec.pos;
        let d = z + pos.x * pitch + pos.y * roll;
        let dd = vz + pos.x * vpitch + pos.y * vroll;
        let k = wheels[i].spec.spring_k;
        let c = if dd < 0.0 {
            wheels[i].spec.damper_comp
        } else {
            wheels[i].spec.damper_reb
        };
        let f_spring = -k * d;
        let f_damper = -c * dd;
        let f_z = f_spring + f_damper;
        let static_load = wheels[i].spec.static_load;
        let normal_load = (static_load + f_z).max(0.0);

        // Contact-patch velocity in the body frame: V + omega x r.
        let vx_b = u - yaw_rate * pos.y;
        let vy_b = v + yaw_rate * pos.x;
        let delta = wheels[i].steer;
        let (sd, cd) = delta.sin_cos();
        let vx_w = vx_b * cd + vy_b * sd;
        let vy_w = -vx_b * sd + vy_b * cd;

        let radius = wheels[i].spec.radius;
        let omega = wheels[i].omega;
        let (fx, fy, d_fx_dw, kappa, alpha) =
            tire_forces(spec, normal_load, radius, omega, vx_w, vy_w);
        let fx_body = fx * cd - fy * sd;
        let fy_body = fx * sd + fy * cd;

        agg.fz_sum += f_z;
        agg.pitch_moment += pos.x * f_z;
        agg.roll_moment += pos.y * f_z;
        agg.tire_fx_sum += fx_body;
        agg.tire_fy_sum += fy_body;
        agg.yaw_torque += pos.x * fy_body - pos.y * fx_body;

        // Wheel spin dynamics (implicit in the tyre longitudinal force).
        let driven = wheels[i].spec.driven;
        let max_drive = wheels[i].spec.max_drive_torque;
        let max_brake = wheels[i].spec.max_brake_torque;
        let hb_spec = wheels[i].spec.handbrake;
        let hb_torque = wheels[i].spec.handbrake_torque;
        let inertia = wheels[i].spec.inertia;

        let t_drive = if driven {
            let vmax = if throttle >= 0.0 {
                spec.v_max
            } else {
                spec.v_reverse
            };
            let spin_speed = omega * radius;
            let dir = if throttle >= 0.0 { 1.0 } else { -1.0 };
            let factor = clamp(1.0 - (spin_speed * dir) / vmax, 0.04, 1.0);
            throttle * max_drive * factor
        } else {
            0.0
        };
        let mut t_brake = brake * max_brake;
        if handbrake && hb_spec {
            t_brake += hb_torque;
        }
        let t_roll = spec.rolling_res * normal_load * radius;
        let t_opp = t_brake + t_roll;
        let t_tire = -radius * fx;
        let denom = inertia + dt * radius * d_fx_dw;
        let (omega_new, net_torque);
        if omega.abs() < 1e-3 {
            let t_static = t_drive + t_tire;
            if t_static.abs() <= t_opp {
                omega_new = 0.0;
                net_torque = 0.0;
            } else {
                let dir = t_static.signum();
                let t_net = t_static - dir * t_opp;
                omega_new = dt * t_net / denom;
                net_torque = t_net;
            }
        } else {
            let dir = omega.signum();
            let t_net = t_drive - dir * t_opp + t_tire;
            let candidate = omega + dt * t_net / denom;
            if candidate * omega < 0.0 {
                omega_new = 0.0;
                net_torque = 0.0;
            } else {
                omega_new = candidate;
                net_torque = t_net;
            }
        }

        let w = &mut wheels[i];
        w.d = d;
        w.dd = dd;
        w.spring_force = f_spring;
        w.damper_force = f_damper;
        w.normal_load = normal_load;
        w.vx_w = vx_w;
        w.vy_w = vy_w;
        w.kappa = kappa;
        w.slip_angle = alpha;
        w.fx = fx;
        w.fy = fy;
        w.fx_body = fx_body;
        w.fy_body = fy_body;
        w.grip_limit = spec.mu * normal_load;
        w.drive_torque = t_drive;
        w.brake_torque = t_brake;
        w.net_torque = net_torque;
        w.omega = omega_new;
    }
    agg
}

fn world_to_body_vec(v: V2, theta: f64) -> V2 {
    let (s, c) = theta.sin_cos();
    V2::new(v.x * c + v.y * s, -v.x * s + v.y * c)
}

fn integrate_suspension(
    spec: &VehicleSpec,
    agg: &WheelAgg,
    z: &mut f64,
    pitch: &mut f64,
    roll: &mut f64,
    vz: &mut f64,
    vpitch: &mut f64,
    vroll: &mut f64,
    dt: f64,
) {
    let mass = spec.mass;
    let a_z = agg.fz_sum / mass;
    let a_pitch = (agg.pitch_moment + spec.h_cg * agg.tire_fx_sum) / spec.ipitch;
    let a_roll = (agg.roll_moment + spec.h_cg * agg.tire_fy_sum) / spec.iroll;
    *vz += a_z * dt;
    *z += *vz * dt;
    *vpitch += a_pitch * dt;
    *pitch += *vpitch * dt;
    *vroll += a_roll * dt;
    *roll += *vroll * dt;
    *z = clamp(*z, -0.5, 0.5);
    *pitch = clamp(*pitch, -0.25, 0.25);
    *roll = clamp(*roll, -0.25, 0.25);
}

fn set_wheel_lateral_accels(wheels: &mut [WheelState], ay: f64, yaw_acc: f64, yaw_rate: f64) {
    for w in wheels {
        let pos = w.spec.pos;
        w.a_lat = ay + yaw_acc * pos.x - yaw_rate * yaw_rate * pos.y;
    }
}

fn update_trail(trail: &mut Vec<V2>, timer: &mut f64, x: f64, y: f64, dt: f64) {
    *timer += dt;
    if *timer >= 0.025 {
        *timer = 0.0;
        trail.push(V2::new(x, y));
        if trail.len() > 420 {
            trail.remove(0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_collisions_body(
    spec: &VehicleSpec,
    course: &Course,
    x: &mut f64,
    y: &mut f64,
    theta: f64,
    u: &mut f64,
    v: &mut f64,
    yaw_rate: &mut f64,
    collisions: &mut u32,
    impact_speed: &mut f64,
) {
    let n_circles = spec.collision_offsets.len();
    let radius = spec.collision_radius;
    let mass = spec.mass;
    let izz = spec.izz;
    let restitution = 0.12;
    let friction = 0.35;
    let (st, ct) = theta.sin_cos();
    let mut v_world = V2::new(*u * ct - *v * st, *u * st + *v * ct);
    let mut yaw_rate_local = *yaw_rate;
    let mut hit = false;
    let mut max_impact: f64 = 0.0;

    for _iteration in 0..3 {
        for ci in 0..n_circles {
            let off = spec.collision_offsets[ci];
            let center = V2::new(*x + off * ct, *y + off * st);

            let mut contacts: Vec<(V2, V2, f64)> = Vec::new(); // normal, contact, penetration

            // arena walls (inward normals)
            if center.x + radius > course.half_x {
                contacts.push((
                    V2::new(-1.0, 0.0),
                    V2::new(course.half_x, center.y),
                    center.x + radius - course.half_x,
                ));
            }
            if center.x - radius < -course.half_x {
                contacts.push((
                    V2::new(1.0, 0.0),
                    V2::new(-course.half_x, center.y),
                    -course.half_x - (center.x - radius),
                ));
            }
            if center.y + radius > course.half_y {
                contacts.push((
                    V2::new(0.0, -1.0),
                    V2::new(center.x, course.half_y),
                    center.y + radius - course.half_y,
                ));
            }
            if center.y - radius < -course.half_y {
                contacts.push((
                    V2::new(0.0, 1.0),
                    V2::new(center.x, -course.half_y),
                    -course.half_y - (center.y - radius),
                ));
            }

            for b in &course.boxes {
                let closest = V2::new(
                    clamp(center.x, b.x - b.hx, b.x + b.hx),
                    clamp(center.y, b.y - b.hy, b.y + b.hy),
                );
                let delta = center.sub(closest);
                let dist = delta.len();
                if dist < radius {
                    let (normal, pen) = if dist > 1e-9 {
                        (delta.mul(1.0 / dist), radius - dist)
                    } else {
                        let dx = center.x - b.x;
                        let dy = center.y - b.y;
                        let px = b.hx - dx.abs();
                        let py = b.hy - dy.abs();
                        if px < py {
                            (V2::new(dx.signum(), 0.0), px + radius)
                        } else {
                            (V2::new(0.0, dy.signum()), py + radius)
                        }
                    };
                    let contact = if dist > 1e-9 {
                        closest
                    } else {
                        center.sub(normal.mul(radius))
                    };
                    contacts.push((normal, contact, pen));
                }
            }

            for c in &course.circles {
                let delta = center.sub(V2::new(c.x, c.y));
                let dist = delta.len();
                let min_dist = radius + c.r;
                if dist < min_dist {
                    let normal = if dist > 1e-9 {
                        delta.mul(1.0 / dist)
                    } else {
                        V2::new(1.0, 0.0)
                    };
                    let pen = min_dist - dist;
                    contacts.push((normal, center.sub(normal.mul(radius)), pen));
                }
            }

            for (normal, _contact, pen) in contacts {
                hit = true;
                *x += normal.x * pen * 0.45;
                *y += normal.y * pen * 0.45;
                // contact point on the body surface after the position correction
                let center_new = V2::new(*x + off * ct, *y + off * st);
                let contact_car = center_new.sub(normal.mul(radius));
                let arm = contact_car.sub(V2::new(*x, *y));
                let vp = v_world.add(yaw_rate_ccw(arm).mul(yaw_rate_local));
                let vn = vp.dot(normal);
                if vn < 0.0 {
                    let rn = arm.cross(normal);
                    let denom = 1.0 / mass + rn * rn / izz;
                    let j = -(1.0 + restitution) * vn / denom;
                    let impulse = normal.mul(j);
                    v_world = v_world.add(impulse.mul(1.0 / mass));
                    yaw_rate_local += arm.cross(impulse) / izz;
                    max_impact = max_impact.max((-vn).abs());

                    // Coulomb friction at the contact
                    let vp2 = v_world.add(yaw_rate_ccw(arm).mul(yaw_rate_local));
                    let vn2 = vp2.dot(normal);
                    let vt = vp2.sub(normal.mul(vn2));
                    let vt_len = vt.len();
                    if vt_len > 1e-6 {
                        let tangent = vt.mul(1.0 / vt_len);
                        let rt = arm.cross(tangent);
                        let denom_t = 1.0 / mass + rt * rt / izz;
                        let mut jt = -vt_len / denom_t;
                        let limit = friction * j;
                        jt = clamp(jt, -limit, limit);
                        let imp_t = tangent.mul(jt);
                        v_world = v_world.add(imp_t.mul(1.0 / mass));
                        yaw_rate_local += arm.cross(imp_t) / izz;
                    }
                }
            }
        }
    }

    if hit {
        *u = v_world.x * ct + v_world.y * st;
        *v = -v_world.x * st + v_world.y * ct;
        *yaw_rate = yaw_rate_local;
        if max_impact > 0.5 {
            *collisions += 1;
            *impact_speed = max_impact;
        }
    }
}

impl Vehicle {
    pub fn new(kind: VehicleKind, course: &Course) -> Self {
        let spec = build_spec(kind);
        let wheels = fresh_wheels(&spec);
        let mut v = Vehicle {
            spec,
            x: course.start_x,
            y: course.start_y,
            theta: course.start_theta,
            u: 0.0,
            v: 0.0,
            yaw_rate: 0.0,
            ax: 0.0,
            ay: 0.0,
            yaw_acc: 0.0,
            z: 0.0,
            pitch: 0.0,
            roll: 0.0,
            vz: 0.0,
            vpitch: 0.0,
            vroll: 0.0,
            steer: 0.0,
            wheels,
            trailer: None,
            throttle: 0.0,
            brake: 0.0,
            steer_input: 0.0,
            handbrake: false,
            collisions: 0,
            impact_speed: 0.0,
            trail: Vec::new(),
            trail_timer: 0.0,
            history: vec![TelemSample {
                load_min: 1.0,
                load_max: 1.0,
                ..Default::default()
            }],
            history_timer: 0.0,
        };
        if kind == VehicleKind::Semi {
            let joint_world = v.body_to_world(V2::new(SEMI_JOINT_X, 0.0));
            let trailer_spec = build_trailer_spec();
            v.trailer = Some(Trailer::new(trailer_spec, joint_world, v.theta));
        }
        v.refresh_world_positions();
        v
    }

    pub fn reset(&mut self, course: &Course) {
        self.x = course.start_x;
        self.y = course.start_y;
        self.theta = course.start_theta;
        self.u = 0.0;
        self.v = 0.0;
        self.yaw_rate = 0.0;
        self.ax = 0.0;
        self.ay = 0.0;
        self.yaw_acc = 0.0;
        self.z = 0.0;
        self.pitch = 0.0;
        self.roll = 0.0;
        self.vz = 0.0;
        self.vpitch = 0.0;
        self.vroll = 0.0;
        self.steer = 0.0;
        self.throttle = 0.0;
        self.brake = 0.0;
        self.steer_input = 0.0;
        self.handbrake = false;
        self.collisions = 0;
        self.impact_speed = 0.0;
        self.trail.clear();
        self.history.clear();
        self.history.push(TelemSample {
            load_min: 1.0,
            load_max: 1.0,
            ..Default::default()
        });
        self.history_timer = 0.0;
        for w in &mut self.wheels {
            w.steer = 0.0;
            w.omega = 0.0;
            w.kappa = 0.0;
            w.slip_angle = 0.0;
            w.fx = 0.0;
            w.fy = 0.0;
            w.fx_body = 0.0;
            w.fy_body = 0.0;
            w.drive_torque = 0.0;
            w.brake_torque = 0.0;
            w.net_torque = 0.0;
            w.d = 0.0;
            w.dd = 0.0;
            w.spring_force = 0.0;
            w.damper_force = 0.0;
            w.normal_load = w.spec.static_load;
            w.a_lat = 0.0;
        }
        let joint_world = self.body_to_world(V2::new(SEMI_JOINT_X, 0.0));
        if let Some(tr) = self.trailer.as_mut() {
            tr.reset_at(joint_world, self.theta);
        }
        self.refresh_world_positions();
    }

    /// Sample telemetry at 20 Hz for the HUD strip charts (keeps the last 12 s).
    fn record_telemetry(&mut self, dt: f64) {
        self.history_timer += dt;
        if self.history_timer < 0.05 {
            return;
        }
        self.history_timer = 0.0;
        let mut load_min = f32::MAX;
        let mut load_max = 0.0_f32;
        let mut grip_max = 0.0_f32;
        let mut accumulate = |w: &WheelState| {
            let ratio = (w.normal_load / w.spec.static_load.max(1.0)) as f32;
            load_min = load_min.min(ratio);
            load_max = load_max.max(ratio);
            if w.grip_limit > 1.0 {
                let f_mag = (w.fx * w.fx + w.fy * w.fy).sqrt();
                grip_max = grip_max.max((f_mag / w.grip_limit) as f32);
            }
        };
        for w in &self.wheels {
            accumulate(w);
        }
        if let Some(tr) = &self.trailer {
            for w in &tr.wheels {
                accumulate(w);
            }
        }
        if load_min == f32::MAX {
            load_min = 0.0;
        }
        self.history.push(TelemSample {
            speed: self.speed() as f32,
            ay: self.ay as f32,
            steer: self.steer as f32,
            load_min,
            load_max,
            grip_max,
        });
        if self.history.len() > 240 {
            self.history.remove(0);
        }
    }

    pub fn speed(&self) -> f64 {
        (self.u * self.u + self.v * self.v).sqrt()
    }

    pub fn speed_kmh(&self) -> f64 {
        self.speed() * 3.6
    }

    pub fn heading_dir(&self) -> V2 {
        V2::new(self.theta.cos(), self.theta.sin())
    }

    pub fn left_dir(&self) -> V2 {
        V2::new(-self.theta.sin(), self.theta.cos())
    }

    pub fn world_velocity(&self) -> V2 {
        let f = self.heading_dir();
        let l = self.left_dir();
        f.mul(self.u).add(l.mul(self.v))
    }

    pub fn body_to_world(&self, local: V2) -> V2 {
        V2::new(self.x, self.y).add(local.rotate(self.theta))
    }

    /// World positions of the fifth wheel (tractor) and kingpin (trailer).
    pub fn semi_joint_points(&self) -> Option<(V2, V2)> {
        let tr = self.trailer.as_ref()?;
        Some((
            self.body_to_world(V2::new(SEMI_JOINT_X, 0.0)),
            tr.body_to_world(V2::new(SEMI_KINGPIN_X, 0.0)),
        ))
    }

    fn refresh_world_positions(&mut self) {
        for i in 0..self.wheels.len() {
            let p = self.wheels[i].spec.pos;
            self.wheels[i].world_pos = self.body_to_world(p);
        }
        // recompute wheel steer angles for the current steering state
        self.update_steer_angles();
        for i in 0..self.wheels.len() {
            let p = self.wheels[i].spec.pos;
            self.wheels[i].world_pos = self.body_to_world(p);
        }
        if let Some(tr) = self.trailer.as_mut() {
            tr.refresh_world_positions();
        }
    }

    fn update_steer_angles(&mut self) {
        let l = self.spec.wheelbase;
        let steer = self.steer;
        for i in 0..self.wheels.len() {
            if !self.wheels[i].spec.steerable {
                self.wheels[i].steer = 0.0;
                continue;
            }
            let b = self.wheels[i].spec.pos.y;
            let angle = if steer.abs() < 1e-5 {
                0.0
            } else {
                // Ackermann geometry about the rear-axle centre: turning left
                // (steer > 0) puts the turn centre at +y, radius R = L / tan d.
                let rc = l / steer.tan();
                let s = if rc >= 0.0 { 1.0 } else { -1.0 };
                (s * l).atan2(s * (rc - b))
            };
            self.wheels[i].steer = angle;
        }
    }

    fn steering_limit(&self) -> f64 {
        let speed2 = (self.speed() * self.speed()).max(1.0);
        // Limit the steering angle so that the kinematic lateral acceleration
        // v^2 * tan(delta) / L stays below max_lat_accel at speed.
        let limit = (self.spec.max_lat_accel * self.spec.wheelbase / speed2).atan();
        limit.min(self.spec.max_steer)
    }

    /// One fixed-step integration of the vehicle (and its trailer, if any).
    pub fn step(&mut self, dt: f64, input: Input, course: &Course) {
        self.throttle = clamp(input.throttle, -1.0, 1.0);
        self.brake = clamp(input.brake, 0.0, 1.0);
        self.steer_input = clamp(input.steer, -1.0, 1.0);
        self.handbrake = input.handbrake;
        let throttle = self.throttle;
        let brake = self.brake;
        let handbrake = self.handbrake;

        // --- steering -------------------------------------------------------
        let limit = self.steering_limit();
        let target = self.steer_input * limit;
        // Return to centre slightly quicker than steering in.
        let rate = if target.abs() < self.steer.abs() {
            self.spec.steer_rate * 1.4
        } else {
            self.spec.steer_rate
        };
        self.steer = approach(self.steer, target, rate * dt);
        self.update_steer_angles();

        // --- tractor wheels, tyre forces, suspension loads -------------------
        let agg1 = process_wheels(
            &self.spec,
            &mut self.wheels,
            self.u,
            self.v,
            self.yaw_rate,
            throttle,
            brake,
            handbrake,
            self.z,
            self.pitch,
            self.roll,
            self.vz,
            self.vpitch,
            self.vroll,
            dt,
        );
        let vel1_world = self.world_velocity();
        let drag1_world = vel1_world.mul(-self.spec.drag_coeff * vel1_world.len());
        let drag1_body = world_to_body_vec(drag1_world, self.theta);
        let fx1 = agg1.tire_fx_sum + drag1_body.x;
        let fy1 = agg1.tire_fy_sum + drag1_body.y;
        let m1 = self.spec.mass;
        let izz1 = self.spec.izz;

        if self.trailer.is_some() {
            // --- articulated semi: tractor + trailer with a kingpin joint ----
            let tr = self.trailer.as_mut().unwrap();
            let agg2 = process_wheels(
                &tr.spec,
                &mut tr.wheels,
                tr.u,
                tr.v,
                tr.yaw_rate,
                0.0,
                brake,
                false,
                tr.z,
                tr.pitch,
                tr.roll,
                tr.vz,
                tr.vpitch,
                tr.vroll,
                dt,
            );
            let vel2_world = tr.world_velocity();
            let drag2_world = vel2_world.mul(-tr.spec.drag_coeff * vel2_world.len());
            let drag2_body = world_to_body_vec(drag2_world, tr.theta);
            let fx2 = agg2.tire_fx_sum + drag2_body.x;
            let fy2 = agg2.tire_fy_sum + drag2_body.y;

            let f1 = V2::new(fx1, fy1).rotate(self.theta);
            let f2 = V2::new(fx2, fy2).rotate(tr.theta);
            let m_ext1 = agg1.yaw_torque;
            let m_ext2 = agg2.yaw_torque;
            let m2 = tr.spec.mass;
            let izz2 = tr.spec.izz;

            // Arms from each centre of mass to the shared joint point.
            let r1 = V2::new(SEMI_JOINT_X, 0.0).rotate(self.theta);
            let r2 = V2::new(SEMI_KINGPIN_X, 0.0).rotate(tr.theta);
            let j1 = yaw_rate_ccw(r1); // perpendicular to r1
            let j2 = yaw_rate_ccw(r2);
            let invm1 = 1.0 / m1;
            let invm2 = 1.0 / m2;
            let invi1 = 1.0 / izz1;
            let invi2 = 1.0 / izz2;
            let w1sq = self.yaw_rate * self.yaw_rate;
            let w2sq = tr.yaw_rate * tr.yaw_rate;

            // Solve A * F = b for the joint force F (force of tractor on trailer):
            //   a1_joint = a2_joint
            //   a_i = a_cg,i +/- F/m_i,  alpha_i = M_i/I_i +/- (r_i x F)/I_i
            let a00 = invm1 + invm2 + invi1 * j1.x * j1.x + invi2 * j2.x * j2.x;
            let a01 = invi1 * j1.x * j1.y + invi2 * j2.x * j2.y;
            let a11 = invm1 + invm2 + invi1 * j1.y * j1.y + invi2 * j2.y * j2.y;
            let bx = -(f1.x * invm1 - f2.x * invm2 + m_ext1 * invi1 * j1.x
                - m_ext2 * invi2 * j2.x
                - w1sq * r1.x
                + w2sq * r2.x);
            let by = -(f1.y * invm1 - f2.y * invm2 + m_ext1 * invi1 * j1.y
                - m_ext2 * invi2 * j2.y
                - w1sq * r1.y
                + w2sq * r2.y);
            let det = a00 * a11 - a01 * a01;
            let fj = if det.abs() > 1e-9 {
                V2::new((bx * a11 - a01 * by) / det, (a00 * by - bx * a01) / det)
            } else {
                V2::new(0.0, 0.0)
            };

            let a1_w = f1.add(fj).mul(invm1);
            let a2_w = f2.sub(fj).mul(invm2);
            let alpha1 = (m_ext1 + r1.cross(fj)) * invi1;
            let alpha2 = (m_ext2 - r2.cross(fj)) * invi2;
            let a1_b = world_to_body_vec(a1_w, self.theta);
            let a2_b = world_to_body_vec(a2_w, tr.theta);

            self.ax = a1_b.x;
            self.ay = a1_b.y;
            self.yaw_acc = alpha1;
            tr.ax = a2_b.x;
            tr.ay = a2_b.y;
            tr.yaw_acc = alpha2;
            tr.joint_force = fj;

            // Integrate planar states of both rigid bodies.
            let udot1 = a1_b.x + self.yaw_rate * self.v;
            let vdot1 = a1_b.y - self.yaw_rate * self.u;
            self.u += udot1 * dt;
            self.v += vdot1 * dt;
            self.yaw_rate += alpha1 * dt;
            let (st1, ct1) = self.theta.sin_cos();
            self.x += (self.u * ct1 - self.v * st1) * dt;
            self.y += (self.u * st1 + self.v * ct1) * dt;
            self.theta = wrap_angle(self.theta + self.yaw_rate * dt);

            let udot2 = a2_b.x + tr.yaw_rate * tr.v;
            let vdot2 = a2_b.y - tr.yaw_rate * tr.u;
            tr.u += udot2 * dt;
            tr.v += vdot2 * dt;
            tr.yaw_rate += alpha2 * dt;
            let (st2, ct2) = tr.theta.sin_cos();
            tr.x += (tr.u * ct2 - tr.v * st2) * dt;
            tr.y += (tr.u * st2 + tr.v * ct2) * dt;
            tr.theta = wrap_angle(tr.theta + tr.yaw_rate * dt);

            // Suspension modes of both bodies.
            integrate_suspension(
                &self.spec,
                &agg1,
                &mut self.z,
                &mut self.pitch,
                &mut self.roll,
                &mut self.vz,
                &mut self.vpitch,
                &mut self.vroll,
                dt,
            );
            integrate_suspension(
                &tr.spec,
                &agg2,
                &mut tr.z,
                &mut tr.pitch,
                &mut tr.roll,
                &mut tr.vz,
                &mut tr.vpitch,
                &mut tr.vroll,
                dt,
            );

            set_wheel_lateral_accels(&mut self.wheels, self.ay, self.yaw_acc, self.yaw_rate);
            set_wheel_lateral_accels(&mut tr.wheels, tr.ay, tr.yaw_acc, tr.yaw_rate);

            // Collisions (each rigid body against walls/obstacles).
            resolve_collisions_body(
                &self.spec,
                course,
                &mut self.x,
                &mut self.y,
                self.theta,
                &mut self.u,
                &mut self.v,
                &mut self.yaw_rate,
                &mut self.collisions,
                &mut self.impact_speed,
            );
            resolve_collisions_body(
                &tr.spec,
                course,
                &mut tr.x,
                &mut tr.y,
                tr.theta,
                &mut tr.u,
                &mut tr.v,
                &mut tr.yaw_rate,
                &mut tr.collisions,
                &mut tr.impact_speed,
            );

            // Enforce the pin joint: the kingpin stays exactly on the fifth
            // wheel, and the velocity of both joint points matches.
            let (st1b, ct1b) = self.theta.sin_cos();
            let joint = V2::new(self.x + SEMI_JOINT_X * ct1b, self.y + SEMI_JOINT_X * st1b);
            let r1n = V2::new(SEMI_JOINT_X, 0.0).rotate(self.theta);
            let r2n = V2::new(SEMI_KINGPIN_X, 0.0).rotate(tr.theta);
            tr.x = joint.x - r2n.x;
            tr.y = joint.y - r2n.y;
            let v1w = V2::new(self.u * ct1b - self.v * st1b, self.u * st1b + self.v * ct1b);
            let vp = v1w.add(yaw_rate_ccw(r1n).mul(self.yaw_rate));
            let v2w = vp.sub(yaw_rate_ccw(r2n).mul(tr.yaw_rate));
            let (s2, c2) = tr.theta.sin_cos();
            tr.u = v2w.x * c2 + v2w.y * s2;
            tr.v = -v2w.x * s2 + v2w.y * c2;
            tr.articulation = wrap_angle(tr.theta - self.theta);
            tr.articulation_rate = tr.yaw_rate - self.yaw_rate;

            // Clean standstill when braking.
            let speed1 = (self.u * self.u + self.v * self.v).sqrt();
            let speed2 = (tr.u * tr.u + tr.v * tr.v).sqrt();
            if speed1 < 0.04
                && speed2 < 0.04
                && throttle.abs() < 0.01
                && (brake > 0.05 || handbrake)
            {
                self.u = 0.0;
                self.v = 0.0;
                self.yaw_rate = 0.0;
                tr.u = 0.0;
                tr.v = 0.0;
                tr.yaw_rate = 0.0;
                for w in &mut self.wheels {
                    w.omega = 0.0;
                }
                for w in &mut tr.wheels {
                    w.omega = 0.0;
                }
            }
            let (tx1, ty1, tx2, ty2) = (self.x, self.y, tr.x, tr.y);
            update_trail(&mut self.trail, &mut self.trail_timer, tx1, ty1, dt);
            update_trail(&mut tr.trail, &mut tr.trail_timer, tx2, ty2, dt);
        } else {
            // --- single rigid body (car / bus / truck) -----------------------
            let fx_total = fx1;
            let fy_total = fy1;
            self.ax = fx_total / m1;
            self.ay = fy_total / m1;
            self.yaw_acc = agg1.yaw_torque / izz1;
            let u_dot = self.ax + self.yaw_rate * self.v;
            let v_dot = self.ay - self.yaw_rate * self.u;

            self.u += u_dot * dt;
            self.v += v_dot * dt;
            self.yaw_rate += self.yaw_acc * dt;
            let (st, ct) = self.theta.sin_cos();
            self.x += (self.u * ct - self.v * st) * dt;
            self.y += (self.u * st + self.v * ct) * dt;
            self.theta = wrap_angle(self.theta + self.yaw_rate * dt);

            // Bring a braked/coasting vehicle to a clean standstill instead of
            // creeping asymptotically towards zero speed.
            if self.speed() < 0.04
                && self.throttle.abs() < 0.01
                && (self.brake > 0.05 || self.handbrake)
            {
                self.u = 0.0;
                self.v = 0.0;
                self.yaw_rate = 0.0;
                for w in &mut self.wheels {
                    w.omega = 0.0;
                }
            }

            integrate_suspension(
                &self.spec,
                &agg1,
                &mut self.z,
                &mut self.pitch,
                &mut self.roll,
                &mut self.vz,
                &mut self.vpitch,
                &mut self.vroll,
                dt,
            );
            set_wheel_lateral_accels(&mut self.wheels, self.ay, self.yaw_acc, self.yaw_rate);

            resolve_collisions_body(
                &self.spec,
                course,
                &mut self.x,
                &mut self.y,
                self.theta,
                &mut self.u,
                &mut self.v,
                &mut self.yaw_rate,
                &mut self.collisions,
                &mut self.impact_speed,
            );
            update_trail(&mut self.trail, &mut self.trail_timer, self.x, self.y, dt);
        }

        self.refresh_world_positions();
        self.record_telemetry(dt);
    }
}

fn yaw_rate_ccw(arm: V2) -> V2 {
    V2::new(-arm.y, arm.x)
}

/// Simplified combined-slip brush/Pacejka-like tyre model.
///
/// Returns (Fx wheel frame, Fy wheel frame, dFx/domega, kappa, alpha).
fn tire_forces(
    spec: &VehicleSpec,
    normal_load: f64,
    radius: f64,
    omega: f64,
    vx: f64,
    vy: f64,
) -> (f64, f64, f64, f64, f64) {
    if normal_load <= 1e-6 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let (fx, fy, kappa, alpha) = tyre_raw(spec, normal_load, radius, omega, vx, vy);
    let (fx2, _, _, _) = tyre_raw(spec, normal_load, radius, omega + DW_PROBE, vx, vy);
    let dfx_dw = ((fx2 - fx) / DW_PROBE).max(0.0);
    (fx, fy, dfx_dw, kappa, alpha)
}

fn tyre_raw(
    spec: &VehicleSpec,
    normal_load: f64,
    radius: f64,
    omega: f64,
    vx: f64,
    vy: f64,
) -> (f64, f64, f64, f64) {
    let f_max = spec.mu * normal_load;
    let v_ref = vx.abs().max(V_MIN);
    let kappa = (omega * radius - vx) / v_ref;
    let alpha = (vy / v_ref).atan();
    let fx_raw = f_max * (spec.k_kappa * kappa).tanh();
    let fy_raw = -f_max * (spec.k_alpha * alpha).tanh();
    // Combined slip / friction ellipse: |F| <= mu N.
    let mag = (fx_raw * fx_raw + fy_raw * fy_raw).sqrt();
    let scale = if mag > f_max { f_max / mag } else { 1.0 };
    (fx_raw * scale, fy_raw * scale, kappa, alpha)
}

/// Scripted autopilot for screenshots / headless demos. It follows a steady
/// left-hand circle in the open west pad of the arena, with two braking
/// phases per lap so that longitudinal load transfer and pitch dive show up.
pub fn demo_input(t: f64, speed: f64, kind: VehicleKind) -> Input {
    let phase = t % 12.0;
    let (target, steer) = match kind {
        VehicleKind::Car => {
            if phase < 0.7 {
                (9.0, 0.0)
            } else if phase < 1.3 {
                (8.1, 1.0)
            } else if phase < 5.0 {
                (7.5, 0.95)
            } else if phase < 5.8 {
                (3.0, 0.75)
            } else if phase < 9.0 {
                (8.1, 0.95)
            } else if phase < 9.8 {
                (3.0, 0.75)
            } else {
                (7.5, 0.95)
            }
        }
        VehicleKind::Bus | VehicleKind::Truck | VehicleKind::Semi => {
            // Buses and trucks have a large minimum turning radius, so they
            // lean on full lock immediately to keep the demo inside the pad.
            if phase < 4.8 {
                (4.8, 1.0)
            } else if phase < 5.6 {
                (2.2, 0.9)
            } else if phase < 9.5 {
                (4.8, 1.0)
            } else if phase < 10.3 {
                (2.2, 0.9)
            } else {
                (4.8, 1.0)
            }
        }
    };
    let err = target - speed;
    let (throttle, brake) = if err > 0.25 {
        ((err * 0.4).clamp(0.0, 0.9), 0.0)
    } else if err < -0.25 {
        (0.0, ((-err) * 0.35).clamp(0.0, 0.9))
    } else {
        (0.04, 0.0)
    };
    Input {
        throttle,
        brake,
        steer,
        handbrake: false,
    }
}
