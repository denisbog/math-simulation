mod canvas;
mod font;
mod scene;
mod sim;
mod spv;
mod vk;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use canvas::Canvas;
use scene::{UiState, render_scene};
use sim::*;
use vk::{OffscreenVk, WindowVk};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const FIXED_DT: f64 = 1.0 / 240.0;
const SIM_STRETCH: usize = 4; // 240 Hz physics, 60 Hz frames

fn parse_vehicle(s: &str) -> VehicleKind {
    match s.to_ascii_lowercase().as_str() {
        "bus" => VehicleKind::Bus,
        "truck" => VehicleKind::Truck,
        "semi" | "semitruck" | "semi-truck" | "tractor" => VehicleKind::Semi,
        _ => VehicleKind::Car,
    }
}

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Options {
    selftest: bool,
    headless: bool,
    out: String,
    frames: Option<u64>,
    width: u32,
    height: u32,
    vehicle: VehicleKind,
    demo: bool,
    fit: bool,
    no_forces: bool,
    zoom: f32,
    run_seconds: Option<f64>,
}

impl Default for VehicleKind {
    fn default() -> Self {
        VehicleKind::Car
    }
}

fn parse_args() -> Options {
    let mut o = Options {
        width: 1280,
        height: 800,
        vehicle: VehicleKind::Car,
        zoom: 20.0,
        ..Default::default()
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next = || -> Option<String> {
            i += 1;
            args.get(i).cloned()
        };
        match a {
            "--selftest" => o.selftest = true,
            "--headless" => o.headless = true,
            "--demo" => o.demo = true,
            "--fit" => o.fit = true,
            "--no-forces" => o.no_forces = true,
            "--out" => o.out = next().unwrap_or_default(),
            "--frames" => o.frames = next().and_then(|s| s.parse().ok()),
            "--width" => o.width = next().and_then(|s| s.parse().ok()).unwrap_or(o.width),
            "--height" => o.height = next().and_then(|s| s.parse().ok()).unwrap_or(o.height),
            "--vehicle" => o.vehicle = parse_vehicle(&next().unwrap_or_default()),
            "--zoom" => o.zoom = next().and_then(|s| s.parse().ok()).unwrap_or(o.zoom),
            "--run-seconds" => o.run_seconds = next().and_then(|s| s.parse().ok()),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }
    o
}

fn print_help() {
    println!("MathCar - Vulkan car dynamics simulator (Stewart Calculus companion)");
    println!("Usage:");
    println!("  mathcar                         windowed game");
    println!("  mathcar --demo [--vehicle car|bus|truck|semi] [--run-seconds N]");
    println!("  mathcar --headless --out frame.ppm --frames 180 [--demo] ...");
    println!("  mathcar --selftest              numeric physics self-test");
    println!("Environment: MATHCAR_DEVICE=cpu|gpu|llvmpipe|<substring>");
}

fn print_controls() {
    println!(
        "[mathcar] Controls: ARROWS drive/brake/steer | SPACE handbrake | 1/2/3/4 or V vehicle"
    );
    println!(
        "[mathcar]           R reset | F fit view | +/- or wheel zoom | T trail | L forces | P pause | ESC quit"
    );
}

// ---------------------------------------------------------------------------
// Physics self-test (no window needed)
// ---------------------------------------------------------------------------

fn selftest() {
    let mut course = Course::default_course();
    course.half_x = 500.0;
    course.half_y = 500.0;
    course.boxes.clear();
    course.circles.clear();
    course.checkpoints.clear();
    let dt = FIXED_DT;
    let mut failures = 0;

    fn set_speed(v: &mut Vehicle, speed: f64) {
        v.u = speed;
        for w in &mut v.wheels {
            w.omega = speed / w.spec.radius;
        }
        if let Some(tr) = v.trailer.as_mut() {
            tr.u = speed;
            tr.v = 0.0;
            for w in &mut tr.wheels {
                w.omega = speed / w.spec.radius;
            }
        }
    }

    for kind in VehicleKind::ALL {
        let spec = build_spec(kind);
        println!("=== {} ({}) ===", spec.name, kind.label());
        let sum: f64 = spec.wheels.iter().map(|w| w.static_load).sum();
        let moment: f64 = spec.wheels.iter().map(|w| w.pos.x * w.static_load).sum();
        if kind == VehicleKind::Semi {
            let tr_spec = build_trailer_spec();
            let sum_tr: f64 = tr_spec.wheels.iter().map(|w| w.static_load).sum();
            let kp = semi_kingpin_load();
            println!(
                "  tractor mass {:.0} kg + trailer mass {:.0} kg; N0 sum tractor {:.0} N + trailer {:.0} N = {:.0} N (combined mg = {:.0} N); kingpin load {:.0} N",
                spec.mass,
                tr_spec.mass,
                sum,
                sum_tr,
                sum + sum_tr,
                (spec.mass + tr_spec.mass) * GRAVITY,
                kp
            );
            if (sum + sum_tr - (spec.mass + tr_spec.mass) * GRAVITY).abs() > 1.0
                || (sum - (spec.mass * GRAVITY + kp)).abs() > 1.0
            {
                failures += 1;
                println!("  FAIL: static equilibrium (semi)");
            }
            for w in spec.wheels.iter().chain(tr_spec.wheels.iter()) {
                println!(
                    "    {} N0={:>6.0} N  k={:>7.0} N/m  c={:>6.0}/{:<6.0} N s/m  driven={} steer={}",
                    w.name,
                    w.static_load,
                    w.spring_k,
                    w.damper_comp,
                    w.damper_reb,
                    w.driven,
                    w.steerable
                );
            }
        } else {
            println!(
                "  mass {:.0} kg, N0 sum {:.0} N (mg = {:.0} N), pitch moment {:.2} N m",
                spec.mass,
                sum,
                spec.mass * GRAVITY,
                moment
            );
            if (sum - spec.mass * GRAVITY).abs() > 1.0 || moment.abs() > 1.0 {
                failures += 1;
                println!("  FAIL: static equilibrium");
            }
            for w in &spec.wheels {
                println!(
                    "    {} N0={:>6.0} N  k={:>7.0} N/m  c={:>6.0}/{:<6.0} N s/m  driven={} steer={}",
                    w.name,
                    w.static_load,
                    w.spring_k,
                    w.damper_comp,
                    w.damper_reb,
                    w.driven,
                    w.steerable
                );
            }
        }

        // Straight-line acceleration in open space
        let mut v = Vehicle::new(kind, &course);
        let accel = Input {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            handbrake: false,
        };
        for _ in 0..(240 * 5) {
            v.step(dt, accel, &course);
        }
        println!(
            "  full throttle 5 s: {:.1} km/h ({:.2} m/s), pitch {:+.2} deg, rear slip {:.2} deg",
            v.speed_kmh(),
            v.speed(),
            v.pitch.to_degrees(),
            v.wheels[v.wheels.len() - 1].slip_angle.to_degrees()
        );
        println!(
            "    loads: {}",
            v.wheels
                .iter()
                .map(|w| format!("{}={:.0}", w.spec.name, w.normal_load))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if v.speed() < 5.0 {
            failures += 1;
            println!("  FAIL: vehicle barely accelerated");
        }
        if !(v.wheels[0].normal_load < spec.wheels[0].static_load) {
            failures += 1;
            println!("  FAIL: expected front load to drop under acceleration");
        }

        // Hard braking from 20 m/s
        v.reset(&course);
        set_speed(&mut v, 20.0);
        let brake = Input {
            throttle: 0.0,
            brake: 1.0,
            steer: 0.0,
            handbrake: false,
        };
        let mut stop_t = None;
        let mut max_pitch_down = 0.0_f64;
        for k in 0..(240 * 9) {
            v.step(dt, brake, &course);
            max_pitch_down = max_pitch_down.max((-v.pitch).max(0.0));
            if stop_t.is_none() && v.speed() < 0.3 {
                stop_t = Some((k as f64 + 1.0) * dt);
            }
        }
        println!(
            "  braking 20 m/s -> 0: stop time {:?} s, nose-down pitch peak {:.2} deg, front load {:.0} N (static {:.0})",
            stop_t.map(|t| (t * 100.0).round() / 100.0),
            max_pitch_down.to_degrees(),
            v.wheels[0].normal_load,
            spec.wheels[0].static_load
        );
        if stop_t.is_none() || v.speed() > 0.3 {
            failures += 1;
            println!("  FAIL: braking did not stop the vehicle");
        }

        // Steady left turn from 12 m/s
        v.reset(&course);
        set_speed(&mut v, 12.0);
        let turn = Input {
            throttle: 0.25,
            brake: 0.0,
            steer: 1.0,
            handbrake: false,
        };
        let mut max_roll = 0.0_f64;
        for _ in 0..(240 * 3) {
            v.step(dt, turn, &course);
            max_roll = max_roll.max(v.roll.abs());
        }
        let outer_rear = v.wheels[v.wheels.len() - 1].clone();
        let inner_rear = v.wheels[v.wheels.len() - 2].clone();
        println!(
            "  left turn 3 s: v {:.2} m/s, yaw rate {:+.3} rad/s, a_lat {:+.2} m/s^2 ({:.2} g), roll {:.2} deg (peak {:.2})",
            v.speed(),
            v.yaw_rate,
            v.ay,
            v.ay / GRAVITY,
            v.roll.to_degrees(),
            max_roll.to_degrees()
        );
        for w in &v.wheels {
            println!(
                "    {} N={:>6.0} Fx={:>+6.0} Fy={:>+6.0} slip={:>+5.2} deg a_lat={:>+5.2} Fspr={:>+6.0} Fdamp={:>+6.0} steer={:>+5.1} deg",
                w.spec.name,
                w.normal_load,
                w.fx_body,
                w.fy_body,
                w.slip_angle.to_degrees(),
                w.a_lat,
                w.spring_force,
                w.damper_force,
                w.steer.to_degrees()
            );
        }
        if let Some(tr) = &v.trailer {
            println!(
                "    trailer: roll {:+.2} deg, articulation {:+.1} deg, joint force {:.0} N",
                tr.roll.to_degrees(),
                tr.articulation.to_degrees(),
                tr.joint_force.len()
            );
            for w in &tr.wheels {
                println!(
                    "      {} N={:>6.0} Fx={:>+6.0} Fy={:>+6.0} slip={:>+5.2} deg a_lat={:>+5.2} Fspr={:>+6.0} Fdamp={:>+6.0}",
                    w.spec.name,
                    w.normal_load,
                    w.fx_body,
                    w.fy_body,
                    w.slip_angle.to_degrees(),
                    w.a_lat,
                    w.spring_force,
                    w.damper_force
                );
            }
        }
        if !(v.ay > 1.0 && v.yaw_rate > 0.05) {
            failures += 1;
            println!("  FAIL: left turn did not produce leftward lateral acceleration");
        }
        if !(outer_rear.normal_load > inner_rear.normal_load) {
            failures += 1;
            println!("  FAIL: expected outer rear wheel to gain load in a left turn");
        }

        // Suspension damped oscillation: drop the body 3 cm and release
        v.reset(&course);
        v.z = -0.03;
        let mut peak = 0.0_f64;
        for _ in 0..(240 * 3) {
            v.step(dt, Input::default(), &course);
            peak = peak.max(v.z.abs());
        }
        println!(
            "  heave ring-down from -30 mm: residual {:.2} mm (peak {:.1} mm)",
            v.z * 1000.0,
            peak * 1000.0
        );
        if v.z.abs() > 5.0 {
            failures += 1;
            println!("  FAIL: suspension damping did not decay");
        }

        // Reverse gear
        v.reset(&course);
        let rev = Input {
            throttle: -0.6,
            brake: 0.0,
            steer: 0.0,
            handbrake: false,
        };
        for _ in 0..(240 * 3) {
            v.step(dt, rev, &course);
        }
        println!(
            "  reverse 3 s: u={:.2} m/s, dx={:.2} m",
            v.u,
            v.x - course.start_x
        );
        if !(v.u < -1.0 && v.x < course.start_x - 0.5) {
            failures += 1;
            println!("  FAIL: reverse gear did not move the vehicle backwards");
        }

        // Handbrake turn: lock the rear wheels while steering
        v.reset(&course);
        set_speed(&mut v, 15.0);
        let hb = Input {
            throttle: 0.0,
            brake: 0.0,
            steer: 1.0,
            handbrake: true,
        };
        let mut max_yaw = 0.0_f64;
        for _ in 0..(240 * 2) {
            v.step(dt, hb, &course);
            max_yaw = max_yaw.max(v.yaw_rate.abs());
        }
        let rear_locked = v
            .wheels
            .iter()
            .filter(|w| w.spec.handbrake)
            .all(|w| w.omega.abs() < 0.5);
        println!(
            "  handbrake turn 2 s: speed {:.2} m/s, max yaw rate {:.2} rad/s, rear wheels locked={}",
            v.speed(),
            max_yaw,
            rear_locked
        );
        if !(max_yaw > 0.2 && rear_locked) {
            failures += 1;
            println!("  FAIL: handbrake did not lock the rear wheels / rotate the car");
        }

        if kind == VehicleKind::Semi {
            // Articulated joint test: drive a steady left turn and check that
            // the trailer articulates while the kingpin stays on the fifth wheel.
            v.reset(&course);
            set_speed(&mut v, 8.0);
            let turn2 = Input {
                throttle: 0.35,
                brake: 0.0,
                steer: 1.0,
                handbrake: false,
            };
            let mut max_art = 0.0_f64;
            let mut max_gap = 0.0_f64;
            let mut max_joint_force = 0.0_f64;
            for _ in 0..(240 * 4) {
                v.step(dt, turn2, &course);
                if let Some((p1, p2)) = v.semi_joint_points() {
                    max_gap = max_gap.max(p1.sub(p2).len());
                }
                if let Some(tr) = &v.trailer {
                    max_art = max_art.max(tr.articulation.abs());
                    max_joint_force = max_joint_force.max(tr.joint_force.len());
                }
            }
            let trailer_roll = v
                .trailer
                .as_ref()
                .map(|t| t.roll.to_degrees())
                .unwrap_or(0.0);
            println!(
                "  semi joint 4 s: max articulation {:.1} deg, kingpin gap {:.2e} m, peak joint force {:.0} N, trailer roll {:.2} deg",
                max_art.to_degrees(),
                max_gap,
                max_joint_force,
                trailer_roll
            );
            if max_art < 0.1 || max_gap > 1e-4 || max_joint_force < 1000.0 {
                failures += 1;
                println!("  FAIL: articulated joint did not bend / stay closed");
            }

            // Straight-line pull: articulation must stay near zero and the
            // trailer must follow the tractor.
            v.reset(&course);
            let straight = Input {
                throttle: 0.8,
                brake: 0.0,
                steer: 0.0,
                handbrake: false,
            };
            let mut max_straight_art = 0.0_f64;
            for _ in 0..(240 * 3) {
                v.step(dt, straight, &course);
                if let Some(tr) = &v.trailer {
                    max_straight_art = max_straight_art.max(tr.articulation.abs());
                }
            }
            let lateral_ok = v
                .trailer
                .as_ref()
                .map(|tr| (tr.y - v.y).abs() < 0.05)
                .unwrap_or(false);
            println!(
                "  semi straight pull 3 s: v {:.1} m/s, max articulation {:.4} deg, trailer tracks straight={}",
                v.speed(),
                max_straight_art.to_degrees(),
                lateral_ok
            );
            if max_straight_art > 0.02 || !lateral_ok {
                failures += 1;
                println!("  FAIL: trailer did not track straight behind the tractor");
            }
        }
    }

    // Collision test: drive a car into a wall-like box.
    {
        let mut c = Course::default_course();
        c.boxes.clear();
        c.circles.clear();
        c.checkpoints.clear();
        c.boxes.push(BoxObstacle {
            x: c.start_x + 14.0,
            y: c.start_y,
            hx: 1.0,
            hy: 8.0,
        });
        let mut v = Vehicle::new(VehicleKind::Car, &c);
        let accel = Input {
            throttle: 0.9,
            brake: 0.0,
            steer: 0.0,
            handbrake: false,
        };
        for _ in 0..(240 * 4) {
            v.step(dt, accel, &c);
        }
        let front_edge = v.x + v.spec.length * 0.5;
        let wall_face = c.start_x + 14.0 - 1.0;
        println!(
            "  wall collision: CG x {:.2}, body front {:.2} vs wall face {:.2}, collisions {}, speed {:.2}",
            v.x,
            front_edge,
            wall_face,
            v.collisions,
            v.speed()
        );
        if v.collisions == 0 || front_edge > wall_face + 0.35 {
            failures += 1;
            println!("  FAIL: collision response did not stop the car at the wall");
        }
    }

    if failures == 0 {
        println!("SELFTEST PASSED");
    } else {
        println!("SELFTEST FINISHED WITH {failures} FAILURE(S)");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Headless rendering / simulation mode
// ---------------------------------------------------------------------------

fn run_headless(o: &Options) -> Result<(), String> {
    let course = Course::default_course();
    let mut veh = Vehicle::new(o.vehicle, &course);
    let mut progress = Progress::new();
    let mut ui = UiState {
        fit_view: o.fit,
        zoom: o.zoom,
        show_forces: !o.no_forces,
        ..Default::default()
    };
    ui.cam_x = veh.x;
    ui.cam_y = veh.y;
    ui.initialised = true;

    let frames = o.frames.unwrap_or(180);
    let mut t = 0.0_f64;
    for frame in 0..frames {
        let input = if o.demo {
            demo_input(t, veh.speed(), o.vehicle)
        } else {
            Input::default()
        };
        for _ in 0..SIM_STRETCH {
            veh.step(FIXED_DT, input, &course);
            progress.update(&veh, &course, FIXED_DT);
            t += FIXED_DT;
        }
        ui.time = t as f32;
        if std::env::var("MATHCAR_TRACE").is_ok() && frame % 30 == 0 {
            println!(
                "  trace t={:.2} pos=({:.1},{:.1}) th={:.2} v={:.1} hits={} col={}",
                t,
                veh.x,
                veh.y,
                veh.theta,
                veh.speed(),
                veh.collisions,
                veh.impact_speed
            );
        }
    }

    let mut canvas = Canvas::new(o.width as f32, o.height as f32);
    let mut ui2 = ui;
    // Let the first render snap the follow camera straight to its target
    // (including the combined tractor+trailer bounding box for the semi).
    ui2.initialised = false;
    render_scene(&mut canvas, &veh, &course, &progress, &mut ui2, 1.0 / 60.0);

    let out = if o.out.is_empty() {
        "mathcar_frame.ppm".to_string()
    } else {
        o.out.clone()
    };
    let mut vk = OffscreenVk::new(o.width, o.height)?;
    vk.render_to_ppm(&canvas, &out)?;
    println!(
        "[mathcar] wrote {} ({}x{}, {} vertices) sim t={:.2}s vehicle={} pos=({:.1},{:.1}) speed={:.1} km/h a_lat={:+.2} m/s2",
        out,
        o.width,
        o.height,
        canvas.vertex_count(),
        t,
        veh.spec.name,
        veh.x,
        veh.y,
        veh.speed_kmh(),
        veh.ay
    );
    for w in &veh.wheels {
        println!(
            "    {} N={:.0} N Fx={:+.0} N Fy={:+.0} N Tq={:+.0} Nm Fspr={:+.0} N Fdamp={:+.0} N a_lat={:+.2} m/s2",
            w.spec.name,
            w.normal_load,
            w.fx_body,
            w.fy_body,
            w.net_torque,
            w.spring_force,
            w.damper_force,
            w.a_lat
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Windowed application (winit 0.30 ApplicationHandler)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Keys {
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    space: bool,
    held: HashSet<KeyCode>,
}

struct App {
    o: Options,
    window: Option<Arc<Window>>,
    vk: Option<WindowVk>,
    canvas: Canvas,
    course: Course,
    veh: Vehicle,
    progress: Progress,
    ui: UiState,
    keys: Keys,
    accumulator: f64,
    last_frame: Instant,
    started: Instant,
    sim_time: f64,
    demo: bool,
    frames_drawn: u64,
    error: Option<String>,
}

impl App {
    fn new(o: Options) -> Self {
        let course = Course::default_course();
        let veh = Vehicle::new(o.vehicle, &course);
        let mut zoom = o.zoom;
        if o.vehicle == VehicleKind::Semi && (zoom - 20.0).abs() < 1e-6 {
            zoom = 15.0; // keep the whole articulated combination in view
        }
        let ui = UiState {
            fit_view: o.fit,
            zoom,
            show_forces: !o.no_forces,
            ..Default::default()
        };
        let demo = o.demo;
        Self {
            window: None,
            vk: None,
            canvas: Canvas::new(1280.0, 800.0),
            course,
            veh,
            progress: Progress::new(),
            ui,
            keys: Keys::default(),
            accumulator: 0.0,
            last_frame: Instant::now(),
            started: Instant::now(),
            sim_time: 0.0,
            demo,
            frames_drawn: 0,
            error: None,
            o,
        }
    }

    fn current_input(&self) -> Input {
        if self.demo {
            return demo_input(self.sim_time, self.veh.speed(), self.veh.spec.kind);
        }
        let mut throttle = 0.0;
        let mut brake = 0.0;
        if self.keys.up {
            throttle = 1.0;
        }
        if self.keys.down {
            // Down brakes while rolling forward, then engages reverse once slow.
            if self.veh.u > 1.0 {
                brake = 1.0;
                throttle = 0.0;
            } else {
                throttle = -0.6;
            }
        }
        let steer =
            (if self.keys.left { 1.0 } else { 0.0 }) - (if self.keys.right { 1.0 } else { 0.0 });
        Input {
            throttle,
            brake,
            steer,
            handbrake: self.keys.space,
        }
    }

    fn switch_vehicle(&mut self, kind: VehicleKind) {
        self.veh = Vehicle::new(kind, &self.course);
        self.progress.reset();
        self.ui.initialised = false;
        self.ui.zoom = if kind == VehicleKind::Semi {
            15.0
        } else {
            20.0
        };
        self.accumulator = 0.0;
        self.sim_time = 0.0;
        self.ui.time = 0.0;
        println!("[mathcar] vehicle -> {}", self.veh.spec.name);
    }

    fn reset(&mut self) {
        self.veh.reset(&self.course);
        self.progress.reset();
        self.ui.initialised = false;
        self.accumulator = 0.0;
        self.sim_time = 0.0;
        self.ui.time = 0.0;
        println!("[mathcar] reset");
    }

    fn update_and_render(&mut self) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;

        if !self.ui.paused {
            self.sim_time += dt;
            self.ui.time += dt as f32;
            self.accumulator = (self.accumulator + dt).min(0.1);
            let input = self.current_input();
            while self.accumulator >= FIXED_DT {
                self.veh.step(FIXED_DT, input, &self.course);
                self.progress.update(&self.veh, &self.course, FIXED_DT);
                self.accumulator -= FIXED_DT;
            }
        }

        let prep = {
            let Some(vk) = self.vk.as_mut() else { return };
            vk.prepare(size.width, size.height)
        };
        if let Err(e) = prep {
            self.error = Some(e);
            self.window = None;
            return;
        }
        let Some(vk) = self.vk.as_mut() else { return };
        if vk.extent.width == 0 || vk.extent.height == 0 {
            return;
        }
        let cw = vk.extent.width as f32;
        let ch = vk.extent.height as f32;
        self.canvas.clear(cw, ch);
        render_scene(
            &mut self.canvas,
            &self.veh,
            &self.course,
            &self.progress,
            &mut self.ui,
            dt as f32,
        );
        match vk.draw(&self.canvas, size.width, size.height) {
            Ok(_) => {
                self.frames_drawn += 1;
            }
            Err(e) => {
                self.error = Some(e);
                self.window = None;
            }
        }
    }

    fn handle_key(
        &mut self,
        event_loop: &ActiveEventLoop,
        code: KeyCode,
        pressed: bool,
        repeat: bool,
    ) {
        if pressed && !self.keys.held.insert(code) {
            return;
        }
        if !pressed {
            self.keys.held.remove(&code);
        }
        match code {
            KeyCode::ArrowUp => self.keys.up = pressed,
            KeyCode::ArrowDown => self.keys.down = pressed,
            KeyCode::ArrowLeft => self.keys.left = pressed,
            KeyCode::ArrowRight => self.keys.right = pressed,
            KeyCode::Space => self.keys.space = pressed,
            _ => {}
        }
        if !pressed || repeat {
            return;
        }
        match code {
            KeyCode::Escape => event_loop.exit(),
            KeyCode::KeyR => self.reset(),
            KeyCode::KeyV => {
                let next = self.veh.spec.kind.next();
                self.switch_vehicle(next);
            }
            KeyCode::Digit1 => self.switch_vehicle(VehicleKind::Car),
            KeyCode::Digit2 => self.switch_vehicle(VehicleKind::Bus),
            KeyCode::Digit3 => self.switch_vehicle(VehicleKind::Truck),
            KeyCode::Digit4 => self.switch_vehicle(VehicleKind::Semi),
            KeyCode::KeyF => {
                self.ui.fit_view = !self.ui.fit_view;
                self.ui.initialised = false;
            }
            KeyCode::KeyL => self.ui.show_forces = !self.ui.show_forces,
            KeyCode::KeyT => self.ui.show_trail = !self.ui.show_trail,
            KeyCode::KeyP => self.ui.paused = !self.ui.paused,
            KeyCode::Equal | KeyCode::NumpadAdd => {
                self.ui.fit_view = false;
                self.ui.zoom = (self.ui.zoom * 1.15).clamp(7.0, 55.0);
            }
            KeyCode::Minus | KeyCode::NumpadSubtract => {
                self.ui.fit_view = false;
                self.ui.zoom = (self.ui.zoom / 1.15).clamp(7.0, 55.0);
            }
            KeyCode::KeyH => {
                self.demo = !self.demo;
                println!("[mathcar] demo autopilot: {}", self.demo);
            }
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("MathCar - Vulkan Car Dynamics Lab (Stewart Calculus)")
            .with_inner_size(LogicalSize::new(self.o.width as f64, self.o.height as f64))
            .with_min_inner_size(LogicalSize::new(960.0, 640.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.error = Some(format!("create_window failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        match WindowVk::new(&window) {
            Ok(v) => {
                let size = v.extent;
                self.canvas = Canvas::new(size.width.max(1) as f32, size.height.max(1) as f32);
                self.vk = Some(v);
                self.window = Some(window);
                self.last_frame = Instant::now();
                self.ui.initialised = false;
                print_controls();
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => {
                if let Some(vk) = self.vk.as_mut() {
                    vk.request_recreate();
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.handle_key(event_loop, code, pressed, event.repeat);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) / 40.0,
                };
                if dy.abs() > 0.0 {
                    self.ui.fit_view = false;
                    self.ui.zoom = (self.ui.zoom * 1.1_f32.powf(dy)).clamp(7.0, 55.0);
                }
            }
            WindowEvent::RedrawRequested => {
                self.update_and_render();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(e) = &self.error {
            eprintln!("[mathcar] error: {e}");
            event_loop.exit();
            return;
        }
        if let Some(limit) = self.o.run_seconds {
            if self.started.elapsed().as_secs_f64() >= limit {
                if self.o.demo {
                    // print final telemetry for scripted demos
                    println!(
                        "[mathcar] demo end vehicle={} pos=({:.1},{:.1}) speed={:.1} km/h a_lat={:+.2} frames={}",
                        self.veh.spec.name,
                        self.veh.x,
                        self.veh.y,
                        self.veh.speed_kmh(),
                        self.veh.ay,
                        self.frames_drawn
                    );
                    for w in &self.veh.wheels {
                        println!(
                            "    {} N={:.0} N Fx={:+.0} N Fy={:+.0} N Fspr={:+.0} N Fdamp={:+.0} N a_lat={:+.2} m/s2",
                            w.spec.name,
                            w.normal_load,
                            w.fx_body,
                            w.fy_body,
                            w.spring_force,
                            w.damper_force,
                            w.a_lat
                        );
                    }
                } else {
                    println!(
                        "[mathcar] exiting after {:.1}s ({} frames drawn)",
                        limit, self.frames_drawn
                    );
                }
                event_loop.exit();
                return;
            }
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Drop Vulkan objects before the window/event loop goes away.
        self.vk = None;
        self.window = None;
    }
}

fn run_windowed(o: Options) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop::new: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(o);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("event loop error: {e}"))?;
    if let Some(e) = app.error.take() {
        return Err(e);
    }
    Ok(())
}

fn main() {
    let o = parse_args();
    if o.selftest {
        selftest();
        return;
    }
    let result = if o.headless {
        run_headless(&o)
    } else {
        run_windowed(o)
    };
    if let Err(e) = result {
        eprintln!("[mathcar] fatal: {e}");
        std::process::exit(1);
    }
}
