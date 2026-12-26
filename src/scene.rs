//! Scene + HUD drawing: everything is turned into triangles on the Canvas.
//! The Vulkan layer only has to upload one vertex buffer and draw it.

use crate::canvas::{Canvas, Color, mix, rgba, with_alpha};
use crate::sim::*;

const LEFT_W: f32 = 290.0;
const RIGHT_W: f32 = 376.0;
const MARGIN: f32 = 12.0;

// palette
const C_TEXT: Color = [0.90, 0.93, 0.97, 1.0];
const C_DIM: Color = [0.56, 0.62, 0.72, 1.0];
const C_FAINT: Color = [0.40, 0.46, 0.56, 1.0];
const C_PANEL: Color = [0.075, 0.090, 0.120, 0.88];
const C_PANEL_BORDER: Color = [0.28, 0.34, 0.44, 0.95];
const C_FX: Color = [1.0, 0.58, 0.16, 1.0];
const C_FY: Color = [0.22, 0.82, 1.0, 1.0];
const C_ALAT: Color = [1.0, 0.25, 0.30, 1.0];
const C_SPRING: Color = [0.35, 0.95, 0.48, 1.0];
const C_DAMPER: Color = [0.95, 0.36, 0.95, 1.0];
const C_TORQUE: Color = [1.0, 0.86, 0.22, 1.0];
const C_VEL: Color = [0.96, 0.97, 1.0, 1.0];
const C_GREEN: Color = [0.35, 1.0, 0.52, 1.0];
const C_RED: Color = [1.0, 0.30, 0.30, 1.0];
const C_JOINT: Color = [1.0, 0.42, 0.78, 1.0];
const C_ALONG: Color = [0.72, 1.0, 0.35, 1.0];
const ACCEL_M_PER_MS2: f64 = 0.35; // metres of arrow per m/s^2 of lateral acceleration

pub struct UiState {
    pub fit_view: bool,
    pub zoom: f32,
    pub cam_x: f64,
    pub cam_y: f64,
    pub show_forces: bool,
    pub show_trail: bool,
    pub paused: bool,
    pub time: f32,
    pub initialised: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            fit_view: false,
            zoom: 20.0,
            cam_x: 0.0,
            cam_y: 0.0,
            show_forces: true,
            show_trail: true,
            paused: false,
            time: 0.0,
            initialised: false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct View {
    pub cx: f32,
    pub cy: f32,
    pub scale: f32,
    pub wx: f64,
    pub wy: f64,
}

impl View {
    pub fn ws(&self, p: V2) -> (f32, f32) {
        (
            self.cx + (p.x - self.wx) as f32 * self.scale,
            self.cy - (p.y - self.wy) as f32 * self.scale,
        )
    }
}

/// Draw bitmap text at `scale`, shrinking it if needed to fit within `max_w`.
/// Returns the scale actually used.
fn text_fit(
    canvas: &mut Canvas,
    x: f32,
    y: f32,
    scale: f32,
    min_scale: f32,
    col: Color,
    text: &str,
    max_w: f32,
) -> f32 {
    let chars = text.chars().count() as f32;
    let mut sc = scale;
    if chars > 0.0 {
        let fit = max_w / (chars * 6.0);
        if fit < sc {
            sc = fit.max(min_scale);
        }
    }
    canvas.text(x, y, sc, col, text);
    sc
}

fn view_layout(w: f32, h: f32) -> (f32, f32, f32, f32) {
    let x0 = MARGIN + LEFT_W + 10.0;
    let x1 = w - MARGIN - RIGHT_W - 10.0;
    let y0 = MARGIN + 10.0;
    let y1 = h - MARGIN - 10.0;
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    ((x1 - x0).max(50.0), (y1 - y0).max(50.0), cx, cy)
}

fn compute_view(veh: &Vehicle, course: &Course, ui: &mut UiState, dt: f32, w: f32, h: f32) -> View {
    let (av_w, av_h, cx, cy) = view_layout(w, h);
    let half_x = course.half_x;
    let half_y = course.half_y;
    if ui.fit_view {
        let s = ((av_w - 24.0) / (2.0 * half_x as f32))
            .min((av_h - 24.0) / (2.0 * half_y as f32))
            .max(2.0);
        return View {
            cx,
            cy,
            scale: s,
            wx: 0.0,
            wy: 0.0,
        };
    }
    let scale = ui.zoom.clamp(7.0, 55.0);
    let half_vis_x = (av_w * 0.5 / scale) as f64;
    let half_vis_y = (av_h * 0.5 / scale) as f64;
    // For an articulated truck, aim at the centre of the combined bounding
    // box so the whole tractor+trailer stays visible while it bends.
    let (mut tx, mut ty) = if let Some(tr) = &veh.trailer {
        let pts = [
            veh.body_to_world(V2::new(veh.spec.length * 0.5, veh.spec.width * 0.5)),
            veh.body_to_world(V2::new(veh.spec.length * 0.5, -veh.spec.width * 0.5)),
            veh.body_to_world(V2::new(-veh.spec.length * 0.5, veh.spec.width * 0.5)),
            veh.body_to_world(V2::new(-veh.spec.length * 0.5, -veh.spec.width * 0.5)),
            tr.body_to_world(V2::new(5.3, 1.275)),
            tr.body_to_world(V2::new(5.3, -1.275)),
            tr.body_to_world(V2::new(-8.2, 1.275)),
            tr.body_to_world(V2::new(-8.2, -1.275)),
        ];
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in pts {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
    } else {
        (veh.x + veh.u * 0.35, veh.y + veh.v * 0.35)
    };
    tx = if half_vis_x * 2.0 >= 2.0 * half_x {
        0.0
    } else {
        tx.clamp(-half_x + half_vis_x, half_x - half_vis_x)
    };
    ty = if half_vis_y * 2.0 >= 2.0 * half_y {
        0.0
    } else {
        ty.clamp(-half_y + half_vis_y, half_y - half_vis_y)
    };
    if !ui.initialised {
        ui.cam_x = tx;
        ui.cam_y = ty;
        ui.initialised = true;
    } else {
        let k = 1.0 - (-dt * 7.0).exp();
        ui.cam_x += (tx - ui.cam_x) * k as f64;
        ui.cam_y += (ty - ui.cam_y) * k as f64;
    }
    View {
        cx,
        cy,
        scale,
        wx: ui.cam_x,
        wy: ui.cam_y,
    }
}

pub fn render_scene(
    canvas: &mut Canvas,
    veh: &Vehicle,
    course: &Course,
    progress: &Progress,
    ui: &mut UiState,
    dt: f32,
) {
    let w = canvas.w;
    let h = canvas.h;
    let view = compute_view(veh, course, ui, dt, w, h);

    // background
    canvas.rect_vgrad(0.0, 0.0, w, h, rgba(16, 20, 29, 255), rgba(8, 10, 15, 255));

    draw_arena(canvas, &view, course, ui.time);
    draw_checkpoints(canvas, &view, course, progress, ui.time);
    if ui.show_trail {
        draw_trail(canvas, &view, veh);
    }
    draw_vehicle(canvas, &view, veh, ui);
    if ui.show_forces {
        draw_forces(canvas, &view, veh);
    }
    draw_cg_vectors(canvas, &view, veh, ui);
    draw_wheel_labels(canvas, &view, veh, ui);

    // HUD
    draw_left_panel(canvas, veh, course, progress, ui, &view);
    draw_right_panel(canvas, veh, ui);
    draw_top_banner(canvas, veh, course, progress, ui, w);

    if ui.paused {
        canvas.rect(0.0, 0.0, w, h, [0.02, 0.03, 0.05, 0.55]);
        let scale = 3.2;
        let text = "PAUSED";
        let tw = canvas.text_width(scale, text);
        canvas.text_shadow(w * 0.5 - tw * 0.5, h * 0.42, scale, C_TEXT, text);
        let text2 = "PRESS P TO RESUME";
        let tw2 = canvas.text_width(1.8, text2);
        canvas.text_shadow(w * 0.5 - tw2 * 0.5, h * 0.42 + 34.0, 1.8, C_DIM, text2);
    }
}

fn draw_arena(canvas: &mut Canvas, view: &View, course: &Course, time: f32) {
    let p0 = view.ws(V2::new(-course.half_x, course.half_y));
    let p1 = view.ws(V2::new(course.half_x, -course.half_y));
    // floor
    // floor
    canvas.rect_vgrad(
        p0.0,
        p0.1,
        p1.0 - p0.0,
        p1.1 - p0.1,
        rgba(30, 36, 48, 255),
        rgba(21, 25, 34, 255),
    );

    // grid every 4 m, with stronger 8 m major lines
    let step = 4.0;
    let mut gx = (-course.half_x / step).ceil() * step;
    while gx <= course.half_x + 1e-6 {
        let a = view.ws(V2::new(gx, course.half_y));
        let b = view.ws(V2::new(gx, -course.half_y));
        let major = ((gx / 8.0).round() * 8.0 - gx).abs() < 1e-6;
        let alpha = if major { 0.13 } else { 0.06 };
        canvas.line(
            a,
            b,
            if major { 1.4 } else { 1.0 },
            [0.65, 0.75, 0.9, alpha],
        );
        gx += step;
    }
    let mut gy = (-course.half_y / step).ceil() * step;
    while gy <= course.half_y + 1e-6 {
        let a = view.ws(V2::new(-course.half_x, gy));
        let b = view.ws(V2::new(course.half_x, gy));
        let major = ((gy / 8.0).round() * 8.0 - gy).abs() < 1e-6;
        let alpha = if major { 0.13 } else { 0.06 };
        canvas.line(
            a,
            b,
            if major { 1.4 } else { 1.0 },
            [0.65, 0.75, 0.9, alpha],
        );
        gy += step;
    }

    // outer wall: thick band just outside the playfield
    let wall_t = 0.55;
    let wall_col = rgba(52, 60, 78, 255);
    let edge = rgba(105, 122, 152, 255);
    let a = view.ws(V2::new(-course.half_x - wall_t, course.half_y + wall_t));
    let b = view.ws(V2::new(course.half_x + wall_t, -course.half_y - wall_t));
    // top/bottom/left/right bands (fill arena edge with border)
    canvas.rect(a.0, a.1, b.0 - a.0, wall_t as f32 * view.scale, wall_col);
    canvas.rect(
        a.0,
        b.1 - wall_t as f32 * view.scale,
        b.0 - a.0,
        wall_t as f32 * view.scale,
        wall_col,
    );
    canvas.rect(a.0, a.1, wall_t as f32 * view.scale, b.1 - a.1, wall_col);
    canvas.rect(
        b.0 - wall_t as f32 * view.scale,
        a.1,
        wall_t as f32 * view.scale,
        b.1 - a.1,
        wall_col,
    );
    let e = 2.0;
    let i0 = view.ws(V2::new(-course.half_x, course.half_y));
    let i1 = view.ws(V2::new(course.half_x, -course.half_y));
    canvas.rect_outline(i0.0, i0.1, i1.0 - i0.0, i1.1 - i0.1, e, edge);

    // start position marker
    let s = view.ws(V2::new(course.start_x, course.start_y));
    let hd = (
        course.start_theta.cos() as f32,
        -course.start_theta.sin() as f32,
    );
    let st = 18.0;
    canvas.line(
        (s.0 - hd.1 * st, s.1 + hd.0 * st),
        (s.0 + hd.1 * st, s.1 - hd.0 * st),
        3.0,
        [0.95, 0.95, 0.95, 0.55],
    );
    canvas.arrow(
        s,
        (s.0 + hd.0 * 34.0, s.1 + hd.1 * 34.0),
        2.5,
        9.0,
        9.0,
        [0.95, 0.95, 0.95, 0.55],
    );

    // obstacles
    for b in &course.boxes {
        let p0 = view.ws(V2::new(b.x - b.hx, b.y + b.hy));
        let p1 = view.ws(V2::new(b.x + b.hx, b.y - b.hy));
        // shadow
        canvas.rect(
            p0.0 + 4.0,
            p0.1 + 5.0,
            p1.0 - p0.0,
            p1.1 - p0.1,
            [0.0, 0.0, 0.0, 0.30],
        );
        canvas.rect(p0.0, p0.1, p1.0 - p0.0, p1.1 - p0.1, rgba(52, 59, 74, 255));
        canvas.rect_outline(
            p0.0,
            p0.1,
            p1.0 - p0.0,
            p1.1 - p0.1,
            2.0,
            rgba(120, 136, 166, 255),
        );
        let inset = 5.0;
        if p1.0 - p0.0 > 2.0 * inset && p1.1 - p0.1 > 2.0 * inset {
            canvas.rect_outline(
                p0.0 + inset,
                p0.1 + inset,
                p1.0 - p0.0 - 2.0 * inset,
                p1.1 - p0.1 - 2.0 * inset,
                1.2,
                [0.55, 0.63, 0.78, 0.35],
            );
        }
        // hazard corner ticks
        // hazard corner ticks on all four corners
        let t = 8.0;
        let hazard = rgba(240, 180, 60, 255);
        canvas.line((p0.0, p0.1), (p0.0 + t, p0.1), 3.0, hazard);
        canvas.line((p0.0, p0.1), (p0.0, p0.1 + t), 3.0, hazard);
        canvas.line((p1.0, p0.1), (p1.0 - t, p0.1), 3.0, hazard);
        canvas.line((p1.0, p0.1), (p1.0, p0.1 + t), 3.0, hazard);
        canvas.line((p0.0, p1.1), (p0.0 + t, p1.1), 3.0, hazard);
        canvas.line((p0.0, p1.1), (p0.0, p1.1 - t), 3.0, hazard);
        canvas.line((p1.0, p1.1), (p1.0 - t, p1.1), 3.0, hazard);
        canvas.line((p1.0, p1.1), (p1.0, p1.1 - t), 3.0, hazard);
    }
    for c in &course.circles {
        let p = view.ws(V2::new(c.x, c.y));
        let r = c.r as f32 * view.scale;
        canvas.circle(p.0 + 4.0, p.1 + 5.0, r, [0.0, 0.0, 0.0, 0.30], 24);
        canvas.circle(p.0, p.1, r, rgba(224, 108, 36, 255), 24);
        canvas.circle_outline(p.0, p.1, r, 2.0, rgba(255, 178, 92, 255), 24);
        canvas.circle(p.0, p.1, r * 0.45, rgba(255, 196, 120, 255), 18);
        canvas.circle(p.0, p.1, r * 0.20, rgba(80, 42, 18, 255), 12);
    }

    // subtle vignette-ish top/bottom bars are unnecessary; the HUD floats on top
    let _ = time;
}

fn draw_checkpoints(
    canvas: &mut Canvas,
    view: &View,
    course: &Course,
    progress: &Progress,
    time: f32,
) {
    for (i, cp) in course.checkpoints.iter().enumerate() {
        let p = view.ws(V2::new(cp.x, cp.y));
        let r = cp.r as f32 * view.scale;
        let is_next = i == progress.next_cp;
        let is_done = i < progress.next_cp;
        if is_next {
            let pulse = 0.72 + 0.28 * ((time * 4.0).sin() * 0.5 + 0.5);
            canvas.circle(
                p.0,
                p.1,
                r * 0.96,
                [0.25, 1.0, 0.55, 0.07 + 0.05 * pulse],
                40,
            );
            canvas.ring(p.0, p.1, r * 0.88, r * 0.96, [0.35, 1.0, 0.55, 0.85], 40);
            canvas.ring(
                p.0,
                p.1,
                r * 0.96,
                r * 0.99,
                [0.35, 1.0, 0.55, 0.35 * pulse],
                40,
            );
            canvas.ring(p.0, p.1, r * 0.62, r * 0.66, [0.35, 1.0, 0.55, 0.22], 36);
            let label = format!("{}", i + 1);
            let sc = 2.4;
            let tw = canvas.text_width(sc, &label);
            canvas.text_shadow(
                p.0 - tw * 0.5,
                p.1 - 7.5,
                sc,
                [0.62, 1.0, 0.74, 0.98],
                &label,
            );
        } else {
            let col = if is_done {
                [0.28, 0.62, 0.40, 0.38]
            } else {
                [0.55, 0.64, 0.80, 0.38]
            };
            if is_done {
                canvas.circle(p.0, p.1, r * 0.92, [0.28, 0.72, 0.42, 0.06], 28);
            }
            canvas.ring(p.0, p.1, r * 0.92, r * 0.98, col, 36);
            let label = format!("{}", i + 1);
            let sc = 1.6;
            let tw = canvas.text_width(sc, &label);
            canvas.text(
                p.0 - tw * 0.5,
                p.1 - 5.5,
                sc,
                if is_done {
                    [0.4, 0.65, 0.48, 0.6]
                } else {
                    [0.6, 0.68, 0.82, 0.6]
                },
                &label,
            );
        }
    }
}

fn draw_trail_points(canvas: &mut Canvas, view: &View, pts_world: &[V2], tint: [f32; 3]) {
    if pts_world.len() < 2 {
        return;
    }
    let pts: Vec<(f32, f32)> = pts_world.iter().map(|p| view.ws(*p)).collect();
    for i in 0..pts.len() - 1 {
        let fade = (i as f32 / pts.len() as f32).powf(1.6);
        canvas.line(
            pts[i],
            pts[i + 1],
            2.4,
            [tint[0], tint[1], tint[2], 0.10 + 0.48 * fade],
        );
    }
}

fn draw_trail(canvas: &mut Canvas, view: &View, veh: &Vehicle) {
    draw_trail_points(canvas, view, &veh.trail, [0.82, 0.88, 1.0]);
    if let Some(tr) = &veh.trailer {
        draw_trail_points(canvas, view, &tr.trail, [1.0, 0.72, 0.45]);
    }
}

fn pose_world(x: f64, y: f64, theta: f64, lx: f64, ly: f64) -> V2 {
    V2::new(x, y).add(V2::new(lx, ly).rotate(theta))
}

fn local_pt(v: &Vehicle, lx: f64, ly: f64) -> V2 {
    pose_world(v.x, v.y, v.theta, lx, ly)
}

fn pose_box(
    canvas: &mut Canvas,
    view: &View,
    x: f64,
    y: f64,
    theta: f64,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    col: Color,
) {
    let p = [
        pose_world(x, y, theta, cx - hx, cy - hy),
        pose_world(x, y, theta, cx + hx, cy - hy),
        pose_world(x, y, theta, cx + hx, cy + hy),
        pose_world(x, y, theta, cx - hx, cy + hy),
    ];
    let s: Vec<(f32, f32)> = p.iter().map(|q| view.ws(*q)).collect();
    canvas.quad(s[0], s[1], s[2], s[3], col);
}

fn pose_box_outline(
    canvas: &mut Canvas,
    view: &View,
    x: f64,
    y: f64,
    theta: f64,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    t: f32,
    col: Color,
) {
    let p = [
        pose_world(x, y, theta, cx - hx, cy - hy),
        pose_world(x, y, theta, cx + hx, cy - hy),
        pose_world(x, y, theta, cx + hx, cy + hy),
        pose_world(x, y, theta, cx - hx, cy + hy),
    ];
    let s: Vec<(f32, f32)> = p.iter().map(|q| view.ws(*q)).collect();
    for i in 0..4 {
        canvas.line(s[i], s[(i + 1) % 4], t, col);
    }
}

/// Filled rounded rectangle oriented in the body frame.
#[allow(clippy::too_many_arguments)]
fn pose_round_box(
    canvas: &mut Canvas,
    view: &View,
    x: f64,
    y: f64,
    theta: f64,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    radius: f64,
    col: Color,
) {
    let r = radius.min(hx).min(hy).max(0.0);
    if r <= 1e-6 {
        pose_box(canvas, view, x, y, theta, cx, cy, hx, hy, col);
        return;
    }
    const SEG: usize = 4;
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(4 * (SEG + 1));
    let corners = [
        (
            cx + hx - r,
            cy + hy - r,
            0.0_f64,
            0.5 * std::f64::consts::PI,
        ),
        (
            cx - hx + r,
            cy + hy - r,
            0.5 * std::f64::consts::PI,
            std::f64::consts::PI,
        ),
        (
            cx - hx + r,
            cy - hy + r,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
        (
            cx + hx - r,
            cy - hy + r,
            1.5 * std::f64::consts::PI,
            2.0 * std::f64::consts::PI,
        ),
    ];
    for (ccx, ccy, a0, a1) in corners {
        for i in 0..=SEG {
            let t = a0 + (a1 - a0) * i as f64 / SEG as f64;
            let p = pose_world(x, y, theta, ccx + r * t.cos(), ccy + r * t.sin());
            pts.push(view.ws(p));
        }
    }
    let center = view.ws(pose_world(x, y, theta, cx, cy));
    let n = pts.len();
    for i in 0..n {
        canvas.tri(center, pts[i], pts[(i + 1) % n], col);
    }
}

/// Rounded rectangle outline oriented in the body frame.
#[allow(clippy::too_many_arguments)]
fn pose_round_box_outline(
    canvas: &mut Canvas,
    view: &View,
    x: f64,
    y: f64,
    theta: f64,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    radius: f64,
    t: f32,
    col: Color,
) {
    let r = radius.min(hx).min(hy).max(0.0);
    if r <= 1e-6 {
        pose_box_outline(canvas, view, x, y, theta, cx, cy, hx, hy, t, col);
        return;
    }
    const SEG: usize = 4;
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(4 * (SEG + 1));
    let corners = [
        (
            cx + hx - r,
            cy + hy - r,
            0.0_f64,
            0.5 * std::f64::consts::PI,
        ),
        (
            cx - hx + r,
            cy + hy - r,
            0.5 * std::f64::consts::PI,
            std::f64::consts::PI,
        ),
        (
            cx - hx + r,
            cy - hy + r,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
        (
            cx + hx - r,
            cy - hy + r,
            1.5 * std::f64::consts::PI,
            2.0 * std::f64::consts::PI,
        ),
    ];
    for (ccx, ccy, a0, a1) in corners {
        for i in 0..=SEG {
            let t = a0 + (a1 - a0) * i as f64 / SEG as f64;
            let p = pose_world(x, y, theta, ccx + r * t.cos(), ccy + r * t.sin());
            pts.push(view.ws(p));
        }
    }
    let n = pts.len();
    for i in 0..n {
        canvas.line(pts[i], pts[(i + 1) % n], t, col);
    }
}

fn local_round_box(
    canvas: &mut Canvas,
    view: &View,
    v: &Vehicle,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    r: f64,
    col: Color,
) {
    pose_round_box(canvas, view, v.x, v.y, v.theta, cx, cy, hx, hy, r, col);
}

fn local_round_box_outline(
    canvas: &mut Canvas,
    view: &View,
    v: &Vehicle,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    r: f64,
    t: f32,
    col: Color,
) {
    pose_round_box_outline(canvas, view, v.x, v.y, v.theta, cx, cy, hx, hy, r, t, col);
}

fn local_box(
    canvas: &mut Canvas,
    view: &View,
    v: &Vehicle,
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    col: Color,
) {
    pose_box(canvas, view, v.x, v.y, v.theta, cx, cy, hx, hy, col);
}

fn draw_wheels(
    canvas: &mut Canvas,
    view: &View,
    x: f64,
    y: f64,
    theta: f64,
    wheels: &[WheelState],
    _ui: &UiState,
) {
    for w in wheels {
        let hub = view.ws(w.world_pos);
        let r = w.spec.radius;
        let thickness = 0.16 + r * 0.16;
        let (ss, sc) = w.steer.sin_cos();
        // Build the tyre polygon in the wheel frame (steer angle), then map it
        // into the vehicle body frame (theta). Only the steer angle rotates the
        // wheel rectangle; the body rotation is applied exactly once.
        let local_to_screen = |lx: f64, ly: f64| -> (f32, f32) {
            let wx = lx * sc - ly * ss;
            let wy = lx * ss + ly * sc;
            view.ws(pose_world(
                x,
                y,
                theta,
                w.spec.pos.x + wx,
                w.spec.pos.y + wy,
            ))
        };
        let corner_r = (thickness * 0.45).min(r * 0.4);
        const SEG: usize = 3;
        let mut pts: Vec<(f32, f32)> = Vec::with_capacity(4 * (SEG + 1));
        let corners = [
            (
                r - corner_r,
                thickness - corner_r,
                0.0_f64,
                0.5 * std::f64::consts::PI,
            ),
            (
                -r + corner_r,
                thickness - corner_r,
                0.5 * std::f64::consts::PI,
                std::f64::consts::PI,
            ),
            (
                -r + corner_r,
                -thickness + corner_r,
                std::f64::consts::PI,
                1.5 * std::f64::consts::PI,
            ),
            (
                r - corner_r,
                -thickness + corner_r,
                1.5 * std::f64::consts::PI,
                2.0 * std::f64::consts::PI,
            ),
        ];
        for (cx, cy, a0, a1) in corners {
            for i in 0..=SEG {
                let t = a0 + (a1 - a0) * i as f64 / SEG as f64;
                pts.push(local_to_screen(
                    cx + corner_r * t.cos(),
                    cy + corner_r * t.sin(),
                ));
            }
        }
        let n = pts.len();
        for i in 0..n {
            canvas.tri(hub, pts[i], pts[(i + 1) % n], [0.035, 0.040, 0.050, 1.0]);
        }
        for i in 0..n {
            canvas.line(pts[i], pts[(i + 1) % n], 1.1, [0.26, 0.29, 0.34, 1.0]);
        }
        // wheel rim + normal-load indicator
        let ratio = (w.normal_load / w.spec.static_load.max(1.0)) as f32;
        let base_r = ((0.31 * r * view.scale as f64) as f32).clamp(2.0, 8.0);
        canvas.circle(hub.0, hub.1, base_r, [0.20, 0.23, 0.28, 1.0], 12);
        if ratio <= 0.03 {
            canvas.circle_outline(hub.0, hub.1, base_r, 1.3, [0.55, 0.60, 0.68, 0.7], 14);
            canvas.line(
                (hub.0 - base_r, hub.1 - base_r),
                (hub.0 + base_r, hub.1 + base_r),
                1.9,
                C_RED,
            );
            canvas.line(
                (hub.0 - base_r, hub.1 + base_r),
                (hub.0 + base_r, hub.1 - base_r),
                1.9,
                C_RED,
            );
        } else {
            let load_r = base_r * (0.52 + 0.52 * ratio.clamp(0.0, 1.7));
            let col = mix(
                [0.20, 0.45, 0.65, 1.0],
                [0.65, 0.95, 1.0, 1.0],
                (ratio * 0.8).clamp(0.0, 1.0),
            );
            canvas.ring(
                hub.0,
                hub.1,
                (base_r * 0.80).max(1.4),
                load_r.max(base_r * 0.82),
                col,
                14,
            );
            canvas.circle(hub.0, hub.1, base_r * 0.34, [0.86, 0.90, 0.96, 1.0], 8);
            if w.spec.driven {
                canvas.circle(hub.0, hub.1, (base_r * 0.17).max(1.0), C_FX, 6);
            }
        }
        let max_brake = (w.spec.max_brake_torque + w.spec.handbrake_torque).max(1.0);
        let locked = w.brake_torque > max_brake * 0.02 && w.omega.abs() < 0.5;
        if locked {
            let lock_r = ((r * view.scale as f64) as f32 * 0.88).clamp(4.0, 22.0);
            canvas.circle_outline(hub.0, hub.1, lock_r, 1.8, C_RED, 16);
        }
    }
}

fn draw_wheel_label(canvas: &mut Canvas, view: &View, w: &WheelState, x: f64, y: f64, theta: f64) {
    let max_brake = (w.spec.max_brake_torque + w.spec.handbrake_torque).max(1.0);
    let locked = w.brake_torque > max_brake * 0.02 && w.omega.abs() < 0.5;
    let label = w.spec.name;
    let sc = 0.92;
    let tw = canvas.text_width(sc, label);
    let sign = if w.spec.pos.y >= 0.0 { 1.0 } else { -1.0 };
    let lp = pose_world(
        x,
        y,
        theta,
        w.spec.pos.x,
        w.spec.pos.y + sign * (w.spec.radius + 0.55),
    );
    let ps = view.ws(lp);
    let bx = ps.0 - tw * 0.5 - 3.0;
    let by = ps.1 - 2.0;
    let bw = tw + 6.0;
    let bh = 7.0 * sc + 3.0;
    let pill = if locked {
        [0.32, 0.05, 0.05, 0.85]
    } else {
        [0.03, 0.04, 0.06, 0.72]
    };
    canvas.round_rect(bx, by, bw, bh, 2.0, pill);
    if locked {
        canvas.round_rect_outline(bx, by, bw, bh, 2.0, 1.0, C_RED);
    }
    canvas.text(
        ps.0 - tw * 0.5,
        by + 1.0,
        sc,
        if locked {
            [1.0, 0.78, 0.74, 0.98]
        } else {
            [0.90, 0.94, 0.99, 0.96]
        },
        &label,
    );
}

fn draw_wheel_labels(canvas: &mut Canvas, view: &View, veh: &Vehicle, ui: &UiState) {
    if ui.fit_view || view.scale < 12.5 {
        return;
    }
    for w in &veh.wheels {
        draw_wheel_label(canvas, view, w, veh.x, veh.y, veh.theta);
    }
    if let Some(tr) = &veh.trailer {
        for w in &tr.wheels {
            draw_wheel_label(canvas, view, w, tr.x, tr.y, tr.theta);
        }
    }
}

fn draw_trailer(canvas: &mut Canvas, view: &View, tr: &Trailer, ui: &UiState) {
    let bc = [
        tr.spec.body_color[0],
        tr.spec.body_color[1],
        tr.spec.body_color[2],
        1.0,
    ];
    let ac = [
        tr.spec.accent_color[0],
        tr.spec.accent_color[1],
        tr.spec.accent_color[2],
        1.0,
    ];
    let dark = [0.08, 0.10, 0.14, 1.0];
    let outline = [0.02, 0.03, 0.05, 0.95];
    let (x, y, th) = (tr.x, tr.y, tr.theta);

    // ground shadow, then box-body (local range x: -8.2 .. +5.3, centre -1.45)
    pose_round_box(
        canvas,
        view,
        x,
        y,
        th,
        -1.27,
        -0.16,
        6.83,
        1.31,
        0.18,
        [0.0, 0.0, 0.0, 0.38],
    );
    pose_round_box(canvas, view, x, y, th, -1.45, 0.0, 6.75, 1.25, 0.22, bc);
    pose_round_box_outline(
        canvas, view, x, y, th, -1.45, 0.0, 6.75, 1.25, 0.22, 2.0, outline,
    );
    // roof panel
    pose_round_box(
        canvas,
        view,
        x,
        y,
        th,
        -1.45,
        0.0,
        6.45,
        1.05,
        0.16,
        mix(bc, [0.55, 0.60, 0.68, 1.0], 0.14),
    );
    pose_round_box_outline(
        canvas,
        view,
        x,
        y,
        th,
        -1.45,
        0.0,
        6.45,
        1.05,
        0.16,
        1.0,
        [0.0, 0.0, 0.0, 0.28],
    );
    // roof ribs
    for k in 0..10 {
        let cx = -7.45 + k as f64 * 1.32;
        pose_box(
            canvas,
            view,
            x,
            y,
            th,
            cx,
            0.0,
            0.035,
            1.12,
            [0.0, 0.0, 0.0, 0.20],
        );
    }
    // side accent stripes
    pose_box(canvas, view, x, y, th, -1.45, 1.17, 6.55, 0.07, ac);
    pose_box(canvas, view, x, y, th, -1.45, -1.17, 6.55, 0.07, ac);
    // side marker lights
    for k in 0..5 {
        let cx = -7.0 + k as f64 * 2.9;
        pose_box(
            canvas,
            view,
            x,
            y,
            th,
            cx,
            1.235,
            0.10,
            0.03,
            [1.0, 0.72, 0.25, 1.0],
        );
        pose_box(
            canvas,
            view,
            x,
            y,
            th,
            cx,
            -1.235,
            0.10,
            0.03,
            [1.0, 0.72, 0.25, 1.0],
        );
    }
    // front bulkhead and rear doors
    pose_box(
        canvas,
        view,
        x,
        y,
        th,
        5.22,
        0.0,
        0.08,
        1.20,
        mix(bc, [0.0, 0.0, 0.0, 1.0], 0.16),
    );
    pose_box(
        canvas,
        view,
        x,
        y,
        th,
        -8.12,
        0.0,
        0.08,
        1.20,
        [0.24, 0.27, 0.32, 1.0],
    );
    pose_box(
        canvas,
        view,
        x,
        y,
        th,
        -8.19,
        0.0,
        0.02,
        1.08,
        [0.0, 0.0, 0.0, 0.45],
    );
    // rear lights
    pose_box(
        canvas,
        view,
        x,
        y,
        th,
        -8.19,
        0.92,
        0.04,
        0.15,
        [1.0, 0.15, 0.12, 1.0],
    );
    pose_box(
        canvas,
        view,
        x,
        y,
        th,
        -8.19,
        -0.92,
        0.04,
        0.15,
        [1.0, 0.15, 0.12, 1.0],
    );
    // underride bar
    pose_box(canvas, view, x, y, th, -8.22, 0.0, 0.05, 1.15, dark);
    // kingpin plate
    let kp = view.ws(pose_world(x, y, th, SEMI_KINGPIN_X, 0.0));
    let kr = (0.55 * view.scale as f64).max(4.0) as f32;
    canvas.circle(kp.0, kp.1, kr, [0.15, 0.17, 0.21, 1.0], 14);
    canvas.circle_outline(kp.0, kp.1, kr, 1.4, [0.62, 0.67, 0.78, 0.85], 16);
    canvas.circle(kp.0, kp.1, kr * 0.28, [0.62, 0.67, 0.78, 0.95], 10);

    draw_wheels(canvas, view, x, y, th, &tr.wheels, ui);
}

fn draw_vehicle(canvas: &mut Canvas, view: &View, veh: &Vehicle, ui: &UiState) {
    let bc = [
        veh.spec.body_color[0],
        veh.spec.body_color[1],
        veh.spec.body_color[2],
        1.0,
    ];
    let ac = [
        veh.spec.accent_color[0],
        veh.spec.accent_color[1],
        veh.spec.accent_color[2],
        1.0,
    ];
    let dark = [0.08, 0.10, 0.14, 1.0];
    let glass = [0.14, 0.22, 0.31, 1.0];
    let outline = [0.02, 0.03, 0.05, 0.95];

    // Draw the trailer first so the tractor sits on top at the fifth wheel.
    if let Some(tr) = &veh.trailer {
        draw_trailer(canvas, view, tr, ui);
    }

    // ground shadow
    local_round_box(
        canvas,
        view,
        veh,
        0.18,
        -0.16,
        veh.spec.length * 0.5 + 0.08,
        veh.spec.width * 0.5 + 0.06,
        0.30,
        [0.0, 0.0, 0.0, 0.38],
    );

    match veh.spec.kind {
        VehicleKind::Car => {
            local_round_box(canvas, view, veh, 0.0, 0.0, 2.18, 0.88, 0.34, bc);
            local_round_box_outline(canvas, view, veh, 0.0, 0.0, 2.18, 0.88, 0.34, 1.8, outline);
            // racing stripes
            local_box(canvas, view, veh, 0.25, 0.28, 1.85, 0.11, ac);
            local_box(canvas, view, veh, 0.25, -0.28, 1.85, 0.11, ac);
            // glass
            local_box(canvas, view, veh, 0.74, 0.0, 0.24, 0.72, glass);
            local_box(canvas, view, veh, -1.30, 0.0, 0.18, 0.68, glass);
            // roof
            local_round_box(
                canvas,
                view,
                veh,
                -0.34,
                0.0,
                0.66,
                0.62,
                0.18,
                mix(bc, [0.0, 0.0, 0.0, 1.0], 0.16),
            );
            local_round_box_outline(
                canvas,
                view,
                veh,
                -0.34,
                0.0,
                0.66,
                0.62,
                0.18,
                1.0,
                [0.0, 0.0, 0.0, 0.40],
            );
            // hood vents
            local_box(
                canvas,
                view,
                veh,
                1.45,
                0.0,
                0.045,
                0.45,
                [0.0, 0.0, 0.0, 0.32],
            );
            // mirrors
            local_box(canvas, view, veh, 0.68, 0.96, 0.10, 0.10, dark);
            local_box(canvas, view, veh, 0.68, -0.96, 0.10, 0.10, dark);
            // headlights / tail lights
            let hl_l = view.ws(local_pt(veh, 2.06, 0.58));
            let hl_r = view.ws(local_pt(veh, 2.06, -0.58));
            let r = (0.10 * view.scale as f64).max(1.5) as f32;
            canvas.circle(hl_l.0, hl_l.1, r, [1.0, 0.95, 0.62, 1.0], 10);
            canvas.circle(hl_r.0, hl_r.1, r, [1.0, 0.95, 0.62, 1.0], 10);
            local_box(
                canvas,
                view,
                veh,
                -2.19,
                0.58,
                0.045,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -2.19,
                -0.58,
                0.045,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
        }
        VehicleKind::Bus => {
            local_round_box(canvas, view, veh, 0.0, 0.0, 6.0, 1.25, 0.34, bc);
            local_round_box_outline(canvas, view, veh, 0.0, 0.0, 6.0, 1.25, 0.34, 2.0, outline);
            // roof panel
            local_round_box(
                canvas,
                view,
                veh,
                -0.2,
                0.0,
                5.25,
                0.98,
                0.24,
                mix(bc, [1.0, 1.0, 1.0, 1.0], 0.16),
            );
            local_round_box_outline(
                canvas,
                view,
                veh,
                -0.2,
                0.0,
                5.25,
                0.98,
                0.24,
                1.2,
                [0.0, 0.0, 0.0, 0.35],
            );
            // roof hatches
            local_box(
                canvas,
                view,
                veh,
                1.9,
                0.0,
                0.45,
                0.42,
                mix(bc, [0.0, 0.0, 0.0, 1.0], 0.18),
            );
            local_box(
                canvas,
                view,
                veh,
                -1.5,
                0.0,
                0.45,
                0.42,
                mix(bc, [0.0, 0.0, 0.0, 1.0], 0.18),
            );
            // window strips
            local_box(canvas, view, veh, -0.8, 1.065, 4.75, 0.10, glass);
            local_box(canvas, view, veh, -0.8, -1.065, 4.75, 0.10, glass);
            // window pillars
            for k in 0..6 {
                let x = -4.8 + k as f64 * 1.65;
                local_box(canvas, view, veh, x, 1.065, 0.06, 0.11, bc);
                local_box(canvas, view, veh, x, -1.065, 0.06, 0.11, bc);
            }
            // windshield / rear window / doors
            local_box(canvas, view, veh, 5.84, 0.0, 0.14, 1.03, glass);
            local_box(canvas, view, veh, -5.84, 0.0, 0.12, 0.96, glass);
            local_box(
                canvas,
                view,
                veh,
                4.55,
                -1.17,
                0.42,
                0.07,
                mix(glass, [0.0, 0.0, 0.0, 1.0], 0.25),
            );
            local_box(
                canvas,
                view,
                veh,
                -0.8,
                -1.17,
                0.42,
                0.07,
                mix(glass, [0.0, 0.0, 0.0, 1.0], 0.25),
            );
            // destination sign
            local_box(
                canvas,
                view,
                veh,
                5.55,
                0.0,
                0.14,
                0.55,
                [1.0, 0.85, 0.35, 1.0],
            );
            // lights
            local_box(
                canvas,
                view,
                veh,
                5.99,
                0.82,
                0.04,
                0.18,
                [1.0, 0.94, 0.60, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                5.99,
                -0.82,
                0.04,
                0.18,
                [1.0, 0.94, 0.60, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -5.99,
                0.85,
                0.04,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -5.99,
                -0.85,
                0.04,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
        }
        VehicleKind::Truck => {
            // chassis
            local_box(canvas, view, veh, 0.2, 0.0, 4.55, 0.62, dark);
            // cargo box
            local_round_box(canvas, view, veh, -1.45, 0.0, 3.05, 1.25, 0.16, ac);
            local_round_box_outline(
                canvas, view, veh, -1.45, 0.0, 3.05, 1.25, 0.16, 2.0, outline,
            );
            // roof ribs
            for k in 0..7 {
                let x = -4.1 + k as f64 * 0.9;
                local_box(
                    canvas,
                    view,
                    veh,
                    x,
                    0.0,
                    0.035,
                    1.12,
                    [0.0, 0.0, 0.0, 0.22],
                );
            }
            local_box(
                canvas,
                view,
                veh,
                -4.52,
                0.0,
                0.05,
                1.22,
                [0.15, 0.17, 0.20, 1.0],
            );
            // cab
            local_round_box(canvas, view, veh, 3.55, 0.0, 1.15, 1.24, 0.28, bc);
            local_round_box_outline(canvas, view, veh, 3.55, 0.0, 1.15, 1.24, 0.28, 2.0, outline);
            local_round_box(
                canvas,
                view,
                veh,
                3.45,
                0.0,
                0.65,
                1.05,
                0.18,
                mix(bc, [1.0, 1.0, 1.0, 1.0], 0.16),
            );
            local_round_box_outline(
                canvas,
                view,
                veh,
                3.45,
                0.0,
                0.65,
                1.05,
                0.18,
                1.0,
                [0.0, 0.0, 0.0, 0.35],
            );
            local_box(canvas, view, veh, 4.64, 0.0, 0.16, 1.05, glass);
            local_box(canvas, view, veh, 2.44, 0.0, 0.08, 1.05, glass);
            // exhaust stacks
            local_box(
                canvas,
                view,
                veh,
                2.35,
                1.17,
                0.07,
                0.07,
                [0.20, 0.21, 0.24, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                2.35,
                -1.17,
                0.07,
                0.07,
                [0.20, 0.21, 0.24, 1.0],
            );
            // bumper + lights
            local_box(
                canvas,
                view,
                veh,
                4.78,
                0.0,
                0.06,
                1.20,
                [0.18, 0.20, 0.24, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                4.73,
                0.85,
                0.05,
                0.18,
                [1.0, 0.94, 0.60, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                4.73,
                -0.85,
                0.05,
                0.18,
                [1.0, 0.94, 0.60, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -4.56,
                0.95,
                0.05,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -4.56,
                -0.95,
                0.05,
                0.18,
                [1.0, 0.15, 0.12, 1.0],
            );
        }
        VehicleKind::Semi => {
            // 6x4 tractor unit: frame rails, cab + sleeper, fifth wheel plate
            local_box(canvas, view, veh, -0.45, 0.0, 2.60, 0.44, dark);
            // fuel tanks / side boxes
            local_box(
                canvas,
                view,
                veh,
                -0.35,
                1.15,
                0.72,
                0.22,
                [0.52, 0.56, 0.61, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -0.35,
                -1.15,
                0.72,
                0.22,
                [0.52, 0.56, 0.61, 1.0],
            );
            // exhaust stacks behind the cab
            local_box(
                canvas,
                view,
                veh,
                1.18,
                1.17,
                0.065,
                0.065,
                [0.20, 0.21, 0.24, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                1.18,
                -1.17,
                0.065,
                0.065,
                [0.20, 0.21, 0.24, 1.0],
            );
            // sleeper
            local_round_box(
                canvas,
                view,
                veh,
                1.48,
                0.0,
                0.38,
                1.20,
                0.16,
                mix(bc, [0.0, 0.0, 0.0, 1.0], 0.14),
            );
            local_round_box_outline(canvas, view, veh, 1.48, 0.0, 0.38, 1.20, 0.16, 1.6, outline);
            // cab
            local_round_box(canvas, view, veh, 2.22, 0.0, 0.86, 1.22, 0.30, bc);
            local_round_box_outline(canvas, view, veh, 2.22, 0.0, 0.86, 1.22, 0.30, 2.0, outline);
            // roof
            local_round_box(
                canvas,
                view,
                veh,
                2.22,
                0.0,
                0.60,
                1.04,
                0.18,
                mix(bc, [1.0, 1.0, 1.0, 1.0], 0.18),
            );
            local_round_box_outline(
                canvas,
                view,
                veh,
                2.22,
                0.0,
                0.60,
                1.04,
                0.18,
                1.0,
                [0.0, 0.0, 0.0, 0.35],
            );
            // windshield + side windows
            local_box(canvas, view, veh, 3.01, 0.0, 0.10, 1.05, glass);
            local_box(canvas, view, veh, 2.25, 1.125, 0.52, 0.07, glass);
            local_box(canvas, view, veh, 2.25, -1.125, 0.52, 0.07, glass);
            // mirrors
            local_box(canvas, view, veh, 2.92, 1.28, 0.06, 0.08, dark);
            local_box(canvas, view, veh, 2.92, -1.28, 0.06, 0.08, dark);
            // grille, bumper, headlights
            local_box(
                canvas,
                view,
                veh,
                3.06,
                0.0,
                0.05,
                0.68,
                [0.14, 0.16, 0.19, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                3.16,
                0.0,
                0.06,
                1.18,
                [0.18, 0.20, 0.24, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                3.19,
                0.86,
                0.04,
                0.16,
                [1.0, 0.94, 0.60, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                3.19,
                -0.86,
                0.04,
                0.16,
                [1.0, 0.94, 0.60, 1.0],
            );
            // rear chassis lights
            local_box(
                canvas,
                view,
                veh,
                -3.10,
                0.82,
                0.04,
                0.15,
                [1.0, 0.15, 0.12, 1.0],
            );
            local_box(
                canvas,
                view,
                veh,
                -3.10,
                -0.82,
                0.04,
                0.15,
                [1.0, 0.15, 0.12, 1.0],
            );
            // fifth-wheel plate
            let jp = view.ws(local_pt(veh, SEMI_JOINT_X, 0.0));
            let jr = (0.62 * view.scale as f64).max(4.0) as f32;
            canvas.circle(jp.0, jp.1, jr, [0.16, 0.18, 0.22, 1.0], 14);
            canvas.circle_outline(jp.0, jp.1, jr, 1.4, [0.64, 0.68, 0.78, 0.9], 16);
            canvas.circle(jp.0, jp.1, jr * 0.34, [0.64, 0.68, 0.78, 0.95], 10);
        }
    }

    // wheels + hubs (tractor; the trailer draws its own in draw_trailer)
    draw_wheels(canvas, view, veh.x, veh.y, veh.theta, &veh.wheels, ui);
}

fn force_px_per_n(veh: &Vehicle, view: &View) -> f64 {
    let mut total = 0.0;
    let mut count = 0usize;
    for w in &veh.wheels {
        total += w.spec.static_load;
        count += 1;
    }
    if let Some(tr) = &veh.trailer {
        for w in &tr.wheels {
            total += w.spec.static_load;
            count += 1;
        }
    }
    let avg = if count > 0 {
        total / count as f64
    } else {
        veh.spec.mass * GRAVITY / veh.wheels.len().max(1) as f64
    };
    // One average static wheel load is drawn as a 1.9 m world-space arrow,
    // so force vectors shrink naturally with the camera zoom (and fit view).
    1.9 * view.scale as f64 / avg.max(1.0)
}

const ARROW_OUTLINE: Color = [0.020, 0.025, 0.035, 0.78];

fn arrow_outlined(
    canvas: &mut Canvas,
    from: (f32, f32),
    to: (f32, f32),
    shaft: f32,
    head_w: f32,
    head_len: f32,
    col: Color,
) {
    canvas.arrow(
        from,
        to,
        shaft + 2.2,
        head_w + 2.6,
        head_len + 1.0,
        ARROW_OUTLINE,
    );
    canvas.arrow(from, to, shaft, head_w, head_len, col);
}

#[allow(clippy::too_many_arguments)]
fn arc_arrow_outlined(
    canvas: &mut Canvas,
    cx: f32,
    cy: f32,
    r: f32,
    a0: f32,
    a1: f32,
    width: f32,
    col: Color,
    segments: usize,
) {
    canvas.arc_arrow(cx, cy, r, a0, a1, width + 2.0, ARROW_OUTLINE, segments);
    canvas.arc_arrow(cx, cy, r, a0, a1, width, col, segments);
}

fn draw_torque_arcs(canvas: &mut Canvas, view: &View, wheels: &[WheelState]) {
    let unit = (view.scale as f32 / 20.0).clamp(0.55, 1.25);
    for w in wheels {
        let hub = view.ws(w.world_pos);
        let r_px = (w.spec.radius * view.scale as f64) as f32 * 1.35 + 2.5 * unit;
        let max_drive = w.spec.max_drive_torque.max(1.0);
        let max_brake = (w.spec.max_brake_torque + w.spec.handbrake_torque).max(1.0);
        let drive = w.drive_torque;
        if w.spec.driven && drive.abs() > max_drive * 0.02 {
            let span = 0.9 + 2.0 * (drive.abs() / max_drive).clamp(0.0, 1.0) as f32;
            let (a0, a1) = if drive >= 0.0 {
                (-2.6, -2.6 + span)
            } else {
                (-0.54, -0.54 - span)
            };
            arc_arrow_outlined(canvas, hub.0, hub.1, r_px, a0, a1, 2.3 * unit, C_TORQUE, 14);
        }
        let brake_torque = w.brake_torque.min(max_brake);
        if brake_torque > max_brake * 0.02 && w.omega.abs() > 0.2 {
            let span = 0.7 + 1.7 * (brake_torque / max_brake).clamp(0.0, 1.0) as f32;
            let dir = if w.omega > 0.0 { -1.0 } else { 1.0 };
            let a0 = if dir > 0.0 { 0.35 } else { 2.79 };
            arc_arrow_outlined(
                canvas,
                hub.0,
                hub.1,
                r_px + 3.0 * unit,
                a0,
                a0 + dir * span,
                2.0 * unit,
                [1.0, 0.35, 0.32, 0.95],
                14,
            );
        }
    }
}

fn draw_wheel_force_arrows(
    canvas: &mut Canvas,
    view: &View,
    theta: f64,
    wheels: &[WheelState],
    px_per_n: f64,
) {
    let unit = (view.scale as f32 / 20.0).clamp(0.55, 1.25);
    let shaft = 3.1 * unit;
    let head_w = 8.5 * unit;
    let head_len = 8.0 * unit;
    let min_len = 3.0 * unit;
    let accel_px = ACCEL_M_PER_MS2 * view.scale as f64;
    let heading = V2::new(theta.cos(), theta.sin());
    let left = V2::new(-theta.sin(), theta.cos());
    for w in wheels {
        let hub = view.ws(w.world_pos);

        // longitudinal tyre force (orange)
        let f_long_world = heading.mul(w.fx_body);
        let tip = (
            hub.0 + (f_long_world.x * px_per_n) as f32,
            hub.1 - (f_long_world.y * px_per_n) as f32,
        );
        if (tip.0 - hub.0).hypot(tip.1 - hub.1) > min_len {
            arrow_outlined(canvas, hub, tip, shaft, head_w, head_len, C_FX);
        }
        // lateral tyre force (cyan)
        let f_lat_world = left.mul(w.fy_body);
        let tip = (
            hub.0 + (f_lat_world.x * px_per_n) as f32,
            hub.1 - (f_lat_world.y * px_per_n) as f32,
        );
        if (tip.0 - hub.0).hypot(tip.1 - hub.1) > min_len {
            arrow_outlined(canvas, hub, tip, shaft, head_w, head_len, C_FY);
        }

        // lateral acceleration at the wheel (red), drawn slightly ahead of hub
        let a_lat_vec = left.mul(w.a_lat);
        let origin = (
            hub.0 + (heading.x * 0.55 * view.scale as f64) as f32,
            hub.1 - (heading.y * 0.55 * view.scale as f64) as f32,
        );
        let tip = (
            origin.0 + (a_lat_vec.x * accel_px) as f32,
            origin.1 - (a_lat_vec.y * accel_px) as f32,
        );
        if (tip.0 - origin.0).hypot(tip.1 - origin.1) > min_len * 0.75 {
            arrow_outlined(
                canvas,
                origin,
                tip,
                2.5 * unit,
                7.5 * unit,
                6.5 * unit,
                C_ALAT,
            );
        }
    }
}

fn draw_forces(canvas: &mut Canvas, view: &View, veh: &Vehicle) {
    let px_per_n = force_px_per_n(veh, view);
    draw_torque_arcs(canvas, view, &veh.wheels);
    if let Some(tr) = &veh.trailer {
        draw_torque_arcs(canvas, view, &tr.wheels);
    }
    draw_wheel_force_arrows(canvas, view, veh.theta, &veh.wheels, px_per_n);
    if let Some(tr) = &veh.trailer {
        draw_wheel_force_arrows(canvas, view, tr.theta, &tr.wheels, px_per_n);
    }
}

fn draw_cg_vectors(canvas: &mut Canvas, view: &View, veh: &Vehicle, ui: &UiState) {
    let unit = (view.scale as f32 / 20.0).clamp(0.55, 1.25);
    let vel_px = 0.20 * view.scale as f64;
    let accel_px = ACCEL_M_PER_MS2 * view.scale as f64;
    let cg = view.ws(V2::new(veh.x, veh.y));
    // heading tick
    let hd = veh.heading_dir();
    let hd_s = (hd.x as f32, -hd.y as f32);
    canvas.line(
        cg,
        (cg.0 + hd_s.0 * 16.0 * unit, cg.1 + hd_s.1 * 16.0 * unit),
        1.5 * unit,
        [1.0, 1.0, 1.0, 0.35],
    );
    canvas.circle(cg.0, cg.1, 3.0 * unit, [1.0, 1.0, 1.0, 0.9], 8);

    if ui.show_forces {
        // velocity (white), world-scaled like the force vectors
        let vel = veh.world_velocity();
        let vtip = (
            cg.0 + (vel.x * vel_px) as f32,
            cg.1 - (vel.y * vel_px) as f32,
        );
        if (vtip.0 - cg.0).hypot(vtip.1 - cg.1) > 3.0 * unit {
            arrow_outlined(canvas, cg, vtip, 2.6 * unit, 8.5 * unit, 7.5 * unit, C_VEL);
        }
        // lateral acceleration of the CoG (red), offset slightly behind CG
        let left = veh.left_dir();
        let a_vec = left.mul(veh.ay);
        let origin = (cg.0 - hd_s.0 * 10.0 * unit, cg.1 - hd_s.1 * 10.0 * unit);
        let atip = (
            origin.0 + (a_vec.x * accel_px) as f32,
            origin.1 - (a_vec.y * accel_px) as f32,
        );
        if (atip.0 - origin.0).hypot(atip.1 - origin.1) > 3.0 * unit * 0.8 {
            arrow_outlined(
                canvas,
                origin,
                atip,
                2.9 * unit,
                8.5 * unit,
                7.5 * unit,
                C_ALAT,
            );
        }
        // longitudinal acceleration at CoG (lime green)
        let along_tip = (
            cg.0 + (hd.x * veh.ax * accel_px) as f32,
            cg.1 - (hd.y * veh.ax * accel_px) as f32,
        );
        if (along_tip.0 - cg.0).hypot(along_tip.1 - cg.1) > 3.0 * unit * 0.8 {
            arrow_outlined(
                canvas,
                cg,
                along_tip,
                2.8 * unit,
                8.5 * unit,
                7.5 * unit,
                C_ALONG,
            );
        }
    }

    if let Some(tr) = &veh.trailer {
        // trailer CoG marker and velocity / lateral acceleration
        let tcg = view.ws(V2::new(tr.x, tr.y));
        let thd = tr.heading_dir();
        let thd_s = (thd.x as f32, -thd.y as f32);
        canvas.line(
            tcg,
            (tcg.0 + thd_s.0 * 14.0 * unit, tcg.1 + thd_s.1 * 14.0 * unit),
            1.3 * unit,
            [1.0, 1.0, 1.0, 0.30],
        );
        canvas.circle(tcg.0, tcg.1, 2.4 * unit, [0.85, 0.90, 1.0, 0.8], 8);
        if ui.show_forces {
            let tvel = tr.world_velocity();
            let tvtip = (
                tcg.0 + (tvel.x * vel_px) as f32,
                tcg.1 - (tvel.y * vel_px) as f32,
            );
            if (tvtip.0 - tcg.0).hypot(tvtip.1 - tcg.1) > 3.0 * unit {
                arrow_outlined(
                    canvas,
                    tcg,
                    tvtip,
                    2.1 * unit,
                    7.5 * unit,
                    6.5 * unit,
                    [0.96, 0.97, 1.0, 0.62],
                );
            }
            let tleft = tr.left_dir();
            let ta = tleft.mul(tr.ay);
            let torigin = (tcg.0 - thd_s.0 * 9.0 * unit, tcg.1 - thd_s.1 * 9.0 * unit);
            let tatip = (
                torigin.0 + (ta.x * accel_px) as f32,
                torigin.1 - (ta.y * accel_px) as f32,
            );
            if (tatip.0 - torigin.0).hypot(tatip.1 - torigin.1) > 3.0 * unit * 0.8 {
                arrow_outlined(
                    canvas,
                    torigin,
                    tatip,
                    2.1 * unit,
                    7.5 * unit,
                    6.5 * unit,
                    [1.0, 0.25, 0.30, 0.75],
                );
            }
            // trailer longitudinal acceleration
            let talong_tip = (
                tcg.0 + (thd.x * tr.ax * accel_px) as f32,
                tcg.1 - (thd.y * tr.ax * accel_px) as f32,
            );
            if (talong_tip.0 - tcg.0).hypot(talong_tip.1 - tcg.1) > 3.0 * unit * 0.8 {
                arrow_outlined(
                    canvas,
                    tcg,
                    talong_tip,
                    2.1 * unit,
                    7.5 * unit,
                    6.5 * unit,
                    [0.72, 1.0, 0.35, 0.75],
                );
            }
        }

        // Fifth-wheel joint: marker, heading rays, articulation arc, joint force
        let scale = view.scale as f64;
        let jp = view.ws(veh.body_to_world(V2::new(SEMI_JOINT_X, 0.0)));
        let h1 = veh.heading_dir();
        let h2 = tr.heading_dir();
        let ray = 2.8 * scale;
        canvas.line(
            jp,
            (
                jp.0 + h1.x as f32 * ray as f32,
                jp.1 - h1.y as f32 * ray as f32,
            ),
            1.4 * unit,
            [0.55, 0.75, 1.0, 0.32],
        );
        canvas.line(
            jp,
            (
                jp.0 + h2.x as f32 * ray as f32,
                jp.1 - h2.y as f32 * ray as f32,
            ),
            1.4 * unit,
            [1.0, 0.72, 0.45, 0.32],
        );
        let a1 = -(veh.theta as f32);
        let a2 = -(tr.theta as f32);
        let mut d = a2 - a1;
        while d > std::f32::consts::PI {
            d -= std::f32::consts::TAU;
        }
        while d < -std::f32::consts::PI {
            d += std::f32::consts::TAU;
        }
        let arc_r = 2.4 * scale as f32;
        if d.abs() > 0.02 {
            arc_arrow_outlined(
                canvas,
                jp.0,
                jp.1,
                arc_r,
                a1,
                a1 + d,
                2.8 * unit,
                C_JOINT,
                24,
            );
        }
        let marker_r = (0.37 * scale).max(3.0) as f32;
        canvas.circle(jp.0, jp.1, marker_r, [0.15, 0.16, 0.20, 1.0], 12);
        canvas.circle_outline(jp.0, jp.1, marker_r, 1.8 * unit, C_JOINT, 12);
        if ui.show_forces {
            // 100 kN of joint force is drawn as a 3.5 m world-space arrow.
            let f_scale = 3.5 * scale / 100_000.0;
            let fj = tr.joint_force;
            let tip = (
                jp.0 + (fj.x * f_scale) as f32,
                jp.1 - (fj.y * f_scale) as f32,
            );
            if (tip.0 - jp.0).hypot(tip.1 - jp.1) > 3.0 * unit {
                arrow_outlined(canvas, jp, tip, 3.0 * unit, 9.0 * unit, 8.0 * unit, C_JOINT);
            }
            if view.scale >= 10.5 {
                let label = format!("JOINT {:.0} KN", fj.len() / 1000.0);
                let sc = 0.92;
                let tw = canvas.text_width(sc, &label);
                let lx = jp.0 + 9.0;
                let ly = jp.1 + 8.0;
                canvas.round_rect(
                    lx - 3.0,
                    ly - 2.0,
                    tw + 6.0,
                    7.0 * sc + 3.0,
                    2.0,
                    [0.03, 0.04, 0.06, 0.72],
                );
                canvas.text(lx, ly, sc, C_JOINT, &label);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HUD panels
// ---------------------------------------------------------------------------

fn fmt_time(t: f64) -> String {
    let mins = (t / 60.0).floor() as i64;
    let secs = t - mins as f64 * 60.0;
    format!("{}:{:04.1}", mins, secs)
}

fn chart_frame(
    canvas: &mut Canvas,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: &str,
    legend: &[(&str, Color)],
) -> (f32, f32, f32, f32) {
    canvas.round_rect(x, y, w, h, 5.0, [0.045, 0.055, 0.075, 0.96]);
    canvas.round_rect_outline(x, y, w, h, 5.0, 1.0, [0.24, 0.30, 0.40, 0.75]);
    canvas.text(x + 7.0, y + 5.0, 0.92, C_DIM, title);
    let lsc = 0.80;
    let mut total = 0.0_f32;
    for (name, _) in legend {
        total += 9.0 + canvas.text_width(lsc, name) + 7.0;
    }
    let mut lx = x + w - 7.0 - (total - 7.0);
    let ly = y + 5.5;
    for (name, col) in legend {
        canvas.line((lx, ly + 3.0), (lx + 6.5, ly + 3.0), 2.2, *col);
        canvas.text(lx + 9.0, ly, lsc, C_FAINT, name);
        lx += 9.0 + canvas.text_width(lsc, name) + 7.0;
    }
    let px = x + 8.0;
    let py = y + 17.0;
    let pw = (w - 16.0).max(10.0);
    let ph = (h - 25.0).max(8.0);
    canvas.rect(px, py, pw, ph, [0.025, 0.032, 0.048, 0.90]);
    for k in 0..=4 {
        let yy = py + ph * k as f32 / 4.0;
        let alpha = if k == 2 { 0.22 } else { 0.10 };
        canvas.line((px, yy), (px + pw, yy), 1.0, [0.55, 0.65, 0.82, alpha]);
    }
    for k in 1..4 {
        let xx = px + pw * k as f32 / 4.0;
        canvas.line((xx, py), (xx, py + ph), 1.0, [0.45, 0.55, 0.72, 0.07]);
    }
    canvas.rect_outline(
        px - 1.0,
        py - 1.0,
        pw + 2.0,
        ph + 2.0,
        1.0,
        [0.28, 0.34, 0.45, 0.55],
    );
    (px, py, pw, ph)
}

fn draw_history_chart(canvas: &mut Canvas, x: f32, y: f32, w: f32, h: f32, veh: &Vehicle) {
    let n = veh.history.len();
    let title = if n > 1 {
        format!("TELEMETRY {:.1}S", (n - 1) as f32 * 0.05)
    } else {
        "TELEMETRY".to_string()
    };
    let (px, py, pw, ph) = chart_frame(
        canvas,
        x,
        y,
        w,
        h,
        &title,
        &[("V", C_VEL), ("STEER", C_TORQUE), ("A_LAT", C_ALAT)],
    );
    if n == 0 {
        return;
    }
    let mut vmax = 2.0_f32;
    let mut amax = 1.0_f32;
    for s in &veh.history {
        vmax = vmax.max(s.speed);
        amax = amax.max(s.ay.abs());
    }
    let vmax = (vmax * 1.15).max(2.0);
    let amax = (amax * 1.15).max(1.0);
    let slimit = veh.spec.max_steer.max(0.05) as f32;
    let mid = py + ph * 0.5;
    if n == 1 {
        let s = &veh.history[0];
        let v = py + ph * (1.0 - (s.speed / vmax).clamp(0.0, 1.0));
        canvas.line((px, v), (px + pw, v), 1.5, [0.96, 0.97, 1.0, 0.85]);
        let st = mid - (s.steer / slimit).clamp(-1.0, 1.0) * ph * 0.42;
        canvas.line((px, st), (px + pw, st), 1.5, [1.0, 0.86, 0.22, 0.88]);
        let ay = mid - (s.ay / amax).clamp(-1.0, 1.0) * ph * 0.42;
        canvas.line((px, ay), (px + pw, ay), 1.5, [1.0, 0.25, 0.30, 0.90]);
        return;
    }
    let x_at = |i: usize| px + pw * i as f32 / (n - 1) as f32;
    for i in 0..n - 1 {
        let a = &veh.history[i];
        let b = &veh.history[i + 1];
        let x0 = x_at(i);
        let x1 = x_at(i + 1);
        let v0 = py + ph * (1.0 - (a.speed / vmax).clamp(0.0, 1.0));
        let v1 = py + ph * (1.0 - (b.speed / vmax).clamp(0.0, 1.0));
        canvas.line((x0, v0), (x1, v1), 1.5, [0.96, 0.97, 1.0, 0.85]);
        let s0 = mid - (a.steer / slimit).clamp(-1.0, 1.0) * ph * 0.42;
        let s1 = mid - (b.steer / slimit).clamp(-1.0, 1.0) * ph * 0.42;
        canvas.line((x0, s0), (x1, s1), 1.5, [1.0, 0.86, 0.22, 0.88]);
        let a0 = mid - (a.ay / amax).clamp(-1.0, 1.0) * ph * 0.42;
        let a1 = mid - (b.ay / amax).clamp(-1.0, 1.0) * ph * 0.42;
        canvas.line((x0, a0), (x1, a1), 1.5, [1.0, 0.25, 0.30, 0.90]);
    }
}

fn draw_load_grip_chart(canvas: &mut Canvas, x: f32, y: f32, w: f32, h: f32, veh: &Vehicle) {
    let n = veh.history.len();
    let (px, py, pw, ph) = chart_frame(
        canvas,
        x,
        y,
        w,
        h,
        "LOAD TRANSFER & GRIP",
        &[("NMAX", C_FY), ("NMIN", C_RED), ("GRIP", C_TORQUE)],
    );
    if n == 0 {
        return;
    }
    if n == 1 {
        let s = &veh.history[0];
        let mx = py + ph * (1.0 - (s.load_max / 2.0).clamp(0.0, 1.0));
        canvas.line((px, mx), (px + pw, mx), 1.5, [0.22, 0.82, 1.0, 0.90]);
        let mn = py + ph * (1.0 - (s.load_min / 2.0).clamp(0.0, 1.0));
        canvas.line((px, mn), (px + pw, mn), 1.5, [1.0, 0.30, 0.30, 0.90]);
        let g = py + ph * (1.0 - s.grip_max.clamp(0.0, 1.0));
        canvas.line((px, g), (px + pw, g), 1.5, [1.0, 0.86, 0.22, 0.85]);
        return;
    }
    let x_at = |i: usize| px + pw * i as f32 / (n - 1) as f32;
    for i in 0..n - 1 {
        let a = &veh.history[i];
        let b = &veh.history[i + 1];
        let x0 = x_at(i);
        let x1 = x_at(i + 1);
        let mx0 = py + ph * (1.0 - (a.load_max / 2.0).clamp(0.0, 1.0));
        let mx1 = py + ph * (1.0 - (b.load_max / 2.0).clamp(0.0, 1.0));
        canvas.line((x0, mx0), (x1, mx1), 1.5, [0.22, 0.82, 1.0, 0.90]);
        let mn0 = py + ph * (1.0 - (a.load_min / 2.0).clamp(0.0, 1.0));
        let mn1 = py + ph * (1.0 - (b.load_min / 2.0).clamp(0.0, 1.0));
        canvas.line((x0, mn0), (x1, mn1), 1.5, [1.0, 0.30, 0.30, 0.90]);
        let g0 = py + ph * (1.0 - a.grip_max.clamp(0.0, 1.0));
        let g1 = py + ph * (1.0 - b.grip_max.clamp(0.0, 1.0));
        canvas.line((x0, g0), (x1, g1), 1.5, [1.0, 0.86, 0.22, 0.85]);
    }
}

fn draw_left_panel(
    canvas: &mut Canvas,
    veh: &Vehicle,
    course: &Course,
    progress: &Progress,
    _ui: &UiState,
    _view: &View,
) {
    let x = MARGIN;
    let y = MARGIN;
    let w = LEFT_W;
    let h = (canvas.h - 2.0 * MARGIN).max(300.0);
    canvas.panel(x, y, w, h, C_PANEL, C_PANEL_BORDER, 8.0);

    let px = x + 14.0;
    let inner_w = w - 28.0;
    let bottom = y + h - 8.0;
    let mut cy = y + 13.0;
    canvas.text(px, cy, 2.5, C_TEXT, "MATHCAR");
    cy += 20.0;
    text_fit(
        canvas,
        px,
        cy,
        1.02,
        0.85,
        C_DIM,
        "VULKAN / STEWART CALCULUS LAB",
        inner_w,
    );
    cy += 15.0;
    canvas.line((px, cy), (px + inner_w, cy), 1.0, [0.45, 0.52, 0.65, 0.35]);
    cy += 8.0;

    // vehicle badge
    let bc = [
        veh.spec.body_color[0],
        veh.spec.body_color[1],
        veh.spec.body_color[2],
        1.0,
    ];
    canvas.round_rect(px, cy + 2.0, 8.0, 12.0, 2.0, bc);
    text_fit(
        canvas,
        px + 15.0,
        cy,
        1.85,
        1.15,
        C_TEXT,
        veh.spec.name,
        inner_w - 15.0,
    );
    cy += 22.0;

    // speed
    let speed_txt = format!("{:03.0}", veh.speed_kmh().round().clamp(0.0, 999.0));
    canvas.text(px, cy, 3.7, C_TEXT, &speed_txt);
    let sw = canvas.text_width(3.7, &speed_txt);
    canvas.text(px + sw + 8.0, cy + 8.0, 1.25, C_DIM, "KM/H");
    cy += 31.0;

    let mut lines: Vec<(String, Color)> = vec![
        (format!("SPEED {:.1} M/S", veh.speed()), C_DIM),
        (
            format!("A_LAT {:>+6.2} M/S2  ({:.2} G)", veh.ay, veh.ay / GRAVITY),
            C_TEXT,
        ),
        (format!("A_LONG {:>+6.2} M/S2", veh.ax), C_DIM),
        (
            format!("YAW RATE {:>+6.1} DEG/S", veh.yaw_rate.to_degrees()),
            C_DIM,
        ),
        (
            format!("STEER ANGLE {:>+5.1} DEG", veh.steer.to_degrees()),
            C_DIM,
        ),
        (
            format!(
                "HEAVE {:>+4.0} MM  PITCH {:>+4.1} DEG",
                veh.z * 1000.0,
                veh.pitch.to_degrees()
            ),
            C_DIM,
        ),
        (
            format!("ROLL {:>+4.1} DEG  (LEFT UP +)", veh.roll.to_degrees()),
            C_DIM,
        ),
        (
            format!(
                "CP {}/{}  LAP {}  TIME {}",
                progress.next_cp + 1,
                course.checkpoints.len(),
                progress.laps + 1,
                fmt_time(progress.lap_time)
            ),
            C_GREEN,
        ),
        (
            format!(
                "BEST {}  COLLISIONS {}",
                progress
                    .best_lap
                    .map(fmt_time)
                    .unwrap_or_else(|| "--:--".to_string()),
                veh.collisions
            ),
            C_DIM,
        ),
    ];
    if let Some(tr) = &veh.trailer {
        lines.push((
            format!(
                "ARTIC {:>+5.1} DEG  JOINT {:>4.1} KN",
                tr.articulation.to_degrees(),
                tr.joint_force.len() / 1000.0
            ),
            C_JOINT,
        ));
    }
    for (l, col) in &lines {
        if cy + 10.0 > bottom {
            break;
        }
        text_fit(canvas, px, cy, 1.14, 0.84, *col, l, inner_w);
        cy += 11.6;
    }

    // ---- minimap -----------------------------------------------------------
    cy += 5.0;
    let map_w = inner_w;
    let map_h = (map_w * (course.half_y as f32 / course.half_x as f32)).min(160.0);
    let mx = px;
    let my = cy;
    if my + map_h + 10.0 < bottom {
        canvas.round_rect(
            mx - 4.0,
            my - 4.0,
            map_w + 8.0,
            map_h + 8.0,
            5.0,
            [0.045, 0.055, 0.075, 0.95],
        );
        canvas.round_rect_outline(
            mx - 4.0,
            my - 4.0,
            map_w + 8.0,
            map_h + 8.0,
            5.0,
            1.0,
            [0.28, 0.34, 0.44, 0.9],
        );
        let ms = (map_w / (2.0 * course.half_x as f32)).min(map_h / (2.0 * course.half_y as f32));
        let mcx = mx + map_w * 0.5;
        let mcy = my + map_h * 0.5;
        let mp = |wx: f64, wy: f64| -> (f32, f32) { (mcx + wx as f32 * ms, mcy - wy as f32 * ms) };
        let fa = mp(-course.half_x, course.half_y);
        let fb = mp(course.half_x, -course.half_y);
        canvas.rect(
            fa.0,
            fa.1,
            fb.0 - fa.0,
            fb.1 - fa.1,
            [0.12, 0.145, 0.185, 1.0],
        );
        for b in &course.boxes {
            let a = mp(b.x - b.hx, b.y + b.hy);
            let c = mp(b.x + b.hx, b.y - b.hy);
            canvas.rect(a.0, a.1, c.0 - a.0, c.1 - a.1, [0.36, 0.42, 0.54, 1.0]);
        }
        for c in &course.circles {
            let p = mp(c.x, c.y);
            canvas.circle(
                p.0,
                p.1,
                (c.r as f32 * ms).max(1.5),
                [0.88, 0.47, 0.20, 1.0],
                10,
            );
        }
        for (i, cp) in course.checkpoints.iter().enumerate() {
            let p = mp(cp.x, cp.y);
            let col = if i == progress.next_cp {
                [0.4, 1.0, 0.55, 1.0]
            } else if i < progress.next_cp {
                [0.3, 0.6, 0.4, 0.75]
            } else {
                [0.6, 0.68, 0.82, 0.7]
            };
            canvas.circle_outline(p.0, p.1, (cp.r as f32 * ms).max(2.0), 1.3, col, 14);
        }
        // trailer body line on the minimap
        if let Some(tr) = &veh.trailer {
            let front = tr.body_to_world(V2::new(5.0, 0.0));
            let rear = tr.body_to_world(V2::new(-8.0, 0.0));
            let fp = mp(front.x, front.y);
            let rp = mp(rear.x, rear.y);
            canvas.line(fp, rp, 4.0, [0.85, 0.88, 0.94, 0.95]);
            let tp = mp(tr.x, tr.y);
            let thd = tr.heading_dir();
            canvas.line(
                tp,
                (tp.0 + thd.x as f32 * 6.0, tp.1 - thd.y as f32 * 6.0),
                1.5,
                [1.0, 1.0, 1.0, 0.8],
            );
            canvas.circle(tp.0, tp.1, 2.2, [1.0, 0.62, 0.25, 1.0], 8);
        }
        // vehicle dot + heading
        let vp = mp(veh.x, veh.y);
        let hd = veh.heading_dir();
        let hp = (vp.0 + hd.x as f32 * 7.0, vp.1 - hd.y as f32 * 7.0);
        canvas.line(vp, hp, 2.0 * (ms / 8.0).clamp(0.9, 1.6), C_TEXT);
        canvas.circle(vp.0, vp.1, 3.2, [1.0, 0.85, 0.25, 1.0], 10);
        cy = my + map_h + 12.0;
    }

    // ---- telemetry strip chart --------------------------------------------
    let chart_h = 88.0;
    if cy + chart_h + 20.0 < bottom {
        draw_history_chart(canvas, px, cy, inner_w, chart_h, veh);
        cy += chart_h + 10.0;
    }

    // ---- legend ------------------------------------------------------------
    text_fit(canvas, px, cy, 1.22, 0.9, C_DIM, "FORCE OVERLAY", inner_w);
    cy += 13.0;
    let mut legend: Vec<(&str, Color)> = vec![
        ("FX  LONGITUDINAL TYRE FORCE", C_FX),
        ("FY  LATERAL TYRE FORCE", C_FY),
        ("ALAT  LATERAL ACCEL (WHEEL)", C_ALAT),
        ("ALONG LONGITUDINAL ACCEL (CG)", C_ALONG),
        ("TQ  DRIVE / BRAKE TORQUE ARC", C_TORQUE),
        ("SPR  SPRING FORCE (PANEL)", C_SPRING),
        ("DAMP DAMPER FORCE (PANEL)", C_DAMPER),
    ];
    if veh.trailer.is_some() {
        legend.push(("JOINT FIFTH-WHEEL FORCE + ARTIC", C_JOINT));
    }
    for (label, col) in legend {
        if cy + 10.0 > bottom {
            break;
        }
        canvas.arrow((px, cy + 4.0), (px + 20.0, cy + 4.0), 2.2, 5.2, 4.8, col);
        text_fit(
            canvas,
            px + 24.0,
            cy,
            1.08,
            0.82,
            C_DIM,
            label,
            inner_w - 24.0,
        );
        cy += 11.5;
    }
    let scale_note = if veh.trailer.is_some() {
        "SCALE: 1 STATIC LOAD = 1.9 M, JOINT 100KN = 3.5 M"
    } else {
        "SCALE: 1 STATIC WHEEL LOAD = 1.9 M"
    };
    if cy + 12.0 <= bottom {
        text_fit(
            canvas,
            px,
            cy + 1.0,
            0.96,
            0.75,
            C_FAINT,
            scale_note,
            inner_w,
        );
        cy += 16.0;
    }

    // ---- controls ----------------------------------------------------------
    if cy + 14.0 <= bottom {
        text_fit(canvas, px, cy, 1.22, 0.9, C_DIM, "CONTROLS", inner_w);
        cy += 13.0;
        let controls = [
            "ARROWS  THROTTLE / BRAKE / STEER",
            "SPACE   HANDBRAKE (REAR LOCK)",
            "1 2 3 4 V CAR / BUS / TRUCK / SEMI",
            "R RESET   F FIT VIEW   +/- ZOOM",
            "T TRAIL   L FORCES   P PAUSE",
            "ESC QUIT  (DOWN = BRAKE THEN REVERSE)",
        ];
        for c in controls {
            if cy + 10.0 > bottom {
                break;
            }
            text_fit(canvas, px, cy, 1.02, 0.82, C_FAINT, c, inner_w);
            cy += 11.0;
        }
        cy += 8.0;
    }
    if cy + 45.0 < bottom {
        canvas.line((px, cy), (px + inner_w, cy), 1.0, [0.45, 0.52, 0.65, 0.30]);
        cy += 8.0;
        text_fit(
            canvas,
            px,
            cy,
            1.14,
            0.88,
            C_DIM,
            "GOAL & READING THE OVERLAY",
            inner_w,
        );
        cy += 12.5;
        for line in [
            "GOAL: DRIVE THROUGH GATES 1..8 IN ORDER.",
            "OUTER WHEELS GAIN LOAD IN A TURN (ROLL).",
            "DAMPERS SPIKE AT TURN-IN AND BRAKING (PITCH).",
            "SEE MATH.MD FOR DERIVATIONS AND CHAPTER REFS.",
        ] {
            if cy + 9.0 > bottom {
                break;
            }
            text_fit(canvas, px, cy, 0.98, 0.80, C_FAINT, line, inner_w);
            cy += 10.6;
        }
    }
}

fn draw_right_panel(canvas: &mut Canvas, veh: &Vehicle, _ui: &UiState) {
    let w = RIGHT_W;
    let x = canvas.w - MARGIN - w;
    let y = MARGIN;
    let mut wheel_refs: Vec<(&WheelState, bool)> = veh.wheels.iter().map(|w| (w, false)).collect();
    if let Some(tr) = &veh.trailer {
        wheel_refs.extend(tr.wheels.iter().map(|w| (w, true)));
    }
    let compact = wheel_refs.len() > 6;
    let row_h = if compact { 48.0 } else { 56.0 };
    let h = (canvas.h - 2.0 * MARGIN).max(300.0);
    canvas.panel(x, y, w, h, C_PANEL, C_PANEL_BORDER, 8.0);

    let px = x + 14.0;
    let inner_w = w - 28.0;
    let bottom = y + h - 8.0;
    let gx = x + w - 110.0;
    let mut cy = y + 12.0;
    canvas.text(px, cy, 1.75, C_TEXT, "WHEEL TELEMETRY");
    cy += 15.0;
    text_fit(
        canvas,
        px,
        cy,
        0.98,
        0.82,
        C_DIM,
        "N / FX / FY / SUSPENSION / GRIP",
        (gx - px - 8.0).max(120.0),
    );
    cy += 14.0;
    canvas.line((px, cy), (x + w - 14.0, cy), 1.0, [0.45, 0.52, 0.65, 0.35]);
    cy += 6.0;

    for (row_idx, (wstate, is_trailer)) in wheel_refs.into_iter().enumerate() {
        if cy + row_h > bottom + 4.0 {
            break;
        }
        let ry = cy;
        if row_idx % 2 == 1 {
            canvas.round_rect(
                px - 5.0,
                ry + 1.0,
                inner_w + 10.0,
                row_h - 4.0,
                3.0,
                [0.040, 0.050, 0.072, 0.32],
            );
        }
        let y1 = ry + if compact { 14.5 } else { 17.0 };
        let y2 = ry + if compact { 25.0 } else { 28.5 };
        let y3 = ry + if compact { 35.5 } else { 40.0 };
        let s1 = if compact { 1.04 } else { 1.12 };
        let s2 = if compact { 0.94 } else { 1.0 };
        let s3 = if compact { 0.94 } else { 1.0 };
        let bar_top = ry + if compact { 8.0 } else { 10.0 };
        let neutral_top = ry + if compact { 12.0 } else { 14.0 };
        let gauge_bottom = ry + if compact { row_h - 9.0 } else { 46.0 };
        let arrow_mid = (neutral_top + gauge_bottom) * 0.5;
        canvas.line(
            (px, ry + row_h - if compact { 4.0 } else { 5.0 }),
            (x + w - 14.0, ry + row_h - if compact { 4.0 } else { 5.0 }),
            1.0,
            [0.35, 0.42, 0.54, 0.22],
        );
        // name badge
        let name_col = if wstate.spec.driven { C_FX } else { C_FY };
        let badge_h = if compact { 12.0 } else { 13.0 };
        canvas.round_rect(px, ry + 1.0, 30.0, badge_h, 2.5, with_alpha(name_col, 0.16));
        canvas.round_rect_outline(
            px,
            ry + 1.0,
            30.0,
            badge_h,
            2.5,
            1.0,
            with_alpha(name_col, 0.55),
        );
        canvas.text(
            px + 5.0,
            ry + if compact { 2.6 } else { 3.5 },
            if compact { 1.05 } else { 1.15 },
            C_TEXT,
            wstate.spec.name,
        );
        // driven / steerable tags
        let tags = if is_trailer {
            "TRAILER BRK"
        } else {
            match (wstate.spec.driven, wstate.spec.steerable) {
                (true, true) => "DRV+STR",
                (true, false) => "DRIVE",
                (false, true) => "STEER",
                (false, false) => "TRAIL",
            }
        };
        canvas.text(
            px + 38.0,
            ry + if compact { 3.0 } else { 4.0 },
            if compact { 0.88 } else { 0.95 },
            C_FAINT,
            tags,
        );
        // line 1
        let l1 = format!(
            "N {:>5.0}  FX {:>+6.0}  FY {:>+6.0}",
            wstate.normal_load, wstate.fx_body, wstate.fy_body
        );
        text_fit(canvas, px, y1, s1, 0.80, C_TEXT, &l1, gx - px - 6.0);
        // line 2
        let l2 = format!(
            "SPR {:>+6.0}  DAM {:>+6.0}  SLIP {:>+4.1} DEG",
            wstate.spring_force,
            wstate.damper_force,
            wstate.slip_angle.to_degrees()
        );
        text_fit(canvas, px, y2, s2, 0.78, C_DIM, &l2, gx - px - 6.0);
        // line 3: applied wheel torque (drive / brake) and lateral acceleration
        let l3 = format!(
            "DRV {:>+5.0}  BRK {:>+5.0}  ALAT {:>+4.1}",
            wstate.drive_torque, wstate.brake_torque, wstate.a_lat
        );
        text_fit(canvas, px, y3, s3, 0.78, C_DIM, &l3, gx - px - 6.0);
        // grip usage right-aligned in the tag row
        let f_mag = (wstate.fx * wstate.fx + wstate.fy * wstate.fy).sqrt();
        let grip_ratio = if wstate.grip_limit > 1.0 {
            (f_mag / wstate.grip_limit) as f32
        } else {
            0.0
        };
        let grip_txt = format!("GRIP {:>3.0}%", grip_ratio * 100.0);
        let grip_scale = if compact { 0.88 } else { 0.95 };
        let gw = canvas.text_width(grip_scale, &grip_txt);
        let grip_col = mix(
            [0.45, 0.85, 0.55, 1.0],
            C_RED,
            (grip_ratio * 1.25).clamp(0.0, 1.0),
        );
        canvas.text(
            x + w - 116.0 - gw - 8.0,
            ry + if compact { 3.0 } else { 4.0 },
            grip_scale,
            grip_col,
            &grip_txt,
        );

        // ---- suspension gauge on the right ----
        let gbottom = gauge_bottom;
        // subtle cell background keeps each wheel's gauge separate
        canvas.round_rect(
            gx - 4.0,
            ry + 3.0,
            72.0,
            row_h - 7.0,
            4.0,
            [0.030, 0.038, 0.055, 0.45],
        );
        // neutral reference line
        canvas.line(
            (gx, neutral_top),
            (gx + 52.0, neutral_top),
            1.0,
            [0.5, 0.58, 0.7, 0.32],
        );
        // Displacement: compression (d < 0) moves the chassis down, extension up.
        let d_px = (-wstate.d * 90.0) as f32;
        let travel = if compact { 5.0 } else { 6.5 };
        let top = (neutral_top + d_px).clamp(ry + 4.5, neutral_top + travel);
        // fixed bottom mount (wheel / unsprung side)
        canvas.round_rect(
            gx + 4.0,
            gbottom - 3.0,
            21.0,
            3.5,
            1.2,
            [0.42, 0.47, 0.56, 0.95],
        );
        // damper rod, then cylinder body over it
        canvas.line(
            (gx + 18.0, top + 3.0),
            (gx + 18.0, gbottom - 10.0),
            1.5,
            [0.62, 0.67, 0.76, 0.9],
        );
        canvas.round_rect(
            gx + 15.0,
            gbottom - 18.0,
            6.0,
            14.0,
            1.8,
            [0.33, 0.37, 0.45, 0.95],
        );
        canvas.round_rect_outline(
            gx + 15.0,
            gbottom - 18.0,
            6.0,
            14.0,
            1.8,
            0.8,
            [0.58, 0.64, 0.74, 0.65],
        );
        // spring coil (green when compressed, blue when extended)
        let fs = wstate.spring_force;
        let ratio_s = (fs / wstate.spec.static_load.max(1.0)).clamp(-1.2, 1.2) as f32;
        let spring_col = if fs >= 0.0 {
            mix([0.30, 0.55, 0.38, 1.0], C_SPRING, ratio_s.abs().min(1.0))
        } else {
            mix(
                [0.30, 0.45, 0.70, 1.0],
                [0.40, 0.70, 1.0, 1.0],
                ratio_s.abs().min(1.0),
            )
        };
        canvas.spring(
            (gx + 7.0, top + 3.5),
            (gx + 7.0, gbottom - 3.5),
            3.6,
            3.2,
            1.5,
            spring_col,
        );
        // moving chassis block caps both the spring and damper rod
        canvas.round_rect(
            gx + 4.0,
            top - 1.5,
            21.0,
            3.5,
            1.2,
            [0.78, 0.83, 0.91, 0.98],
        );
        // spring force arrow (green)
        let max_arrow = if compact { 11.0 } else { 16.0 };
        let len_s = max_arrow * ratio_s.abs().min(1.25);
        let dir_s = if fs >= 0.0 { -1.0 } else { 1.0 };
        if len_s > 2.0 {
            canvas.arrow(
                (gx + 32.0, arrow_mid),
                (gx + 32.0, arrow_mid + dir_s * len_s),
                2.2,
                7.0,
                6.0,
                C_SPRING,
            );
        }
        // damper force arrow (magenta)
        let fd = wstate.damper_force;
        let ratio_d = (fd / wstate.spec.static_load.max(1.0)).clamp(-1.2, 1.2) as f32;
        let len_d = max_arrow * ratio_d.abs().min(1.25);
        let dir_d = if fd >= 0.0 { -1.0 } else { 1.0 };
        if len_d > 2.0 {
            canvas.arrow(
                (gx + 43.0, arrow_mid),
                (gx + 43.0, arrow_mid + dir_d * len_d),
                2.2,
                7.0,
                6.0,
                C_DAMPER,
            );
        }
        // normal load bar
        let ratio_n = (wstate.normal_load / wstate.spec.static_load.max(1.0)) as f32;
        let bx = gx + 58.0;
        canvas.text(bx - 1.0, bar_top - 6.5, 0.85, C_FAINT, "N");
        canvas.rect_outline(
            bx,
            bar_top,
            8.0,
            gbottom - bar_top,
            1.0,
            [0.4, 0.47, 0.6, 0.7],
        );
        let fill_h = ((gbottom - bar_top - 2.0) * (ratio_n / 1.6).clamp(0.0, 1.0)).max(0.0);
        let n_col = if ratio_n < 0.08 {
            C_RED
        } else {
            mix(
                [0.25, 0.55, 0.85, 1.0],
                [0.72, 0.96, 1.0, 1.0],
                (ratio_n / 1.4).clamp(0.0, 1.0),
            )
        };
        canvas.rect(bx + 1.0, gbottom - 1.0 - fill_h, 6.0, fill_h, n_col);

        cy += row_h;
    }

    // footer legend
    let fy = cy + 4.0;
    canvas.line(
        (px, fy - 3.0),
        (x + w - 14.0, fy - 3.0),
        1.0,
        [0.45, 0.52, 0.65, 0.30],
    );
    let notes = [
        ("GAUGE: COIL = SPRING LENGTH, DASHPOT = DAMPER", C_DIM),
        ("GREEN ARROW = F_SPRING (UP ON BODY IF +)", C_SPRING),
        ("MAGENTA ARROW = F_DAMPER (UP ON BODY IF +)", C_DAMPER),
        ("N BAR: NORMAL LOAD / STATIC (RED = LIFT)", C_FY),
        ("DRV / BRK = WHEEL DRIVE / BRAKE TORQUE (NM)", C_TORQUE),
        ("FX,FY WHEEL FRAME -> PANEL SHOWS BODY FRAME", C_DIM),
    ];
    let note_step = if compact { 10.0 } else { 11.0 };
    let note_scale = if compact { 0.88 } else { 0.95 };
    for (i, (txt, col)) in notes.iter().enumerate() {
        let ny = fy + i as f32 * note_step;
        if ny + 9.0 > bottom {
            break;
        }
        text_fit(canvas, px, ny, note_scale, 0.78, *col, txt, inner_w);
    }

    // ---- body modes & model summary ----
    let mut by = fy + notes.len() as f32 * note_step + 10.0;
    if by + 80.0 < bottom {
        canvas.line((px, by), (x + w - 14.0, by), 1.0, [0.45, 0.52, 0.65, 0.30]);
        by += 7.0;
        canvas.text(
            px,
            by,
            if compact { 1.05 } else { 1.2 },
            C_DIM,
            "BODY MODES & MODEL",
        );
        by += if compact { 11.0 } else { 13.0 };
        let mut body_lines = vec![
            format!(
                "HEAVE {:>+5.1} MM   PITCH {:>+5.2} DEG   ROLL {:>+5.2} DEG",
                veh.z * 1000.0,
                veh.pitch.to_degrees(),
                veh.roll.to_degrees()
            ),
            format!(
                "CG A_LAT {:>+5.2} M/S2 ({:.2} G)   YAW RATE {:>+6.1} DEG/S",
                veh.ay,
                veh.ay / GRAVITY,
                veh.yaw_rate.to_degrees()
            ),
        ];
        let joint_idx = if let Some(tr) = &veh.trailer {
            body_lines.push(format!(
                "TRAILER ROLL {:>+5.2} DEG  ARTIC {:>+5.1} DEG  JOINT {:>4.1} KN",
                tr.roll.to_degrees(),
                tr.articulation.to_degrees(),
                tr.joint_force.len() / 1000.0
            ));
            Some(2)
        } else {
            None
        };
        if let Some(tr) = &veh.trailer {
            body_lines.push(format!(
                "TRAILER MASS {:.0} KG   I_Z {:.0}   KINGPIN {:>4.1} M",
                tr.spec.mass, tr.spec.izz, SEMI_KINGPIN_X
            ));
        }
        body_lines.extend([
            format!(
                "MASS {:.0} KG   I_Z {:.0}   I_PITCH {:.0}   I_ROLL {:.0}",
                veh.spec.mass, veh.spec.izz, veh.spec.ipitch, veh.spec.iroll
            ),
            if veh.trailer.is_some() {
                "STATIC: TRACTOR = M1G + KINGPIN; TRAILER = AXLE SHARE".to_string()
            } else {
                "STATIC LOAD: SUM N0 = MG,  SUM X*N0 = 0".to_string()
            },
            "NORMAL LOAD: N = N0 - K*D - C*D_DOT  (D<0 = COMPR)".to_string(),
            "SPRING FORCE = -K*D,  DAMPER FORCE = -C*D_DOT".to_string(),
            "TYRE: |F| <= MU*N,  FY = -MU*N*TANH(K*SLIP)".to_string(),
        ]);
        let body_step = if compact { 9.4 } else { 11.0 };
        for (i, l) in body_lines.iter().enumerate() {
            let col = if i < 2 {
                C_TEXT
            } else if Some(i) == joint_idx {
                C_JOINT
            } else {
                C_FAINT
            };
            if by + 8.0 > bottom - 4.0 {
                break;
            }
            let sc = if i < 2 {
                if compact { 0.95 } else { 1.0 }
            } else if compact {
                0.84
            } else {
                0.92
            };
            text_fit(canvas, px, by, sc, 0.74, col, l, inner_w);
            by += body_step;
        }
    }

    // ---- live load/grip history fills the remaining space ----------------
    let chart_y = by + 6.0;
    let chart_h = bottom - 4.0 - chart_y;
    if chart_h >= 48.0 {
        draw_load_grip_chart(canvas, px, chart_y, inner_w, chart_h, veh);
    }
}

fn draw_top_banner(
    canvas: &mut Canvas,
    veh: &Vehicle,
    course: &Course,
    progress: &Progress,
    ui: &UiState,
    w: f32,
) {
    let (av_w, _av_h, cx, _cy) = view_layout(w, canvas.h);
    let next = progress.next_cp;
    let line1 = format!(
        "LAP {}   CHECKPOINT {}/{}   TIME {}",
        progress.laps + 1,
        next + 1,
        course.checkpoints.len(),
        fmt_time(progress.lap_time)
    );
    let chars = line1.chars().count() as f32;
    let max_text_w = (av_w - 42.0).max(120.0);
    let sc = (max_text_w / (chars * 6.0)).clamp(1.0, 1.55);
    let tw = canvas.text_width(sc, &line1);
    let ncp = course.checkpoints.len();
    let pip_r = 2.6_f32;
    let pip_gap = 6.0_f32;
    let pips_w = if ncp > 0 {
        ncp as f32 * pip_r * 2.0 + (ncp.saturating_sub(1)) as f32 * pip_gap
    } else {
        0.0
    };
    let content_w = tw.max(pips_w);
    let pill_w = (content_w + 34.0).min(av_w - 4.0).max(60.0);
    let pill_h = 45.0;
    let bx = cx - pill_w * 0.5;
    let by = 14.0;
    canvas.round_rect(
        bx + 2.0,
        by + 3.0,
        pill_w,
        pill_h,
        7.0,
        [0.0, 0.0, 0.0, 0.26],
    );
    canvas.round_rect(bx, by, pill_w, pill_h, 7.0, [0.055, 0.068, 0.092, 0.90]);
    canvas.round_rect_outline(bx, by, pill_w, pill_h, 7.0, 1.1, [0.30, 0.36, 0.47, 0.9]);
    canvas.text(cx - tw * 0.5, by + 6.5, sc, C_TEXT, &line1);
    if ncp > 0 {
        let x_start = cx - pips_w * 0.5 + pip_r;
        let py = by + 36.0;
        for i in 0..ncp {
            let px = x_start + i as f32 * (2.0 * pip_r + pip_gap);
            if i == next {
                let pulse = 0.72 + 0.28 * ((ui.time * 4.0).sin() * 0.5 + 0.5);
                canvas.circle(px, py, pip_r * 1.5, [0.35, 1.0, 0.55, 0.16 * pulse], 10);
                canvas.circle(px, py, pip_r * 0.85, [0.55, 1.0, 0.70, 0.98], 8);
            } else if i < next {
                canvas.circle(px, py, pip_r * 0.72, [0.32, 0.70, 0.44, 0.85], 8);
            } else {
                canvas.circle(px, py, pip_r * 0.72, [0.35, 0.42, 0.55, 0.85], 8);
            }
        }
    }
    if progress.cp_flash > 0.0 {
        let alpha = (progress.cp_flash / 0.6).clamp(0.0, 1.0) as f32;
        let msg = if next == 0 {
            "LAP COMPLETE!"
        } else {
            "CHECKPOINT CLEARED"
        };
        let sc = 1.9;
        let tw = canvas.text_width(sc, msg);
        canvas.text_shadow(
            cx - tw * 0.5,
            by + pill_h + 8.0,
            sc,
            [0.5, 1.0, 0.65, alpha],
            msg,
        );
    }
    let _ = (veh, w);
}
