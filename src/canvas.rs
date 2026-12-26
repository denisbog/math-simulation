//! A tiny 2-D software canvas: it tessellates every primitive into coloured
//! triangles in screen-pixel coordinates, which the Vulkan pipeline draws with
//! a single triangle-list draw call. No textures, no line-width limits.

use crate::font;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub pos: [f32; 2], // NDC
    pub color: [f32; 4],
}

pub type Color = [f32; 4];

pub fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

pub fn with_alpha(c: Color, a: f32) -> Color {
    [c[0], c[1], c[2], a]
}

pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

pub struct Canvas {
    pub w: f32,
    pub h: f32,
    pub verts: Vec<Vertex>,
}

impl Canvas {
    pub fn new(w: f32, h: f32) -> Self {
        Self {
            w,
            h,
            verts: Vec::with_capacity(64_000),
        }
    }

    pub fn clear(&mut self, w: f32, h: f32) {
        self.w = w;
        self.h = h;
        self.verts.clear();
    }

    pub fn vertex_count(&self) -> usize {
        self.verts.len()
    }

    #[inline]
    fn push(&mut self, x: f32, y: f32, c: Color) {
        let nx = x / self.w * 2.0 - 1.0;
        let ny = y / self.h * 2.0 - 1.0; // Vulkan NDC: y = -1 is the top of the image
        self.verts.push(Vertex {
            pos: [nx, ny],
            color: c,
        });
    }

    #[inline]
    pub fn tri(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), col: Color) {
        self.push(a.0, a.1, col);
        self.push(b.0, b.1, col);
        self.push(c.0, c.1, col);
    }

    #[inline]
    pub fn quad(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32), col: Color) {
        self.tri(a, b, c, col);
        self.tri(a, c, d, col);
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, col: Color) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        self.quad((x, y), (x + w, y), (x + w, y + h), (x, y + h), col);
    }

    /// Axis-aligned rectangle with a vertical colour gradient.
    pub fn rect_vgrad(&mut self, x: f32, y: f32, w: f32, h: f32, top: Color, bottom: Color) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let a = (x, y);
        let b = (x + w, y);
        let c = (x + w, y + h);
        let d = (x, y + h);
        self.push(a.0, a.1, top);
        self.push(b.0, b.1, top);
        self.push(c.0, c.1, bottom);
        self.push(a.0, a.1, top);
        self.push(c.0, c.1, bottom);
        self.push(d.0, d.1, bottom);
    }
    /// Axis-aligned rectangle with soft rounded corners (for panels / bars).
    pub fn round_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, col: Color) {
        let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
        self.rect(x + r, y, w - 2.0 * r, h, col);
        self.rect(x, y + r, r, h - 2.0 * r, col);
        self.rect(x + w - r, y + r, r, h - 2.0 * r, col);
        const SEG: usize = 4;
        let corners = [
            (
                x + r,
                y + r,
                std::f32::consts::PI,
                1.5 * std::f32::consts::PI,
            ),
            (
                x + w - r,
                y + r,
                1.5 * std::f32::consts::PI,
                2.0 * std::f32::consts::PI,
            ),
            (x + w - r, y + h - r, 0.0, 0.5 * std::f32::consts::PI),
            (
                x + r,
                y + h - r,
                0.5 * std::f32::consts::PI,
                std::f32::consts::PI,
            ),
        ];
        for (cx, cy, a0, a1) in corners {
            let mut prev = (cx + r * a0.cos(), cy + r * a0.sin());
            for i in 1..=SEG {
                let t = a0 + (a1 - a0) * i as f32 / SEG as f32;
                let p = (cx + r * t.cos(), cy + r * t.sin());
                self.tri((cx, cy), prev, p, col);
                prev = p;
            }
        }
    }

    /// Rounded rectangle outline with a clean, curved border.
    pub fn round_rect_outline(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        t: f32,
        col: Color,
    ) {
        if w <= 0.0 || h <= 0.0 || t <= 0.0 {
            return;
        }
        let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
        if r <= 0.5 {
            self.rect_outline(x, y, w, h, t, col);
            return;
        }
        let half = t * 0.5;
        // straight sides
        self.line((x + r, y + half), (x + w - r, y + half), t, col);
        self.line((x + r, y + h - half), (x + w - r, y + h - half), t, col);
        self.line((x + half, y + r), (x + half, y + h - r), t, col);
        self.line((x + w - half, y + r), (x + w - half, y + h - r), t, col);
        // corner arcs centered inside the rectangle
        let rr = (r - half).max(0.0);
        let pi = std::f32::consts::PI;
        let corners = [
            (x + r, y + r, pi, 1.5 * pi),
            (x + w - r, y + r, 1.5 * pi, 2.0 * pi),
            (x + w - r, y + h - r, 0.0, 0.5 * pi),
            (x + r, y + h - r, 0.5 * pi, pi),
        ];
        for (cx, cy, a0, a1) in corners {
            self.arc(cx, cy, rr, a0, a1, t, col, 5);
        }
    }

    pub fn panel(&mut self, x: f32, y: f32, w: f32, h: f32, fill: Color, border: Color, r: f32) {
        // soft drop shadow, then the panel body, then a crisp rounded border
        self.round_rect(x + 3.0, y + 4.0, w, h, r, [0.0, 0.0, 0.0, 0.32 * fill[3]]);
        self.round_rect(x, y, w, h, r, fill);
        self.round_rect_outline(x, y, w, h, r, 1.25, border);
    }
    pub fn rect_outline(&mut self, x: f32, y: f32, w: f32, h: f32, t: f32, col: Color) {
        self.rect(x, y, w, t, col);
        self.rect(x, y + h - t, w, t, col);
        self.rect(x, y, t, h, col);
        self.rect(x + w - t, y, t, h, col);
    }

    /// Thick line segment with square ends.
    pub fn line(&mut self, a: (f32, f32), b: (f32, f32), width: f32, col: Color) {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            return;
        }
        let nx = -dy / len * width * 0.5;
        let ny = dx / len * width * 0.5;
        self.quad(
            (a.0 + nx, a.1 + ny),
            (b.0 + nx, b.1 + ny),
            (b.0 - nx, b.1 - ny),
            (a.0 - nx, a.1 - ny),
            col,
        );
    }

    /// Thick line with round caps.
    pub fn line_round(&mut self, a: (f32, f32), b: (f32, f32), width: f32, col: Color) {
        self.line(a, b, width, col);
        let r = width * 0.5;
        if r > 1.0 {
            self.circle(a.0, a.1, r, col, 8);
            self.circle(b.0, b.1, r, col, 8);
        }
    }

    pub fn polyline(&mut self, pts: &[(f32, f32)], width: f32, col: Color) {
        for i in 0..pts.len().saturating_sub(1) {
            self.line_round(pts[i], pts[i + 1], width, col);
        }
    }

    pub fn circle(&mut self, cx: f32, cy: f32, r: f32, col: Color, segments: usize) {
        if r <= 0.0 {
            return;
        }
        let n = segments.max(3);
        let mut prev = (cx + r, cy);
        for i in 1..=n {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            let p = (cx + r * a.cos(), cy + r * a.sin());
            self.tri((cx, cy), prev, p, col);
            prev = p;
        }
    }

    pub fn circle_outline(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        width: f32,
        col: Color,
        segments: usize,
    ) {
        if r <= 0.0 || width <= 0.0 {
            return;
        }
        let half = width * 0.5;
        if r <= half {
            self.circle(cx, cy, r + half, col, segments.max(3));
        } else {
            self.ring(cx, cy, r - half, r + half, col, segments.max(3));
        }
    }

    pub fn ring(&mut self, cx: f32, cy: f32, r_in: f32, r_out: f32, col: Color, segments: usize) {
        let n = segments.max(3);
        if r_in <= 0.0 {
            self.circle(cx, cy, r_out, col, n);
            return;
        }
        for i in 0..n {
            let a0 = std::f32::consts::TAU * i as f32 / n as f32;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / n as f32;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            self.quad(
                (cx + r_in * c0, cy + r_in * s0),
                (cx + r_out * c0, cy + r_out * s0),
                (cx + r_out * c1, cy + r_out * s1),
                (cx + r_in * c1, cy + r_in * s1),
                col,
            );
        }
    }

    pub fn arc(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        a0: f32,
        a1: f32,
        width: f32,
        col: Color,
        segments: usize,
    ) {
        let n = segments.max(2);
        let mut prev = (cx + r * a0.cos(), cy + r * a0.sin());
        for i in 1..=n {
            let a = a0 + (a1 - a0) * i as f32 / n as f32;
            let p = (cx + r * a.cos(), cy + r * a.sin());
            self.line_round(prev, p, width, col);
            prev = p;
        }
    }

    /// Filled arrow from `from` to `to` with a triangular head.
    pub fn arrow(
        &mut self,
        from: (f32, f32),
        to: (f32, f32),
        shaft: f32,
        head_w: f32,
        head_len: f32,
        col: Color,
    ) {
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1.0 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let hl = head_len.min(len * 0.55).max(3.0);
        let hw = head_w.min(shaft * 4.0).max(shaft * 1.2);
        let base = (to.0 - ux * hl, to.1 - uy * hl);
        self.line(from, base, shaft, col);
        let px = -uy;
        let py = ux;
        self.tri(
            to,
            (base.0 + px * hw * 0.5, base.1 + py * hw * 0.5),
            (base.0 - px * hw * 0.5, base.1 - py * hw * 0.5),
            col,
        );
    }

    /// Curved arrow following an arc (used for wheel torque).
    pub fn arc_arrow(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        a0: f32,
        a1: f32,
        width: f32,
        col: Color,
        segments: usize,
    ) {
        if (a1 - a0).abs() < 0.05 {
            return;
        }
        self.arc(cx, cy, r, a0, a1, width, col, segments);
        // arrow head tangent at a1
        let head = 7.0_f32.max(width * 2.4);
        let dir = if a1 > a0 { 1.0 } else { -1.0 };
        let tip_a = a1 + dir * 0.10;
        let base_a = a1 - dir * 0.14;
        let tip = (cx + r * tip_a.cos(), cy + r * tip_a.sin());
        let b = (cx + r * base_a.cos(), cy + r * base_a.sin());
        // radial direction at base
        let rx = base_a.cos();
        let ry = base_a.sin();
        let hw = head * 0.5;
        self.tri(
            tip,
            (b.0 + rx * hw, b.1 + ry * hw),
            (b.0 - rx * hw, b.1 - ry * hw),
            col,
        );
    }

    /// Zig-zag coil spring between two points (used for the suspension glyph).
    pub fn spring(
        &mut self,
        a: (f32, f32),
        b: (f32, f32),
        amplitude: f32,
        coils: f32,
        width: f32,
        col: Color,
    ) {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 2.0 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let px = -uy;
        let py = ux;
        let lead = (len * 0.12).min(5.0);
        let active = (len - 2.0 * lead).max(1.0);
        let n = (coils.max(1.0) * 2.0).round() as usize;
        let mut pts = Vec::with_capacity(n + 3);
        pts.push(a);
        pts.push((a.0 + ux * lead, a.1 + uy * lead));
        for i in 1..n {
            let t = i as f32 / n as f32;
            let s = (i as f32 * std::f32::consts::PI).sin();
            let amp = if s >= 0.0 { amplitude } else { -amplitude };
            pts.push((
                a.0 + ux * (lead + active * t) + px * amp,
                a.1 + uy * (lead + active * t) + py * amp,
            ));
        }
        pts.push((b.0 - ux * lead, b.1 - uy * lead));
        pts.push(b);
        self.polyline(&pts, width, col);
    }

    pub fn text_width(&self, scale: f32, text: &str) -> f32 {
        text.chars().count() as f32 * 6.0 * scale
    }

    /// Draw 5x7 bitmap text. Each lit horizontal run becomes one quad.
    pub fn text(&mut self, x: f32, y: f32, scale: f32, col: Color, text: &str) {
        self.text_styled(x, y, scale, col, text, false);
    }

    pub fn text_shadow(&mut self, x: f32, y: f32, scale: f32, col: Color, text: &str) {
        self.text_styled(x, y, scale, col, text, true);
    }

    fn text_styled(&mut self, x: f32, y: f32, scale: f32, col: Color, text: &str, shadow: bool) {
        if shadow {
            let sh = [0.0, 0.0, 0.0, 0.55 * col[3]];
            self.text_raw(x + scale.max(1.0), y + scale.max(1.0), scale, sh, text);
        }
        self.text_raw(x, y, scale, col, text);
    }

    fn text_raw(&mut self, x: f32, y: f32, scale: f32, col: Color, text: &str) {
        let cw = 6.0 * scale;
        let px = scale;
        let mut cx = x;
        for ch in text.chars() {
            if ch == ' ' {
                cx += cw;
                continue;
            }
            let g = font::glyph(ch);
            for (row, line) in g.iter().enumerate() {
                let bytes = line.as_bytes();
                let mut i = 0;
                while i < 5 {
                    if bytes[i] == b'1' {
                        let start = i;
                        while i < 5 && bytes[i] == b'1' {
                            i += 1;
                        }
                        let w = (i - start) as f32 * px;
                        self.rect(
                            cx + start as f32 * px,
                            y + row as f32 * px,
                            w,
                            px + 0.15,
                            col,
                        );
                    } else {
                        i += 1;
                    }
                }
            }
            cx += cw;
        }
    }
}
