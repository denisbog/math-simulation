# MathCar — Problem Statement and the Mathematics Used

**MathCar** is a top-down vehicle-dynamics game built around the mathematics in
James Stewart's *Calculus*. You drive a car, bus, box truck or articulated
semi truck (tractor + trailer joined at the fifth wheel) around an arena with
obstacles and checkpoints using the arrow keys, and the HUD shows the forces on
every wheel: engine/brake torque, longitudinal and lateral tyre friction,
lateral acceleration, suspension spring force and damper (compression/rebound)
force, plus the fifth-wheel joint force and articulation angle for the semi.

This document states the problem, derives the model, points to the exact
places in Stewart's *Calculus* (chapter/section numbering follows the standard
8th/9th editions) where the same mathematics appears, and maps each equation to
the code.

---

## 1. The problem

Given a vehicle with known geometry and mass properties, a control input
$( \text{throttle}, \text{brake}, \text{steer}, \text{handbrake} )$, and a static
obstacle field, compute at every time $t$:

* the pose $(x, y, \theta)$ and planar velocity $(u, v, r)$ of the chassis,
* the angular speed $\omega_i$ of every wheel,
* the tyre forces $(F_{x,i}, F_{y,i})$ and normal loads $N_i$ at every wheel,
* the suspension body modes (heave $z$, pitch $p$, roll $\phi$) and the
  spring/damper forces on each wheel,
* the lateral acceleration at the centre of mass and at every wheel hub,

then integrate the equations of motion in time, detect collisions with the
arena walls and obstacles, and render the scene with Vulkan.

This is an **initial-value problem for a system of ordinary differential
equations** (Stewart, §9.1 *Modeling with Differential Equations*). The state
vector is

$$
\mathbf{q} = (x,\, y,\, \theta,\, u,\, v,\, r,\, z,\, p,\, \phi,\, \dot z,\, \dot p,\, \dot\phi,\, \omega_1,\dots,\omega_{n_w}) .
$$

**Implementation** (`src/sim.rs`, `Vehicle` / `WheelState` / `Trailer`):

```rust
// src/sim.rs
const FIXED_DT: f64 = 1.0 / 240.0; // main.rs, 4 steps per 60 Hz frame

pub struct Vehicle {
    pub x: f64, pub y: f64, pub theta: f64,
    pub u: f64, pub v: f64, pub yaw_rate: f64,
    pub z: f64, pub pitch: f64, pub roll: f64,
    pub vz: f64, pub vpitch: f64, pub vroll: f64,
    pub steer: f64,
    pub wheels: Vec<WheelState>,   // omega, steer, kappa, slip_angle, ...
    pub trailer: Option<Trailer>,  // semi: second planar body + wheels
}
```

The game runs a fixed-step integrator at $\Delta t = 1/240\ \text{s}$, four
physics steps per 60 Hz drawn frame.

### Frames of reference

| Frame | Axes | Used for |
|---|---|---|
| World | $X$ east, $Y$ north, $Z$ up | pose, obstacles, drawing |
| Body | $u$ forward, $v$ left, $r$ yaw rate CCW | chassis dynamics, suspension |
| Wheel $i$ | rotated by steering angle $\delta_i$ about $Z$ | slip ratio/angle, tyre forces |

Wheel $i$ is mounted at body-frame position $\mathbf{r}_i = (a_i, b_i)$ (front
axle $a_i>0$, rear axle $a_i<0$, left $b_i>0$). These are the same 2-D vectors
and rotation rules as Stewart §12.2 *Vectors* and §12.4 *The Cross Product*
($\mathbf{a}\times\mathbf{b} = a_x b_y - a_y b_x$ for the scalar $z$-component).

---

## 2. Rigid-body kinematics

### 2.1 Velocity of a point on the chassis

Let the centre of mass (CoG) have body-frame velocity $(u,v)$ and yaw rate
$r = \dot\theta$. The velocity of wheel $i$ in the body frame is

$$
v_{x,i}^{b} = u - r\,b_i, \qquad v_{y,i}^{b} = v + r\,a_i .
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let pos = wheels[i].spec.pos;
let vx_b = u - yaw_rate * pos.y;
let vy_b = v + yaw_rate * pos.x;
```

This is the planar rigid-body formula
$\mathbf{v}_P = \mathbf{v}_{G} + \boldsymbol{\omega}\times\mathbf{r}_{GP}$
(Stewart §13.4 *Motion in Space: Velocity and Acceleration*; §10.2 *Calculus
with Parametric Curves* for differentiating a moving point).

Transforming to the steered wheel frame (rotation by $\delta_i$ about $Z$):

$$
\begin{bmatrix} v_{x,i}^{w}\\ v_{y,i}^{w}\end{bmatrix}
=
\begin{bmatrix} \cos\delta_i & \sin\delta_i\\ -\sin\delta_i & \cos\delta_i\end{bmatrix}
\begin{bmatrix} v_{x,i}^{b}\\ v_{y,i}^{b}\end{bmatrix},
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let delta = wheels[i].steer;
let (sd, cd) = delta.sin_cos();
let vx_w = vx_b * cd + vy_b * sd;
let vy_w = -vx_b * sd + vy_b * cd;
// inverse rotation for forces back to the body frame:
let fx_body = fx * cd - fy * sd;
let fy_body = fx * sd + fy * cd;
```

and forces go back to the body frame with the inverse rotation. These are the
standard rotation matrices from Stewart §10.3 *Polar Coordinates* / §12.2.

### 2.2 Pose integration

The CoG moves along the heading direction:

$$
\dot x = u\cos\theta - v\sin\theta,\qquad
\dot y = u\sin\theta + v\cos\theta,\qquad
\dot\theta = r .
$$

**Implementation** (`src/sim.rs`, `Vehicle::step`):

```rust
let (st, ct) = self.theta.sin_cos();
self.x += (self.u * ct - self.v * st) * dt;
self.y += (self.u * st + self.v * ct) * dt;
self.theta = wrap_angle(self.theta + self.yaw_rate * dt);
// the semi trailer uses the same update with (tr.x, tr.y, tr.theta, tr.u, tr.v)
```

The heading vector $\mathbf{T}=(\cos\theta,\sin\theta)$ and left normal
$\mathbf{N}=(-\sin\theta,\cos\theta)$ form an orthonormal frame, exactly the
unit tangent/normal vectors used for curvature in §13.3.

### 2.3 Acceleration of a point and lateral acceleration

For a rigid body rotating with angular velocity $r$ and angular acceleration
$\dot r$, the acceleration of a point at body position $(a_i,b_i)$ has body
components

$$
\mathbf{a}_i = \mathbf{a}_{G} + \dot r\,\hat{\mathbf z}\times\mathbf{r}_i - r^2\mathbf{r}_i,
\qquad
\mathbf{a}_{G} = \left(\frac{F_x}{m},\, \frac{F_y}{m}\right),
$$

**Implementation** (`src/sim.rs`, `Vehicle::step` / `set_wheel_lateral_accels`):

```rust
// specific force of the CoG in the body frame (after tyre, drag and joint forces)
self.ax = a1_b.x;
self.ay = a1_b.y;
self.yaw_acc = alpha1;

// body y-component of each wheel hub acceleration
w.a_lat = ay + yaw_acc * pos.x - yaw_rate * yaw_rate * pos.y;
```

where $F_x,F_y$ are the total external forces (tyres minus drag). The
$r^2\mathbf{r}_i$ term is the centripetal acceleration (Stewart §13.4:
$\mathbf{a} = v'\mathbf{T} + \kappa v^2\mathbf{N}$; §13.3 *Arc Length and
Curvature*). The **lateral acceleration shown for wheel $i$** is the body
$y$-component:

$$
a_{\text{lat},i} = \frac{F_y}{m} + \dot r\,a_i - r^2 b_i .
$$

**Implementation** (`src/sim.rs`, `process_wheels` / `set_wheel_lateral_accels`):

```rust
let ay = fy_total / mass;                 // F_y / m
w.a_lat = ay + yaw_acc * pos.x - yaw_rate * yaw_rate * pos.y;
```

The lateral acceleration of the CoG is $a_{\text{lat}} = F_y/m = \dot v + r u$.
In a steady turn with radius $R$ and speed $v$ this reduces to the familiar

$$
a_{\text{lat}} = \frac{v^2}{R} = \kappa v^2 ,
$$

**Implementation** (kinematic steering limit in `src/sim.rs`, `steering_limit`):

```rust
let speed2 = (self.speed() * self.speed()).max(1.0);
// v^2 * tan(delta) / L <= max_lat_accel  =>  delta <= atan(max_lat_accel * L / v^2)
let limit = (self.spec.max_lat_accel * self.spec.wheelbase / speed2).atan();
let limit = limit.min(self.spec.max_steer);
```

which is the normal component of acceleration from Stewart §13.4 and the
curvature formula $\kappa = 1/R$ from §13.3. The "specific force" measured by
an accelerometer is $F_y/m$; gravity is cancelled by the static normal loads
and does not appear in the lateral reading.

### 2.4 Chassis equations in the rotating body frame

Newton's second law in a frame rotating with angular velocity $r$ gives the
Coriolis/centrifugal terms

$$
\dot u = \frac{F_x}{m} + r v,\qquad
\dot v = \frac{F_y}{m} - r u,\qquad
\dot r = \frac{M_z}{I_z},
$$

**Implementation** (`src/sim.rs`, single-body branch of `Vehicle::step`):

```rust
let u_dot = self.ax + self.yaw_rate * self.v;
let v_dot = self.ay - self.yaw_rate * self.u;
self.u += u_dot * dt;
self.v += v_dot * dt;
self.yaw_rate += self.yaw_acc * dt;
```

with yaw moment

$$
M_z = \sum_i \left(a_i F_{y,i}^{b} - b_i F_{x,i}^{b}\right)
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
agg.yaw_torque += pos.x * fy_body - pos.y * fx_body;
self.yaw_acc = agg.yaw_torque / self.spec.izz;
```

(the 2-D cross product $\mathbf{r}_i\times\mathbf{F}_i$, Stewart §12.4). The
$r v$ and $r u$ terms are the rotating-frame acceleration terms from §13.4
written in components; §3.9 *Related Rates* is the elementary version of the
same idea (a rotating vector changes direction as well as length).

---

## 3. Tyre model

### 3.1 Slip ratio and slip angle

Each wheel spins with angular speed $\omega_i$ and radius $R_i$. With the
contact-patch speed $v_x^w$ along the wheel heading, the longitudinal slip
ratio is

$$
\kappa_i = \frac{\omega_i R_i - v_{x,i}^{w}}{v_{\text{ref}}},
\qquad
v_{\text{ref}} = \max\!\left(|v_{x,i}^{w}|,\,V_{\min}\right),
\quad V_{\min}=2\ \text{m/s},
$$

**Implementation** (`src/sim.rs`, `tyre_raw`):

```rust
const V_MIN: f64 = 2.0;
let v_ref = vx.abs().max(V_MIN);
let kappa = (omega * radius - vx) / v_ref;
```

and the lateral slip angle is

$$
\alpha_i = \arctan\!\left(\frac{v_{y,i}^{w}}{v_{\text{ref}}}\right).
$$

**Implementation** (`src/sim.rs`, `tyre_raw`):

```rust
let alpha = (vy / v_ref).atan();
```

The regularization $V_{\min}$ keeps the equations non-stiff at standstill
(a standard trick in vehicle simulation). In normal driving $v_{x}=\omega R$
so $\kappa\approx 0$: this is the related rate $\omega = v/R$ of §3.9 / §2.7.

### 3.2 Combined-slip brush model

With normal load $N_i$, friction coefficient $\mu$ and grip limit
$F_{\max}=\mu N_i$, the raw forces are smooth saturating functions:

$$
F_{x,i}^{0} = \mu N_i \tanh(k_\kappa\,\kappa_i),
\qquad
F_{y,i}^{0} = -\mu N_i \tanh(k_\alpha\,\alpha_i).
$$

**Implementation** (`src/sim.rs`, `tyre_raw`):

```rust
let f_max = spec.mu * normal_load;
let fx_raw = f_max * (spec.k_kappa * kappa).tanh();
let fy_raw = -f_max * (spec.k_alpha * alpha).tanh();
```

The hyperbolic tangent is the smooth step from Stewart §3.11 *Hyperbolic
Functions* (and behaves like the logistic curve of §9.4 *Models for Population
Growth*): slope $k$ near zero, saturation at $\pm1$ for large slip. The
negative sign on $F_y$ makes the lateral force oppose the lateral slip, as
friction must.

The two components share one friction budget — the **friction circle**

$$
\sqrt{(F_{x,i})^2+(F_{y,i})^2} \le \mu N_i .
$$

**Implementation** (`src/sim.rs`, `tyre_raw`):

```rust
let mag = (fx_raw * fx_raw + fy_raw * fy_raw).sqrt();
let scale = if mag > f_max { f_max / mag } else { 1.0 };
```

If the raw vector exceeds the budget it is scaled radially by
$s=\mu N_i/\sqrt{(F_x^0)^2+(F_y^0)^2}$:

$$
F_{x,i} = s\,F_{x,i}^{0},\qquad F_{y,i}=s\,F_{y,i}^{0}.
$$

**Implementation** (`src/sim.rs`, `tyre_raw`):

```rust
let fx = fx_raw * scale;
let fy = fy_raw * scale;
```

This constrained allocation is an optimization problem of the kind studied in
Stewart §14.8 *Lagrange Multipliers* and §4.7 *Optimization Problems*: maximize
the usable force magnitude subject to $F_x^2+F_y^2\le(\mu N)^2$. The HUD shows
the used fraction as **GRIP %** (`sqrt(fx^2 + fy^2) / grip_limit`).

For small slip the model linearises to
$F_x \approx \mu N k_\kappa \kappa$ and
$F_y \approx -\mu N k_\alpha \alpha$ — a first-order **linear approximation**
(§3.10 *Linear Approximations and Differentials*, §14.4 *Tangent Planes and
Linear Approximations*).

### 3.3 Tyre forces seen by the chassis

With steer angle $\delta_i$:

$$
F_{x,i}^{b} = F_{x,i}\cos\delta_i - F_{y,i}\sin\delta_i,\qquad
F_{y,i}^{b} = F_{x,i}\sin\delta_i + F_{y,i}\cos\delta_i .
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let fx_body = fx * cd - fy * sd;
let fy_body = fx * sd + fy * cd;
```

Aerodynamic drag on the chassis is

$$
\mathbf{D} = -c_d\,|\mathbf{V}|\,\mathbf{V},
$$

**Implementation** (`src/sim.rs`, `Vehicle::step`):

```rust
let vel_world = self.world_velocity();
let drag_world = vel_world.mul(-self.spec.drag_coeff * vel_world.len());
let drag_body = world_to_body_vec(drag_world, self.theta);
let fx_total = agg.tire_fx_sum + drag_body.x;
let fy_total = agg.tire_fy_sum + drag_body.y;
```

where $\mathbf{V}=(u\cos\theta-v\sin\theta,\;u\sin\theta+v\cos\theta)$ is the
world velocity and $c_d=\tfrac12\rho C_d A$. This is the quadratic drag model;
its power $P=\mathbf{D}\cdot\mathbf{V}=-c_d|\mathbf{V}|^3$ is the rate of work
(§3.7 *Rates of Change in the Natural and Social Sciences*, §12.3 *The Dot
Product*, §8.3 *Applications to Physics and Engineering*).

---

## 4. Wheel rotational dynamics and torque

### 4.1 Equation of motion

For wheel $i$ (moment of inertia $I_{w,i}$, radius $R_i$):

$$
I_{w,i}\,\dot\omega_i
= T_{\text{drive},i} - \operatorname{sgn}(\omega_i)\,T_{\text{opp},i} - R_i F_{x,i},
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let t_tire = -radius * fx;                 // -R_i F_x
let denom = inertia + dt * radius * d_fx_dw; // implicit spin update denominator
let dir = omega.signum();
let t_net = t_drive - dir * t_opp + t_tire;
let candidate = omega + dt * t_net / denom;
```

with opposing torque

$$
T_{\text{opp},i} = T_{\text{brake},i} + C_{rr} N_i R_i
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let mut t_brake = brake * w.max_brake_torque;
if handbrake && w.spec.handbrake {
    t_brake += w.spec.handbrake_torque;
}
let t_roll = spec.rolling_res * normal_load * radius;
let t_opp = t_brake + t_roll;
```

(brake torque plus rolling resistance). The drive torque follows a simple
falling torque curve,

$$
T_{\text{drive},i} = \theta\,T_{\max,i}
\operatorname{clamp}\!\left(1-\frac{\omega_i R_i\,\operatorname{sgn}\theta}{v_{\max}},\,0.04,\,1\right),
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let t_drive = if spec.driven {
    let vmax = if throttle >= 0.0 { spec.v_max } else { spec.v_reverse };
    let spin_speed = omega * radius;
    let dir = if throttle >= 0.0 { 1.0 } else { -1.0 };
    let factor = clamp(1.0 - (spin_speed * dir) / vmax, 0.04, 1.0);
    throttle * spec.max_drive_torque * factor
} else {
    0.0
};
```

so torque vanishes near top speed; negative throttle engages reverse. Brakes
are distributed per wheel (`max_brake_torque`), and the handbrake adds a large
torque to the rear wheels only. If the wheel reaches $\omega_i=0$ while braking,
the static regime holds it at zero as long as the drive/tyre torque cannot
overcome $T_{\text{opp}}$ — this produces realistic lock-up and handbrake slides.

### 4.2 Implicit update (why an explicit Euler step is unstable)

The tyre force depends on $\omega_i$ through $\kappa_i$:

$$
\frac{\partial F_x}{\partial \omega_i}
= \frac{\partial F_x}{\partial \kappa}\frac{R_i}{v_{\text{ref}}}
\;\approx\; \mu N_i k_\kappa \frac{R_i}{v_{\text{ref}}} .
$$

**Implementation** (`src/sim.rs`, `tyre_forces` / `process_wheels`):

```rust
const DW_PROBE: f64 = 0.25;
let (fx, fy, kappa, alpha) = tyre_raw(spec, normal_load, radius, omega, vx, vy);
let (fx2, _, _, _) = tyre_raw(spec, normal_load, radius, omega + DW_PROBE, vx, vy);
let dfx_dw = ((fx2 - fx) / DW_PROBE).max(0.0);
```

At low speed ($v_{\text{ref}}=2\ \text{m/s}$) this derivative can exceed
$1000\ \text{N per rad/s}$, so an explicit step
$\omega^{n+1}=\omega^n+\Delta t\,(\dots)/I_w$ would require
$\Delta t \ll I_w/(R_i^2 \partial F_x/\partial\omega_i)$ and blow up at
$\Delta t=1/240$. Instead we **linearise** $F_x$ about the current $\omega_i$
(Stewart §14.3 *Partial Derivatives*, §14.4 *Tangent Planes and Linear
Approximations*, §3.10 *Differentials*):

$$
F_x(\omega^{n+1}) \approx F_x(\omega^n)
+ \frac{\partial F_x}{\partial\omega_i}\left(\omega^{n+1}-\omega^n\right),
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let denom = inertia + dt * radius * d_fx_dw;
// omega_new expands the implicit Euler step below
let omega_new = omega + dt * t_net / denom;
```

substitute into the implicit Euler equation, and solve for $\omega^{n+1}$:

$$
\omega^{n+1}
= \omega^n
+ \frac{\Delta t\left(T_{\text{drive}} - \operatorname{sgn}(\omega^n)T_{\text{opp}} - R_i F_x(\omega^n)\right)}
{I_{w,i} + \Delta t\,R_i\,\dfrac{\partial F_x}{\partial\omega_i}} .
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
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
        omega_new = 0.0; // crossed zero: snap to the static regime
        net_torque = 0.0;
    } else {
        omega_new = candidate;
        net_torque = t_net;
    }
}
```

The derivative is evaluated by a small finite difference
($\Delta\omega=0.25\ \text{rad/s}$) and clamped to be non-negative. This is a
one-step Newton-like linearisation (§4.9 *Newton's Method* uses the same
tangent idea) and is unconditionally stable for the stiff tyre term. The wheel
torque displayed in the HUD is the applied drive torque **DRV** and brake
torque **BRK**; the curved arrows around the wheel show the same torques
(yellow = drive, red = brake).

---

## 5. Suspension, normal loads and load transfer

### 5.1 Static normal loads

Static equilibrium requires

$$
\sum_i N_{0,i} = mg,\qquad \sum_i a_i N_{0,i} = 0,
\qquad \sum_i b_i N_{0,i} = 0 .
$$

**Implementation** (`src/sim.rs`, `apply_static_loads`):

```rust
fn apply_static_loads(spec: &mut VehicleSpec) {
    let mg = spec.mass * GRAVITY;
    apply_static_loads_with(spec, mg, 0.0); // total = m g, moment = 0
}
// semi tractor: total = m_1 g + kingpin, moment = SEMI_JOINT_X * kingpin
```

With a left/right symmetric wheel layout the last equation holds automatically.
Seeking a linear distribution $N_{0,i}=c_0+c_1 a_i$ gives the $2\times2$ linear
system

$$
\begin{bmatrix} n & \sum a_i\\ \sum a_i & \sum a_i^2\end{bmatrix}
\begin{bmatrix} c_0\\ c_1\end{bmatrix}
=
\begin{bmatrix} mg\\ 0\end{bmatrix},
\qquad
\Delta = n\sum a_i^2-\left(\sum a_i\right)^2,
$$

**Implementation** (`src/sim.rs`, `apply_static_loads_with`):

```rust
let n = spec.wheels.len() as f64;
let sum_x = spec.wheels.iter().map(|w| w.pos.x).sum::<f64>();
let sum_x2 = spec.wheels.iter().map(|w| w.pos.x * w.pos.x).sum::<f64>();
let det = n * sum_x2 - sum_x * sum_x;
```

$$
c_0 = \frac{mg\sum a_i^2}{\Delta},\qquad c_1 = -\frac{mg\sum a_i}{\Delta}.
$$

**Implementation** (`src/sim.rs`, `apply_static_loads_with`):

```rust
if det.abs() < 1e-9 {
    for w in &mut spec.wheels { w.static_load = (total / n).max(0.0); }
} else {
    let c0 = (total * sum_x2 - sum_x * moment) / det;
    let c1 = (n * moment - sum_x * total) / det;
    for w in &mut spec.wheels {
        w.static_load = (c0 + c1 * w.pos.x).max(0.0);
    }
}
```

This is the discrete version of computing the centre of mass / first moment of
a distributed load (Stewart §8.3 *Applications to Physics and Engineering*,
§15.5 *Applications of Double Integrals*; average value in §6.5). For the
three single-body vehicles it gives the static wheel loads in the table in §12
(the articulated semi uses the same linear system with an added kingpin load,
§5.5); the self-test checks $\sum N_0=mg$ and $\sum a_i N_0=0$.

### 5.2 Heave, pitch and roll modes

The chassis is allowed to move vertically relative to the road with three
small-angle modes measured about the CoG:

* heave $z$ (positive up),
* pitch $p$ (positive nose up),
* roll $\phi$ (positive left side up).

The vertical displacement of the body attachment point above wheel $i$ is the
first-order Taylor expansion (Stewart §14.4, §3.10):

$$
d_i = z + a_i\,p + b_i\,\phi,\qquad
\dot d_i = \dot z + a_i\,\dot p + b_i\,\dot\phi .
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let pos = wheels[i].spec.pos;
let d = z + pos.x * pitch + pos.y * roll;
let dd = vz + pos.x * vpitch + pos.y * vroll;
```

The spring force (on the body) is

$$
F_{s,i} = -k_i\,d_i ,
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let k = wheels[i].spec.spring_k;
let f_spring = -k * d;
```

and the damper force is

$$
F_{d,i} = -c_i(\dot d_i)\,\dot d_i,\qquad
c_i(\dot d_i) = \begin{cases} c_{\text{comp}}, & \dot d_i<0 \quad\text{(compression)},\\
c_{\text{reb}}, & \dot d_i\ge 0 \quad\text{(rebound)}.\end{cases}
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let c = if dd < 0.0 {
    wheels[i].spec.damper_comp
} else {
    wheels[i].spec.damper_reb
};
let f_damper = -c * dd;
```

Rebound damping is larger than compression damping ($c_{\text{reb}}>c_{\text{comp}}$),
as on a real shock absorber. Positive $F_s$ means the spring pushes the body
**up** (compressed: $d_i<0$); negative means the spring pulls it down
(extended). The normal load on tyre $i$ is

$$
N_i = \max\!\left(0,\; N_{0,i} + F_{s,i} + F_{d,i}\right).
$$

**Implementation** (`src/sim.rs`, `process_wheels`):

```rust
let f_z = f_spring + f_damper;
let static_load = wheels[i].spec.static_load;
let normal_load = (static_load + f_z).max(0.0);
```

If $N_i=0$ the wheel lifts off the road: its tyre forces are zero and the HUD
draws a red **X** at that wheel and a red load bar. The right-hand panel draws
each strut as a side-view schematic: the chassis block moves with $d_i$, the
green/blue coil shows spring compression/extension, the damper rod and cylinder
show the dashpot, arrows show the signed spring (green) and damper (magenta)
forces, and the bar shows $N_i/N_{0,i}$.

**Implementation** (`src/scene.rs`, `draw_right_panel` suspension gauge):

```rust
// Each wheel row has its own gauge cell (coordinates are row-relative).
let neutral_top = ry + if compact { 12.0 } else { 14.0 };
let gbottom = ry + if compact { row_h - 9.0 } else { 46.0 };
let d_px = (-wstate.d * 90.0) as f32; // +d extension raises the chassis block
let travel = if compact { 5.0 } else { 6.5 };
let top = (neutral_top + d_px).clamp(ry + 4.5, neutral_top + travel);
let ratio_n = wstate.normal_load / wstate.spec.static_load.max(1.0);
let fill_h = ((gbottom - bar_top - 2.0) * (ratio_n / 1.6).clamp(0.0, 1.0)).max(0.0);
```

### 5.3 Suspension equations of motion

Newton's law for the three body modes is

$$
\begin{aligned}
m\ddot z &= \sum_i (F_{s,i}+F_{d,i}),\\
I_{\text{pitch}}\ddot p &= \sum_i a_i\,(F_{s,i}+F_{d,i}) + h_{cg}\sum_i F_{x,i}^{b},\\
I_{\text{roll}}\ddot\phi &= \sum_i b_i\,(F_{s,i}+F_{d,i}) + h_{cg}\sum_i F_{y,i}^{b}.
\end{aligned}
$$

**Implementation** (`src/sim.rs`, `process_wheels` + `integrate_suspension`):

```rust
// per wheel accumulation
agg.fz_sum += f_z;
agg.pitch_moment += pos.x * f_z;
agg.roll_moment += pos.y * f_z;
agg.tire_fx_sum += fx_body;
agg.tire_fy_sum += fy_body;

// body-mode accelerations and semi-implicit integration
let a_z = agg.fz_sum / spec.mass;
let a_pitch = (agg.pitch_moment + spec.h_cg * agg.tire_fx_sum) / spec.ipitch;
let a_roll = (agg.roll_moment + spec.h_cg * agg.tire_fy_sum) / spec.iroll;
*vz += a_z * dt; *z += *vz * dt;
*vpitch += a_pitch * dt; *pitch += *vpitch * dt;
*vroll += a_roll * dt; *roll += *vroll * dt;
*z = z.clamp(-0.5, 0.5);
*pitch = pitch.clamp(-0.25, 0.25);
*roll = roll.clamp(-0.25, 0.25);
```

The first term in each moment sums the torque of the vertical suspension forces
about the CoG (the 3-D cross product of §12.4 reduced to pitch and roll axes).
The $h_{cg}$ terms are the moments of the horizontal tyre forces acting at the
road, a distance $h_{cg}$ below the CoG: with
$\mathbf{r}=(0,0,-h_{cg})$,
$\mathbf{r}\times\mathbf{F}=(h_{cg}F_y,\,-h_{cg}F_x,\,0)$, and since our
positive pitch variable is nose-up ($p=-\psi_y$), the pitch equation picks up
$+h_{cg}\sum F_x$; roll picks up $+h_{cg}\sum F_y$. These terms are what make
the body dive under braking, squat under acceleration and roll in a turn.

Each mode is a damped harmonic oscillator. For example, with four equal
springs and an effective damping sum $C=\sum c_i$, the heave equation is

$$
m\ddot z + C\dot z + K z = 0,\qquad
K=\sum_i k_i,\qquad
\omega_n=\sqrt{\frac Km},\qquad
\zeta=\frac{C}{2\sqrt{mK}} .
$$

**Implementation** (parameters derived from the same `VehicleSpec` constants;
runtime integration uses `integrate_suspension`):

```rust
// K = sum of wheel spring_k values; C = sum of compression/rebound damping
// (the HUD/document tables use the average of damper_comp and damper_reb)
let omega_n = (k_sum / spec.mass).sqrt();
let zeta = c_sum / (2.0 * (spec.mass * k_sum).sqrt());
```

The characteristic equation $m\lambda^2+C\lambda+K=0$ and the three cases
$\zeta<1$ (underdamped), $\zeta=1$ (critically damped), $\zeta>1$ (overdamped)
are exactly the spring-mass system of **Stewart §17.3 *Applications of
Second-Order Differential Equations*** (see also §17.1 *Linear Equations*,
§9.1). For an underdamped mode the analytic solution is

$$
z(t)=e^{-\zeta\omega_n t}
\left(C_1\cos\omega_d t + C_2\sin\omega_d t\right),
\qquad
\omega_d=\omega_n\sqrt{1-\zeta^2},
$$

**Implementation** (the simulator does not use the closed form; it integrates
the same second-order ODE semi-implicitly):

```rust
// src/sim.rs — integrate_suspension
*vz += (agg.fz_sum / spec.mass) * dt;
*z += *vz * dt;
```

which explains the decaying oscillation visible in the HUD after a bump. Our
vehicles have $\omega_n/2\pi\approx 1.1$–$1.3\ \text{Hz}$ for heave and
$\zeta\approx 0.3$–$0.5$, i.e. underdamped road-car/bus/truck behaviour. The
self-test drops the body 30 mm and verifies the oscillation decays to zero
(see §13).

### 5.4 Weight transfer — what to look for

Under forward acceleration the longitudinal tyre forces at road level create a
nose-up moment, the front springs extend ($d_i>0$ at the front), the front
normal loads fall and the rear loads rise. Under braking the opposite happens:
the nose dives, front $N_i$ increases (up to ~100% grip utilisation in the
screenshots) and the rear unloads. In a left turn the lateral forces at road
level roll the body to the right: right-side springs compress ($d_i<0$), the
right outer wheels gain load and the left inner wheels lose load — one can
even lift an inner wheel in the truck.

These trends are visible in the per-wheel table. For a steady turn the
first-order estimate of lateral load transfer is
$\Delta N \approx m a_{\text{lat}} h_{cg}/\text{track}$, which is the
suspension-moment equation above evaluated at equilibrium
($\ddot\phi=0$). The self-test asserts the outer rear wheel has more load
than the inner rear wheel in a left turn.

**Implementation** (`src/sim.rs`, equilibrium condition in `integrate_suspension`):

```rust
// The roll moment balance is implicit in:
let a_roll = (agg.roll_moment + spec.h_cg * agg.tire_fy_sum) / spec.iroll;
// at steady state a_roll = 0:
// sum_i b_i * (F_s,i + F_d,i) = -h_cg * sum_i F_y,i^b
// for two sides at b = ±track/2 this gives ΔN ≈ m * a_lat * h_cg / track.
```

---


### 5.5 Articulated semi-trailer (fifth-wheel joint)

The semi truck adds a second planar rigid body — the trailer — coupled to the
tractor by an ideal revolute (pin) joint at the fifth wheel. This is the
classic **articulated vehicle** problem: the trailer has its own mass, yaw
inertia, suspension, tyres and brakes, and the joint transmits a two-component
force $\mathbf F$ that keeps the kingpin on the fifth wheel.

Let

* tractor: mass $m_1$, yaw inertia $I_{z1}$, pose $(x_1,y_1,\theta_1)$,
  body velocity $(u_1,v_1)$, yaw rate $\omega_1=\dot\theta_1$; fifth wheel at
  body position $\mathbf j_1=(a_j,0)=(-1.0,0)\ \text{m}$;
* trailer: mass $m_2$, inertia $I_{z2}$, pose $(x_2,y_2,\theta_2)$, body
  velocity $(u_2,v_2)$, yaw rate $\omega_2=\dot\theta_2$; kingpin at body
  position $\mathbf k_2=(k_x,0)=(4.2,0)\ \text{m}$.

The joint point is common to both bodies:

$$
\mathbf P=\mathbf C_1+R(\theta_1)\mathbf j_1
=\mathbf C_2+R(\theta_2)\mathbf k_2,
\qquad
\mathbf r_i=R(\theta_i)\{j_1\ \text{or}\ k_2\}.
$$

**Implementation** (`src/sim.rs`, `semi_joint_points` / `Vehicle::step`):

```rust
const SEMI_JOINT_X: f64 = -1.0;
const SEMI_KINGPIN_X: f64 = 4.2;
let joint = self.body_to_world(V2::new(SEMI_JOINT_X, 0.0));
let r1n = V2::new(SEMI_JOINT_X, 0.0).rotate(self.theta);
let r2n = V2::new(SEMI_KINGPIN_X, 0.0).rotate(tr.theta);
tr.x = joint.x - r2n.x;
tr.y = joint.y - r2n.y;
```

The articulation angle is

$$
\psi=\operatorname{wrap}(\theta_2-\theta_1),\qquad
\dot\psi=\omega_2-\omega_1 .
$$

**Implementation** (`src/sim.rs`, `Vehicle::step` semi branch):

```rust
tr.articulation = wrap_angle(tr.theta - self.theta);
tr.articulation_rate = tr.yaw_rate - self.yaw_rate;
```

The 2-D pin imposes two scalar constraints (the coincidence of the two
components of $\mathbf P$); the relative rotation $\psi$ is free. The
**articulation angle and joint force** are displayed in the HUD and drawn as a
pink arc and arrow at the pivot.

**Kinematic relation.** In body components the joint velocity on the tractor is
$\mathbf V_P=\mathbf V_1+\omega_1\hat{\mathbf z}\times\mathbf r_1$; the trailer
centre-of-mass velocity that satisfies the joint velocity constraint is

$$
\mathbf V_2=\mathbf V_P-\omega_2\hat{\mathbf z}\times\mathbf r_2 .
$$

**Implementation** (`src/sim.rs`, joint projection after integration):

```rust
let v1w = V2::new(self.u * ct1b - self.v * st1b,
                  self.u * st1b + self.v * ct1b);
let vp = v1w.add(yaw_rate_ccw(r1n).mul(self.yaw_rate));
let v2w = vp.sub(yaw_rate_ccw(r2n).mul(tr.yaw_rate));
let (s2, c2) = tr.theta.sin_cos();
tr.u = v2w.x * c2 + v2w.y * s2;
tr.v = -v2w.x * s2 + v2w.y * c2;
```

After integrating both bodies the renderer/physics enforces the constraint in
two steps: project the trailer so that
$\mathbf C_2=\mathbf P-R(\theta_2)\mathbf k_2$ (eliminating position drift),
and recompute $(u_2,v_2)$ from $\mathbf V_2$ (eliminating velocity drift). In
the self-test the kingpin gap stays at the floating-point round-off level
($3.6\times10^{-15}\ \text{m}$).

**Joint force solve.** Let $\mathbf F$ be the force exerted by the tractor on
the trailer at the pin, and let $(\mathbf F_1,M_1)$ and $(\mathbf F_2,M_2)$ be
the external tyre/drag forces and yaw moments on tractor and trailer. Then

$$
\begin{aligned}
\mathbf a_1&=\frac{\mathbf F_1+\mathbf F}{m_1}, &
\alpha_1&=\frac{M_1+\mathbf r_1\times\mathbf F}{I_{z1}},\\
\mathbf a_2&=\frac{\mathbf F_2-\mathbf F}{m_2}, &
\alpha_2&=\frac{M_2-\mathbf r_2\times\mathbf F}{I_{z2}} .
\end{aligned}
$$

**Implementation** (`src/sim.rs`, `Vehicle::step` semi branch):

```rust
let a1_w = f1.add(fj).mul(invm1);
let a2_w = f2.sub(fj).mul(invm2);
let alpha1 = (m_ext1 + r1.cross(fj)) * invi1;
let alpha2 = (m_ext2 - r2.cross(fj)) * invi2;
```

Requiring equal acceleration of the joint point,
$\mathbf a_1+\alpha_1\hat{\mathbf z}\times\mathbf r_1-\omega_1^2\mathbf r_1
=\mathbf a_2+\alpha_2\hat{\mathbf z}\times\mathbf r_2-\omega_2^2\mathbf r_2$,
and writing $\mathbf J_i=\hat{\mathbf z}\times\mathbf r_i$ (so that
$\mathbf r_i\times\mathbf F=\mathbf J_i\cdot\mathbf F$) gives a $2\times2$
linear system for $\mathbf F=(F_x,F_y)$:

$$
\begin{aligned}
\mathbf A\mathbf F&=\mathbf b,\\
\mathbf A&=\Big(\frac1{m_1}+\frac1{m_2}\Big)\mathbf I
+\frac1{I_{z1}}\mathbf J_1\mathbf J_1^{\mathsf T}
+\frac1{I_{z2}}\mathbf J_2\mathbf J_2^{\mathsf T},\\
\mathbf b&=-\Big[\frac{\mathbf F_1}{m_1}-\frac{\mathbf F_2}{m_2}
+\frac{M_1}{I_{z1}}\mathbf J_1-\frac{M_2}{I_{z2}}\mathbf J_2
-\omega_1^2\mathbf r_1+\omega_2^2\mathbf r_2\Big].
\end{aligned}
$$

**Implementation** (`src/sim.rs`, `Vehicle::step` semi branch):

```rust
let j1 = yaw_rate_ccw(r1); // J1 = z x r1
let j2 = yaw_rate_ccw(r2); // J2 = z x r2
let a00 = invm1 + invm2 + invi1 * j1.x * j1.x + invi2 * j2.x * j2.x;
let a01 = invi1 * j1.x * j1.y + invi2 * j2.x * j2.y;
let a11 = invm1 + invm2 + invi1 * j1.y * j1.y + invi2 * j2.y * j2.y;
let bx = -(f1.x * invm1 - f2.x * invm2 + m_ext1 * invi1 * j1.x
    - m_ext2 * invi2 * j2.x - w1sq * r1.x + w2sq * r2.x);
let by = -(f1.y * invm1 - f2.y * invm2 + m_ext1 * invi1 * j1.y
    - m_ext2 * invi2 * j2.y - w1sq * r1.y + w2sq * r2.y);
let det = a00 * a11 - a01 * a01;
let fj = V2::new((bx * a11 - a01 * by) / det, (a00 * by - bx * a01) / det);
```

This uses the same vector/moment algebra as §12.4, the matrix linear-system
solve of §12.5/§15.5 and the acceleration constraint is the differentiated
position constraint (§3.9 *Related Rates*, §13.4); the sim solves the $2\times2$
system in closed form at every 240 Hz step (`det = A00 A11 − A01²`). The
tractor and trailer are then integrated with their own $(\mathbf a_i,\alpha_i)$
and each keeps its own heave/pitch/roll suspension modes, tyre forces, normal
loads and wheel spin states.

**Static load share of the trailer.** The trailer is supported vertically at
the kingpin ($x_k=+4.2\ \text{m}$) and at its tandem-axle centroid
($x_a=-6.05\ \text{m}$), both relative to the trailer centre of mass. Vertical
force and pitch-moment equilibrium,

$$
N_{\text{axles}}+N_{\text{kingpin}}=m_2g,\qquad
x_a N_{\text{axles}}+x_k N_{\text{kingpin}}=0,
$$

**Implementation** (`src/sim.rs`, `build_trailer_spec` / `semi_trailer_axle_share`):

```rust
const SEMI_TRAILER_AXLE_X: f64 = -6.05;
fn semi_trailer_axle_share() -> f64 {
    SEMI_KINGPIN_X / (SEMI_KINGPIN_X - SEMI_TRAILER_AXLE_X)
}
fn semi_kingpin_load() -> f64 {
    SEMI_TRAILER_MASS * GRAVITY * (1.0 - semi_trailer_axle_share())
}
let axle_total = SEMI_TRAILER_MASS * GRAVITY * semi_trailer_axle_share();
apply_static_loads_with(&mut spec, axle_total, SEMI_TRAILER_AXLE_X * axle_total);
```

give

$$
N_{\text{axles}}=\frac{x_k}{x_k-x_a}m_2g
=\frac{4.2}{10.25}m_2g\approx0.410\,m_2g,
\qquad
N_{\text{kingpin}}=\frac{6.05}{10.25}m_2g\approx0.590\,m_2g .
$$

**Implementation** (`src/sim.rs`, numeric result):

```rust
// SEMI_KINGPIN_X = 4.2, SEMI_TRAILER_AXLE_X = -6.05
// share = 4.2 / (4.2 - (-6.05)) = 4.2 / 10.25 ≈ 0.40976
// axle_total = 16_000 * 9.81 * share ≈ 64_315 N over 4 wheels (16_079 N each)
// kingpin    = 16_000 * 9.81 * (1 - share) ≈ 92_645 N
```

For the 16 t trailer this is 64 315 N on the four tandem wheels
(16 079 N each) and 92 645 N carried by the tractor fifth wheel. The tractor's
own static axle loads then follow the general linear system of §5.1 with
$\sum N_i=m_1g+N_{\text{kingpin}}$ and
$\sum a_iN_i=a_jN_{\text{kingpin}}$, giving 30 363 N per front wheel,
28 054 N per R1 wheel and 27 145 N per R2 wheel. (Vertical load transfer
through the fifth wheel is quasi-static — included in $N_0$ — rather than a
dynamically coupled vertical joint mode.)

The trailer has its own four wheels (`T1L, T1R, T2L, T2R`) with tyres,
suspension springs/dampers, normal-load bars, brakes (3 800 N m each) and
lateral-acceleration arrows, so the right-hand telemetry panel shows all ten
wheels of the combination. Driving with full lock produces offtracking and a
measurable articulation angle; reversing a bend demonstrates jack-knifing.

## 6. Steering geometry (Ackermann)

The driver input $s\in[-1,1]$ commands a centre steer angle

$$
\delta^\star = s\,\min\!\left(\delta_{\max},\;
\arctan\!\left(\frac{a_{\text{lat,max}}L}{\max(v^2,1)}\right)\right),
$$

**Implementation** (`src/sim.rs`, `steering_limit` / `Vehicle::step`):

```rust
let speed2 = (self.speed() * self.speed()).max(1.0);
let limit = (self.spec.max_lat_accel * self.spec.wheelbase / speed2)
    .atan()
    .min(self.spec.max_steer);
let target = self.steer_input * limit;
let rate = if target.abs() < self.steer.abs() {
    self.spec.steer_rate * 1.4
} else {
    self.spec.steer_rate
};
self.steer = approach(self.steer, target, rate * dt);
```

where the second term limits steering at speed so that the kinematic lateral
acceleration $v^2\tan\delta/L$ stays below the vehicle's limit
(§3.9 *Related Rates*, §13.4). The steering angle moves toward $\delta^\star$
at a limited rate (`steer_rate`, returning to centre 1.4× faster): this is the
time integral of a bounded rate of change (§2.7 *Derivatives and Rate of
Change*, §5.4 *Net Change Theorem*).

Inside a turn with radius $R=L/\tan\delta$ (rear-axle centre geometry), the
inner and outer front wheels follow different circles. With front wheel $i$ at
lateral offset $b_i$:

$$
\delta_i = \operatorname{atan2}\!\left(\operatorname{sgn}(R)L,\;
\operatorname{sgn}(R)(R-b_i)\right),
$$

**Implementation** (`src/sim.rs`, `update_steer_angles`):

```rust
if !wheels[i].spec.steerable {
    wheels[i].steer = 0.0;
    continue;
}
let b = wheels[i].spec.pos.y;
let angle = if steer.abs() < 1e-5 {
    0.0
} else {
    let rc = wheelbase / steer.tan();            // R = L / tan(delta)
    let s = if rc >= 0.0 { 1.0 } else { -1.0 };
    (s * wheelbase).atan2(s * (rc - b))
};
wheels[i].steer = angle;
```

which is the usual Ackermann condition: for a left turn ($R>0$),
$\tan\delta_i = L/(R-b_i)$, so the inner (left, $b_i>0$) wheel steers more than
the outer wheel. The geometry of circular arcs, curvature $\kappa=1/R$ and the
relation between path speed, turn radius, yaw rate and lateral acceleration
($r=v/R$, $a_{\text{lat}}=v^2/R$) are developed in Stewart §13.3–13.4 and
§10.2/§10.3 (parametric curves and polar coordinates). The HUD prints the
individual front-wheel steer angles in the telemetry table.

---

## 7. Collisions

The vehicle body is approximated by a chain of circles along its centreline
(so that a car uses 5 circles, a bus 10, a truck 7 — see
`collision_offsets`/`collision_radius`). Each circle is tested against the four
arena walls, axis-aligned boxes (closest point) and circular obstacles. When
the penetration depth is $p$ along an outward normal $\mathbf n$, the centre of
mass is moved out by $0.45\,p$ per iteration (three iterations), a first-order
position correction based on the differential of the distance function
(§3.10).

**Implementation** (`src/sim.rs`, `resolve_collisions_body`):

```rust
const RESTITUTION: f64 = 0.12;
const FRICTION: f64 = 0.35;
for _iteration in 0..3 {
    // circle-vs-wall/box/circle -> (normal, contact, penetration)
    *x += normal.x * pen * 0.45;
    *y += normal.y * pen * 0.45;
    // ... impulse response below ...
}
```

The contact impulse is the standard rigid-body collision formula. Let
$\mathbf r$ be the arm from the CoG to the contact point, let
$\mathbf v_c=\mathbf V + r\,\hat{\mathbf z}\times\mathbf r$ be the contact
velocity, and $v_n=\mathbf v_c\cdot\mathbf n$ (negative when approaching).
Then the normal impulse $j$ and the updated velocities are

$$
j = -\frac{(1+e)\,v_n}{\dfrac1m + \dfrac{(\mathbf r\times\mathbf n)^2}{I_z}},
\qquad
\mathbf V^+ = \mathbf V^- + \frac{j}{m}\mathbf n,
\qquad
r^+ = r^- + \frac{\mathbf r\times(j\mathbf n)}{I_z},
$$

**Implementation** (`src/sim.rs`, `resolve_collisions_body`):

```rust
let restitution = 0.12;
let friction = 0.35;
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

    // Coulomb friction at the contact
    let vp2 = v_world.add(yaw_rate_ccw(arm).mul(yaw_rate_local));
    let vn2 = vp2.dot(normal);
    let vt = vp2.sub(normal.mul(vn2));
    let vt_len = vt.len();
    if vt_len > 1e-6 {
        let tangent = vt.mul(1.0 / vt_len);
        let rt = arm.cross(tangent);
        let denom_t = 1.0 / mass + rt * rt / izz;
        let jt = clamp(-vt_len / denom_t, -friction * j, friction * j);
        let imp_t = tangent.mul(jt);
        v_world = v_world.add(imp_t.mul(1.0 / mass));
        yaw_rate_local += arm.cross(imp_t) / izz;
    }
}
```

with restitution $e=0.12$. A Coulomb friction impulse along the contact
tangent $\mathbf t$ is clamped, $|j_t|\le\mu_c j$ with $\mu_c=0.35$, and
applied with the same angular term. This is the linear/angular momentum
impulse law built from the cross product and moment of inertia (§12.4; the
parallel-axis/area moment idea is §15.5). The impulse stops the car at walls
without sinking into them, and offset hits produce yaw rotation.

---

## 8. Numerical integration

### 8.1 Fixed-step semi-implicit Euler

Each physics step advances all states with $\Delta t = 1/240\ \text{s}$:

$$
v^{n+1}=v^{n}+\Delta t\,a(q^{n},v^{n}),\qquad
q^{n+1}=q^{n}+\Delta t\,v^{n+1}.
$$

**Implementation** (`src/sim.rs`, `Vehicle::step`; `src/main.rs`, accumulator):

```rust
// src/main.rs
const FIXED_DT: f64 = 1.0 / 240.0;
const SIM_STRETCH: usize = 4; // 240 Hz physics, 60 Hz frames

// src/sim.rs — single rigid body
let u_dot = self.ax + self.yaw_rate * self.v;
let v_dot = self.ay - self.yaw_rate * self.u;
self.u += u_dot * dt;
self.v += v_dot * dt;
self.yaw_rate += self.yaw_acc * dt;
let (st, ct) = self.theta.sin_cos();
self.x += (self.u * ct - self.v * st) * dt;
self.y += (self.u * st + self.v * ct) * dt;
self.theta = wrap_angle(self.theta + self.yaw_rate * dt);

// suspension modes (same pattern in integrate_suspension)
*vz += a_z * dt; *z += *vz * dt;
*vpitch += a_pitch * dt; *pitch += *vpitch * dt;
*vroll += a_roll * dt; *roll += *vroll * dt;
```

This is Euler's method from **Stewart §9.2 *Direction Fields and Euler's
Method***, with the small twist that positions/angles use the already-updated
velocities (semi-implicit/symplectic Euler), which avoids the energy growth of
explicit Euler on oscillators such as the suspension. The local truncation
error is $O(\Delta t^2)$ and the global error over a fixed time interval is
$O(\Delta t)$; the Taylor-series derivation of that error estimate is
§11.10 *Taylor and Maclaurin Series* / §11.11 *Applications of Taylor
Polynomials*. At 240 Hz the fastest suspension mode ($\omega_n\approx 8\
\text{rad/s}$, period $\approx0.8\ \text{s}$) is sampled ~190 times per period,
so the error is tiny. Simpson/trapezoid rules from §7.7 *Approximate
Integration* are higher-order alternatives; Euler is chosen here because the
control forces are re-evaluated at every sub-step and the cost is negligible.

The real-time loop uses an accumulator: elapsed wall time is added to a
counter, and whole $\Delta t$ steps are executed until the counter is
exhausted, so physics speed is independent of frame rate. The renderer draws
at the display's FIFO rate.

**Implementation** (`src/main.rs`, `App::update_and_render`):

```rust
let dt = (now - self.last_frame).as_secs_f64().min(0.1);
self.accumulator = (self.accumulator + dt).min(0.1);
while self.accumulator >= FIXED_DT {
    self.veh.step(FIXED_DT, input, &self.course);
    self.progress.update(&self.veh, &self.course, FIXED_DT);
    self.accumulator -= FIXED_DT;
}
```

### 8.2 Regularisation and clamping

* Slip speed floors $V_{\min}=2\ \text{m/s}$ keep tyre forces continuous at
  standstill.
* Wheel spin is integrated implicitly (§4.2).
* Normal loads, tyre forces and body angles are clamped to physically sensible
  ranges to protect against garbage from extreme collisions.
* A braked or handbraked vehicle below 0.04 m/s is snapped to rest to avoid
  asymptotic creep.

**Implementation**:

```rust
// src/sim.rs — tyre_forces / process_wheels / integrate_suspension / Vehicle::step
let v_ref = vx.abs().max(2.0);
let normal_load = (static_load + f_z).max(0.0);
let f_max = spec.mu * normal_load;          // friction-circle cap
*z = z.clamp(-0.5, 0.5);                    // heave (m)
*pitch = pitch.clamp(-0.25, 0.25);          // pitch (rad)
*roll = roll.clamp(-0.25, 0.25);            // roll (rad)
// standstill snap:
if self.speed() < 0.04 && self.throttle.abs() < 0.01
    && (self.brake > 0.05 || self.handbrake)
{
    self.u = 0.0; self.v = 0.0; self.yaw_rate = 0.0;
    for w in &mut self.wheels { w.omega = 0.0; }
}
```

### 8.3 Checkpoints and timer

A checkpoint is cleared when
$(x-x_c)^2+(y-y_c)^2 \le r_c^2$, i.e. when the point lies in a circle
(Stewart §10.3 / analytic geometry of circles). The lap time is the integral
of the rate $1$ over time, simply accumulated as $t \leftarrow t+\Delta t$
(§5.4 *Net Change Theorem*).

**Implementation** (`src/sim.rs`, `Progress::update`):

```rust
self.lap_time += dt;
self.cp_flash = (self.cp_flash - dt).max(0.0);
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
    }
}
```

---

## 9. Rendering mathematics

The renderer is deliberately minimal: the CPU tessellates every primitive into
coloured triangles in screen pixels and the GPU draws one vertex buffer.

* **World → screen** for camera $(c_x,c_y)$ and scale $s$ (pixels per metre):

  $$
  s_x = c_x^{\text{px}} + (X-c_x)s,\qquad
  s_y = c_y^{\text{px}} - (Y-c_y)s .
  $$

  **Implementation** (`src/scene.rs`, `View::ws`; `src/canvas.rs`, `Canvas::push`):

  ```rust
  // View::ws
  (self.cx + (p.x - self.wx) as f32 * self.scale,
   self.cy - (p.y - self.wy) as f32 * self.scale)
  // Canvas::push -> Vulkan NDC (y = -1 at the top of the image)
  let nx = x / self.w * 2.0 - 1.0;
  let ny = y / self.h * 2.0 - 1.0;
  ```

  The minus sign flips the world's north-up $Y$ axis to the screen's down $y$
  axis. Vulkan clip space is then
  $n_x = 2s_x/W - 1$, $n_y = 2s_y/H - 1$ (Vulkan's NDC has $y=-1$ at the top,
  unlike OpenGL).

* **Follow camera**: the camera centre follows the vehicle with exponential
  smoothing,

  $$
  c \leftarrow c + (c_{\text{target}}-c)\left(1-e^{-k\Delta t}\right),\quad k=7\ \text{s}^{-1},
  $$

  **Implementation** (`src/scene.rs`, `compute_view`):

  ```rust
  // target: single body uses velocity look-ahead; semi uses the centre of the
  // combined tractor + trailer bounding box:
  let (tx, ty) = (veh.x + veh.u * 0.35, veh.y + veh.v * 0.35);
  // clamp target so arena edges stay on screen:
  tx = tx.clamp(-half_x + half_vis_x, half_x - half_vis_x);
  ty = ty.clamp(-half_y + half_vis_y, half_y - half_vis_y);
  if !ui.initialised {
      ui.cam_x = tx; ui.cam_y = ty; ui.initialised = true;
  } else {
      let k = 1.0 - (-dt * 7.0).exp();
      ui.cam_x += (tx - ui.cam_x) * k as f64;
      ui.cam_y += (ty - ui.cam_y) * k as f64;
  }
  // fit view:
  let s = ((av_w - 24.0) / (2.0 * half_x as f32))
      .min((av_h - 24.0) / (2.0 * half_y as f32))
      .max(2.0);
  ```

  which is the exact solution of the first-order linear ODE
  $\dot c = k(c_{\text{target}}-c)$ (Stewart §9.1, §9.5 *Linear Equations*,
  §3.8 *Exponential Growth and Decay*). The camera is clamped so the arena
  edges stay on screen.

* **Circles, arcs and springs**: circles are regular $n$-gons; the polygon
  area $\tfrac n2 r^2\sin(2\pi/n)\to\pi r^2$ as $n\to\infty$ (limits §2.3,
  polar area §10.4), and arc length/parametric drawing of coils and dashes
  uses the arc-length ideas of §8.1/§10.4. Text is a 5×7 bitmap font expanded
  into pixel quads.

  **Implementation** (`src/canvas.rs`, `circle` / `spring` / `text_raw`):

  ```rust
  let n = segments.max(3);
  let mut prev = (cx + r, cy);
  for i in 1..=n {
      let a = std::f32::consts::TAU * i as f32 / n as f32;
      let p = (cx + r * a.cos(), cy + r * a.sin());
      self.tri((cx, cy), prev, p, col);
      prev = p;
  }
  // spring(): zig-zag polyline with n = round(coils * 2) points between a and b
  ```

* **Force arrows**: every arrow is a scaled vector
  $\mathbf{p}_{\text{tip}} = \mathbf{p}_{\text{hub}} + k_F\,\mathbf{F}$
  (Stewart §12.2 *Vectors*). World-space reference lengths make arrows scale
  consistently with camera zoom:

  $$
  k_F = \frac{1.9s}{\overline{N_0}},\qquad
  k_{a} = 0.35s,\qquad
  k_{V} = 0.20s,\qquad
  k_{J} = \frac{3.5s}{100\,000\ \text{N}},
  $$

  where $s$ is pixels per metre and $\overline{N_0}$ is the average static
  wheel load over tractor + trailer wheels. The same $k_a$ scale draws the red
  lateral-acceleration arrows (per wheel and CoG) and the lime-green
  longitudinal-acceleration arrow (`ax`) at the CoG; locked wheels get a red
  ring and red label (the rotation arc is suppressed while locked). World arrows
  and arcs are drawn with a dark outline underlay for contrast.

  **Implementation** (`src/scene.rs`, `force_px_per_n` / `draw_wheel_force_arrows` / `draw_cg_vectors`):

  ```rust
  // force vectors (tyre FX/FY): average static load = 1.9 m arrow
  let px_per_n = 1.9 * view.scale as f64 / avg_static_load;
  let tip = (hub.0 + f_world.x * px_per_n,
             hub.1 - f_world.y * px_per_n);
  // acceleration: 0.35 m per m/s^2 (red lateral, lime-green longitudinal at CoG)
  let accel_px = 0.35 * view.scale as f64;
  let along_tip = (cg.0 + (heading.x * veh.ax * accel_px) as f32,
                   cg.1 - (heading.y * veh.ax * accel_px) as f32);
  let vel_px = 0.20 * view.scale as f64;
  // fifth-wheel joint: 100 kN = 3.5 m; 5th-wheel heading rays = 2.8 m
  let joint_scale = 3.5 * view.scale as f64 / 100_000.0;
  // wheel labels are hidden in fit view or when scale < 12.5;
  // joint label is hidden below scale 10.5.
  ```

  Torque arrows are arcs drawn with an arrowhead; their sweep is proportional
  to the applied drive/brake torque (`span = 0.9 + 2.0 * |T_drive|/T_max` for
  drive, `0.7 + 1.7 * T_brake/T_max` for brake).

* **Suspension gauge**: each wheel row draws a side-view coil/dashpot inside
  its own cell. The gauge displacement is clamped to the row travel:

  $$
  \Delta y_{\text{px}} = -90\,d_i,\qquad
  y_{\text{top}} = \operatorname{clamp}\!\left(y_{\text{neutral}}+\Delta y_{\text{px}},
  \;y_{\text{row}}+4.5,\;y_{\text{neutral}}+\text{travel}\right),
  $$

  **Implementation** (`src/scene.rs`, `draw_right_panel`; see §5.2 for code):
  the chassis block moves with $y_{\text{top}}$, the spring spans from
  $y_{\text{top}}$ to the fixed bottom mount, the damper rod enters the
  cylinder at the bottom, and the normal-load bar fills by
  $N_i/(1.6N_0)$ of its height.

* **Telemetry strip charts**: 20 Hz samples (maximum 240 samples = 12 s) are
  kept in `Vehicle::history` and render speed, steering, lateral acceleration,
  load transfer (`load_min`/`load_max`) and grip utilisation.

  **Implementation** (`src/sim.rs`, `record_telemetry`; `src/scene.rs`, `draw_history_chart` / `draw_load_grip_chart`):

  ```rust
  // src/sim.rs — 20 Hz sampling
  self.history_timer += dt;
  if self.history_timer < 0.05 { return; }
  self.history_timer = 0.0;
  // push TelemSample { speed, ay, steer, load_min, load_max, grip_max }
  if self.history.len() > 240 { self.history.remove(0); }

  // src/scene.rs — normalised plotting
  let vmax = (max_speed * 1.15).max(2.0);
  let amax = (max_abs_ay * 1.15).max(1.0);
  let y_speed = py + ph * (1.0 - (speed / vmax).clamp(0.0, 1.0));
  let y_steer = mid - (steer / max_steer).clamp(-1.0, 1.0) * ph * 0.42;
  let y_ay = mid - (ay / amax).clamp(-1.0, 1.0) * ph * 0.42;
  let y_load = py + ph * (1.0 - (load_ratio / 2.0).clamp(0.0, 1.0));
  ```

* **Alpha blending**: semi-transparent panels and force overlays are composited
  with $C_{\text{out}}=\alpha C_{\text{src}}+(1-\alpha)C_{\text{dst}}$, a
  convex combination / weighted average (Stewart §6.5 *Average Value of a
  Function*, §15.5).

  **Implementation** (`src/vk.rs`, `create_pipeline`):

  ```rust
  .blend_enable(true)
  .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
  .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
  .color_blend_op(vk::BlendOp::ADD)
  ```

---

## 10. Vulkan rendering pipeline (ash)

The game links only against `ash` (Vulkan bindings) and `winit` (window and
input); there is no `wgpu`/`vulkano`/`egui` layer.

1. `ash::Entry::load()`, instance with `VK_KHR_surface` +
   `VK_KHR_wayland_surface` (or X11/XCB surface extensions), a `VkSurfaceKHR`
   created from winit's raw window handles.
2. Pick a physical device with a graphics+present queue; create one logical
   device and one queue.
3. Swapchain (`VK_KHR_swapchain`), FIFO present mode, UNORM colour format,
   **4× MSAA** when supported (single-sample fallback otherwise). The render
   pass has one multisampled colour attachment resolved to the swapchain image,
   one graphics pipeline with blending and dynamic viewport/scissor.
4. One triangle-list pipeline; vertex format is `vec2 pos + vec4 colour`.
   The two SPIR-V 1.0 shaders are hand-assembled in `src/spv.rs` (pass-through
   vertex transform and colour copy), so no GLSL compiler is required at build
   time.
5. Per-frame persistently mapped host-visible vertex buffers (two frames in
   flight), command buffers, semaphores and fences; swapchain recreation before
   rendering on resize (`WindowVk::prepare`).
6. A headless offscreen path (`--headless`) renders through the same MSAA
   pipeline into a resolved `R8G8B8A8_UNORM` image with transfer-source usage,
   copies it to a staging buffer and writes a binary PPM, used to generate the
   screenshots in `docs/` and for automated visual testing with Mesa lavapipe.

**Implementation** (`src/vk.rs`, `choose_sample_count` / `create_render_pass` / `create_pipeline`):

```rust
// query 4x MSAA for the chosen colour format; fall back to 2x / 1x
for sc in [vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_2] {
    if props.limits.framebuffer_color_sample_counts.contains(sc) { /* check format */ }
}
// render pass: MSAA attachment 0 + resolve attachment 1 when samples > 1
subpass = subpass.resolve_attachments(slice::from_ref(&resolve_ref));
// pipeline
.rasterization_samples(samples)
// swapchain rebuild before rendering a resized frame
pub fn prepare(&mut self, width: u32, height: u32) -> Result<(), String> {
    if self.needs_recreate { self.recreate_swapchain(width, height)?; }
    Ok(())
}
```

---

## 11. Where the mathematics lives in the code

| Code | Mathematics | Stewart *Calculus* |
|---|---|---|
| `sim.rs` `V2`, transforms | vectors, rotation matrices, dot/cross products | §12.2–12.4, §10.3 |
| `sim.rs` `step` wheel kinematics | rigid-body velocity $\mathbf v+\boldsymbol\omega\times\mathbf r$ | §13.4, §10.2 |
| `sim.rs` `a_lat` | normal acceleration $\kappa v^2$, rotating-frame terms | §13.3–13.4, §3.9 |
| `sim.rs` chassis ODE | Newton's law in rotating frame, $O(\Delta t)$ Euler | §9.1–9.2, §13.4 |
| `sim.rs` `tyre_raw` | saturating tanh tyre, friction circle constraint | §3.11, §9.4, §14.8, §4.7 |
| `sim.rs` implicit $\omega$ update | partial derivative / linearisation / tangent line | §14.3–14.4, §3.10, §4.9 |
| `sim.rs` `apply_static_loads` | moment balance linear system, centre of mass | §8.3, §15.5, §6.5 |
| `sim.rs` suspension block | damped harmonic oscillator, small-angle expansion | §17.1, §17.3, §14.4 |
| `sim.rs` `update_steer_angles` | Ackermann geometry, related rates | §3.9, §10.2, §13.3 |
| `sim.rs` drag | quadratic drag, dot product, work/power | §3.7, §12.3, §8.3, §6.4 |
| `sim.rs` `resolve_collisions` | impulse, cross-product moment, differential correction | §12.4, §15.5, §3.10 |
| `sim.rs` semi joint solve | pin constraint, $2\times2$ linear system, articulation kinematics | §10.2, §12.4–12.5, §13.4, §15.5, §3.9 |
| `main.rs` accumulator | Euler's method, numerical error | §9.2, §7.7, §11.10 |
| `scene.rs` camera, arrows, gauges, charts | world→screen transform, ODE smoothing, world-scaled vectors, suspension travel clamp, strip charts | §9.5, §3.8, §12.2, §10.4, §8.1 |
| `scene.rs` alpha blending | weighted average | §6.5, §15.5 |
| `vk.rs`, `spv.rs` | linear algebra of projections, 4× MSAA pipeline, resolve | §12.2, §10.3 |

---

## 12. Vehicle parameters

All values are SI units. `N0` is static load per wheel from §5.1.

| Parameter | Car | Bus | Truck |
|---|---:|---:|---:|
| mass $m$ (kg) | 1500 | 12 500 | 18 000 |
| $I_z$ (kg m²) | 2400 | 140 000 | 145 000 |
| $I_{\text{pitch}}$ (kg m²) | 2600 | 160 000 | 150 000 |
| $I_{\text{roll}}$ (kg m²) | 620 | 16 800 | 23 000 |
| CoG height $h_{cg}$ (m) | 0.55 | 1.35 | 1.45 |
| length × width (m) | 4.4 × 1.8 | 12.0 × 2.55 | 9.6 × 2.55 |
| wheelbase $L$ (m) | 2.7 | 6.0 | 5.9 |
| wheels | 4 (FL FR RL RR) | 4 | 6 (FL FR + tandem rear) |
| axle positions $a_i$ (m) | +1.10, −1.60 | ±3.00 | +3.40, −1.80, −3.20 |
| half track $b_i$ (m) | 0.78 | 1.03 | 1.05 |
| wheel radius $R$ (m) | 0.32 | 0.50 | 0.50 |
| wheel inertia $I_w$ (kg m²) | 1.2 | 14 | 16 |
| spring $k$ per wheel (N/m) | 23 000 | 190 000 | 230 000 |
| damper comp / reb (N s/m) | 1500 / 2200 | 20 000 / 28 000 | 22 000 / 30 000 |
| friction $\mu$ | 1.05 | 0.92 | 0.90 |
| $k_\kappa$ / $k_\alpha$ | 9.0 / 8.0 | 8.5 / 7.5 | 8.5 / 7.5 |
| max steer (rad) | 0.56 (32°) | 0.50 (29°) | 0.52 (30°) |
| lat. accel limit (g) | 0.78 | 0.42 | 0.38 |
| drive torque per driven wheel (N m) | 1400 (rear) | 9500 (rear) | 7200 (4 rear) |
| brake torque per wheel (N m) | 1750 front / 1100 rear | 7800 / 6200 | 9000 / 5200 |
| handbrake torque per rear wheel (N m) | 3200 | 45 000 | 40 000 |
| drag coeff $c_d$ (N s²/m²) | 0.42 | 2.7 | 3.0 |
| $v_{\max}$ / $v_{\text{reverse}}$ (m/s) | 48 / 9 | 27 / 6 | 28 / 6 |
| static load $N_0$ per wheel (N) | 4360 front, 2998 rear | 30 656 each | 37 088 front, 26 964 / 24 238 tandem |

Derived heave natural frequency and damping ratio (using the average of
compression/rebound damping):

| | Car | Bus | Truck |
|---|---:|---:|---:|
| $\omega_n=\sqrt{\sum k/m}$ (rad/s) | 7.83 | 7.80 | 7.15 |
| $f_n$ (Hz) | 1.25 | 1.24 | 1.14 |
| $\zeta$ | 0.31 | 0.49 | 0.40 |

Semi truck parameters (tractor + trailer; see §5.5 for the joint geometry and
static load share):

| Parameter | Tractor | Trailer |
|---|---:|---:|
| mass $m$ (kg) | 8 000 | 16 000 |
| $I_z$ (kg m²) | 34 000 | 230 000 |
| $I_{\text{pitch}}$ (kg m²) | 34 000 | 250 000 |
| $I_{\text{roll}}$ (kg m²) | 10 000 | 22 000 |
| CoG height $h_{cg}$ (m) | 1.25 | 1.60 |
| length × width (m) | 6.4 × 2.5 | 13.5 × 2.55 |
| wheelbase $L$ (m) / pin geometry | 3.95; fifth wheel $a_j=-1.0$ | kingpin $k_x=+4.2$; axle centroid $-6.05$ |
| wheels | 6 (FL FR + tandem rear R1/R2) | 4 (T1L T1R T2L T2R) |
| axle positions $a_i$ (m) | +2.00, −1.30, −2.60 | −5.40, −6.70 |
| half track $b_i$ (m) | 1.05 | 1.05 |
| wheel radius $R$ (m) | 0.52 | 0.50 |
| wheel inertia $I_w$ (kg m²) | 16 | 18 |
| spring $k$ per wheel (N/m) | 140 000 | 180 000 |
| damper comp / reb (N s/m) | 11 000 / 15 000 | 14 000 / 19 000 |
| friction $\mu$ | 0.90 | 0.90 |
| $k_\kappa$ / $k_\alpha$ | 8.5 / 7.5 | 8.5 / 7.5 |
| max steer (rad) | 0.55 (31.5°) | 0 (not steered) |
| lat. accel limit (g) | 0.36 | 0.36 |
| drive torque per driven wheel (N m) | 7500 (4 rear wheels) | 0 |
| brake torque per wheel (N m) | 7000 front / 5200 rear | 3800 each |
| handbrake torque per rear wheel (N m) | 45 000 | 0 |
| drag coeff $c_d$ (N s²/m²) | 3.2 | 0.8 |
| $v_{\max}$ / $v_{\text{reverse}}$ (m/s) | 26 / 5 | 26 / 5 |
| static load $N_0$ per wheel (N) | 30 363 front, 28 054 R1, 27 145 R2 | 16 079 each |
| joint / kingpin load (N) | carries 92 645 on fifth wheel | trailer axles carry 64 315 total |

For the semi, the tractor heave mode has $\omega_n=\sqrt{6\cdot140000/8000}
\approx10.25\ \text{rad/s}$ (1.63 Hz), $\zeta\approx0.48$; the trailer has
$\omega_n=\sqrt{4\cdot180000/16000}\approx6.71\ \text{rad/s}$ (1.07 Hz),
$\zeta\approx0.31$ (both underdamped).

---

## 13. Verification (`mathcar --selftest`)

The self-test runs in an empty open arena and checks static equilibrium,
acceleration, braking, cornering/load transfer, damping decay, reverse,
handbrake locking, semi-truck joint articulation / kingpin constraint and a wall
collision impulse. Representative output:

```
=== SPORT SEDAN (CAR) ===
  mass 1500 kg, N0 sum 14715 N (mg = 14715 N), pitch moment -0.00 N m
  full throttle 5 s: 70.3 km/h (19.52 m/s), pitch +0.85 deg
    loads: FL=3904 FR=3904 RL=3454 RR=3454
  braking 20 m/s -> 0: stop time 2.11 s, nose-down pitch peak 3.52 deg
  left turn 3 s: v 12.67 m/s, yaw rate +0.542 rad/s,
                 a_lat +6.84 m/s^2 (0.70 g), roll 5.77 deg
    FL N= 2494 Fy=+1852 ...   FR N= 6109 Fy=+4334 ...
    RL N= 1249 Fy= +862 ...   RR N= 4864 Fy=+3207 ...
  heave ring-down from -30 mm: residual 0.00 mm
  reverse 3 s: u=-5.39 m/s
  handbrake turn 2 s: rear wheels locked=true, max yaw rate 1.06 rad/s
=== CITY BUS (BUS) === ... left turn a_lat 3.99 m/s^2 (0.41 g), roll 4.78 deg ...
=== BOX TRUCK (TRUCK) === ... left turn a_lat 3.54 m/s^2 (0.36 g), roll 3.48 deg ...
=== SEMI TRUCK (SEMI) ===
  tractor mass 8000 kg + trailer mass 16000 kg; N0 sum tractor 171125 N
  + trailer 64315 N = 235440 N (combined mg = 235440 N); kingpin load 92645 N
  full throttle 5 s: 29.8 km/h (8.29 m/s), pitch +0.79 deg
  braking 20 m/s -> 0: stop time 5.23 s, nose-down pitch peak 1.89 deg
  left turn 3 s: v 12.10 m/s, a_lat +3.14 m/s^2 (0.32 g), roll 4.23 deg
    trailer: roll +2.26 deg, articulation -11.2 deg, joint force 29619 N
  reverse 3 s: u=-2.32 m/s
  handbrake turn 2 s: rear wheels locked=true, max yaw rate 0.40 rad/s
  semi joint 4 s: max articulation 21.1 deg, kingpin gap 3.55e-15 m,
                  peak joint force 29211 N, trailer roll 2.17 deg
  semi straight pull 3 s: v 4.2 m/s, max articulation 0.0000 deg,
                          trailer tracks straight=true
  wall collision: body front -6.00 vs wall face -6.00, collisions 2, speed 0.00
SELFTEST PASSED
```

What the numbers demonstrate:

* static loads sum to $mg$ with zero pitching moment (§5.1),
* acceleration unloads the front axle and loads the rear (§5.3),
* braking reaches ~0.97 g average and dives the nose (pitch peak 3.52°),
* the left turn produces $a_{\text{lat}}\approx0.70\,g$ for the car and loads
  the outer wheels roughly 5× the inner ones,
* the suspension decay matches the underdamped $\zeta<1$ solution,
* reverse works, the handbrake locks the rear wheels, and collision impulses
  stop the vehicle exactly at the wall face,
* the semi's static tractor + trailer loads sum to the combined weight with the
  92 645 N kingpin load included, the straight pull keeps articulation at
  0.0000°, and a steady turn produces ~21° of articulation with the kingpin
  staying on the fifth wheel to 3.55e-15 m while the joint force reaches
  ~29 kN.

The headless renderer was also checked on Mesa's `llvmpipe` software Vulkan
driver and the windowed path under KWin/Wayland with real arrow-key input
(`MATHCAR_DEVICE=cpu` selects the CPU device; otherwise the fastest discrete
GPU is preferred).

---

## 14. Limitations and possible extensions

* The chassis is a planar rigid body; the vertical suspension modes are
  linearised about equilibrium (small $z,p,\phi$) and unsprung wheel mass is
  neglected.
* The tyre model is a smooth combined-slip approximation, not a measured
  Pacejka Magic Formula; no load-sensitive $\mu(N)$, camber or temperature.
* No gearbox/engine inertia, differential or traction control; drive torque is
  distributed equally among driven wheels.
* Collisions use a circle-chain hull with linear impulse response; no damage
  or deformation.
* The semi fifth wheel is an ideal planar pin: no backlash, kingpin friction,
  vertical/dynamic coupler load transfer, trailer air-brake/ABS logic or
  trailer body twist; the constraint is enforced by projection after each
  integrator step.
* Possible extensions using the same calculus toolkit: integrate work/energy
  over a lap (Stewart §6.4, §8.3), fit a Pacejka curve to data (least
  squares / optimization, §4.7, §14.7), solve the friction allocation with
  Lagrange multipliers (§14.8), or replace Euler with RK4/Simpson-based
  integration (§7.7, §9.2) and compare errors.
