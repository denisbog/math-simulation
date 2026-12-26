# MathCar — a Vulkan car-dynamics simulator

A small simulation game for exploring the calculus and mechanics behind driving.
You steer a **sports car**, a **city bus**, a **box truck** or an articulated
**semi truck** (tractor + tandem-axle trailer joined at the fifth wheel) around
a top-down arena with obstacles and checkpoints using the **arrow keys**, while
the HUD shows the forces at every wheel:

* engine and brake **torque** per wheel (numeric + curved arrows),
* **longitudinal and lateral tyre friction** (orange / cyan force arrows),
* **lateral acceleration** at every wheel and at the centre of mass (red arrows),
  plus **longitudinal acceleration** at the centre of mass (lime-green arrow),
* **suspension spring force** (green) and **damper compression/rebound force**
  (magenta) per wheel, with a live side-view coil/dashpot gauge and normal-load
  bars (red bar / X = wheel lift-off),
* **semi-truck fifth-wheel joint**: articulation angle, joint force arrow and
  arc, kingpin gap check, trailer roll and per-wheel trailer forces,
* normal load, grip-circle utilisation, slip angle, yaw rate, roll/pitch/heave,
  lap timer and minimap,
* **live telemetry strip charts** for speed/steer/lateral acceleration and
  per-wheel load transfer / grip utilisation.

Rendering is **Vulkan via `ash`** (no `wgpu`, `vulkano` or `egui`), and all
shapes (boxes, circles, lines, springs, arrows and a 5×7 bitmap font) are
tessellated on the CPU each frame.

The full mathematical derivation, with references to James Stewart's
*Calculus* chapters, is in **[MATH.md](MATH.md)**, with a typeset Typst
version in **[MATH.typ](MATH.typ)** (compiled to `MATH.pdf` with
`typst compile MATH.typ MATH.pdf`).

![Car cornering](docs/car_cornering.png)

![Car braking](docs/car_braking.png)

| Bus | Truck |
|---|---|
| ![Bus](docs/bus_cornering.png) | ![Truck](docs/truck_cornering.png) |

![Semi truck articulating at the fifth wheel](docs/semi_truck.png)

![Whole arena](docs/arena_fit.png)

---

## Build and run

### Requirements

* Rust (edition 2024; tested with `rustc 1.103`), Cargo
* Vulkan loader/ICD (tested with Intel Iris Xe on Wayland and Mesa `llvmpipe`
  software Vulkan; NVIDIA/AMD/other Vulkan drivers should work as well)
* A Wayland or X11 desktop; the window uses `winit` 0.30 with `ash` 0.38
* No GLSL compiler is needed — the tiny vertex/fragment shaders are SPIR-V
  assembled in `src/spv.rs`.

On openSUSE install `rust`/`cargo` (or use `rustup`), `vulkan-loader`,
`vulkan-tools` and Mesa (`libvulkan_lvp` for the software fallback). On
Debian/Ubuntu: `cargo rustc vulkan-tools mesa-vulkan-drivers`.

### Windowed game

```bash
cargo run --release
# or, after building:
./target/release/mathcar
```

Useful options:

```bash
./target/release/mathcar --vehicle semi      # start in the semi truck (car / bus / truck / semi)
./target/release/mathcar --demo              # scripted autopilot (left-hand circles + braking)
./target/release/mathcar --fit               # start with the whole arena in view
MATHCAR_DEVICE=cpu ./target/release/mathcar  # force Mesa llvmpipe / CPU Vulkan
MATHCAR_DEVICE=gpu ./target/release/mathcar  # force a hardware GPU
```

### Controls

| Key | Action |
|---|---|
| ↑ | throttle (forward drive torque) |
| ↓ | brake while rolling forward; once (nearly) stopped, reverse |
| ← / → | steer left / right (speed-limited Ackermann steering) |
| Space | handbrake (locks the rear wheels — try it mid-turn) |
| 1 / 2 / 3 / 4 / V | switch Car / Bus / Truck / Semi |
| R | reset vehicle and lap |
| F | toggle whole-arena fit view / follow camera |
| + / − or mouse wheel | zoom |
| T | toggle driving trail |
| L | toggle force overlay |
| P | pause |
| H | toggle scripted demo autopilot |
| Esc | quit |

**Goal:** drive through the numbered checkpoint rings 1 → 8 in order. Each gate
has a 4 m radius; the next gate is highlighted pulsing green and the lap timer
records your time.

### Telemetry / overlay legend

| Colour | Meaning |
|---|---|
| Orange arrow (from hub) | Longitudinal tyre force `FX` (body frame) |
| Cyan arrow (from hub) | Lateral tyre force `FY` (body frame) |
| Red arrow (slightly ahead of hub) | Lateral acceleration at that wheel (`ALAT`) |
| Red arrow at CoG (slightly behind CG) | Lateral acceleration at the centre of mass |
| Lime-green arrow at CoG | Longitudinal acceleration (`A_LONG`, braking/acceleration) |
| Yellow arc arrow | Drive torque applied to the wheel |
| Red arc arrow | Brake torque opposing wheel rotation |
| Red wheel ring + red label | Wheel locked by brakes / handbrake (`ω ≈ 0` with brake torque) |
| Green coil / arrow (right panel) | Suspension spring force (`SPR`) on the body, up is positive |
| Magenta dashpot / arrow (right panel) | Damper force (`DAM`) on the body, up is positive |
| Blue vertical bar (right panel) | Normal load `N` relative to static load `N0` (red = wheel lifted) |
| Cyan ring at hub | Normal-load indicator (shrinks/red X when unloaded) |
| White arrow at CoG | Chassis velocity |
| `GRIP %` | Tyre force magnitude divided by `μN` (friction-circle usage) |
| Pink arc + arrow at pivot (semi) | Fifth-wheel joint force on the trailer (`JOINT ... KN`) and articulation angle `ARTIC` |

Special cases to try: floor the throttle from rest (rear squat, front unload),
brake hard in a straight line (nose dive, front overload, dampers spike), hold
full lock in a circle (outer wheels gain load, dampers settle), then tap Space
with steering held (rear wheels lock, the car slides and rotates). Switch to the
semi truck (`4`) and hold lock to watch the trailer articulate and off-track
behind the tractor, with the pink joint force solving on every physics step;
try reversing a bend to see the trailer jack-knife.

### Physics self-test

```bash
cargo run --release -- --selftest
```

It runs in an empty arena and verifies, for all four vehicles: static load
equilibrium (including the semi's kingpin/axle share), acceleration and rear
load transfer, braking distance / pitch, steady left turn lateral acceleration
and roll load transfer, suspension ring-down, reverse, handbrake wheel lock,
semi articulation/kingpin constraint and straight-line tracking, and a wall
collision impulse. Output ends with `SELFTEST PASSED`.

### Headless rendering (Vulkan offscreen → PPM)

The headless mode computes a deterministic scripted demo and renders the final
frame through the same Vulkan pipeline into an offscreen image, then writes a
binary PPM (no window or compositor needed):

```bash
./target/release/mathcar --headless --out /tmp/car.ppm --frames 210 --demo --vehicle car
magick /tmp/car.ppm /tmp/car.png     # or: convert /tmp/car.ppm /tmp/car.png
```

Options: `--frames N` (60 Hz frames simulated, 4 physics steps per frame),
`--vehicle car|bus|truck|semi`, `--demo` (otherwise idle), `--fit`,
`--no-forces`, `--zoom S`, `--width W --height H`.
This is how the screenshots in `docs/` were generated (`frames 210` = 3.5 s
car cornering / semi truck articulation, `312` = 5.2 s braking, `228` =
bus/truck cornering, `fit` = whole arena).

---

## Project layout

| File | Purpose |
|---|---|
| `src/sim.rs` | Vehicle specs (car/bus/truck/semi tractor + trailer), tyre model, wheel spin, suspension, fifth-wheel joint constraint solve, collision impulses, course/checkpoints, scripted demo input |
| `src/scene.rs` | World/camera transform, vehicle/obstacle drawing, force arrows, springs, torques, both HUD panels, minimap, strip charts |
| `src/canvas.rs` | Triangle tessellator: rects, rounded rects, circles, rings, arcs, arrows, springs, bitmap text |
| `src/font.rs` | 5×7 bitmap font table |
| `src/vk.rs` | Raw `ash` Vulkan backend: instance/surface/device/swapchain, render pass, pipeline, sync, per-frame mapped vertex buffers, offscreen PPM path |
| `src/spv.rs` | Hand-assembled SPIR-V 1.0 pass-through shaders |
| `src/main.rs` | CLI, winit 0.30 application handler, input, fixed-step accumulator, self-test, headless mode |
| `MATH.md`, `MATH.typ`, `MATH.pdf` | Problem statement, derivations, numerical methods, Stewart *Calculus* chapter/section references, parameter tables, verification; Typst source and compiled PDF |
| `docs/` | Screenshots generated with the Vulkan offscreen renderer |

### Vulkan details

* Instance extensions: `VK_KHR_surface` + `VK_KHR_wayland_surface` (or
  `VK_KHR_xlib_surface` / `VK_KHR_xcb_surface`, chosen from winit's raw display
  handle). XWayland/X11 clients inside a Wayland session are therefore supported
  too.
* One graphics queue; physical-device selection prefers discrete GPUs and falls
  back to integrated/CPU. `MATHCAR_DEVICE` can force a device by substring or
  type (`cpu`/`llvmpipe`, `gpu`/`discrete`).
* Swapchain: FIFO present mode, UNORM colour format (so HUD colours are exact),
  4× MSAA colour attachment resolved to the swapchain when the device supports
  it (otherwise single-sample), dynamic viewport/scissor, alpha blending.
* One graphics pipeline and one triangle list per frame; vertices are
  `vec2 position (NDC) + vec4 colour`. Geometry is generated in screen pixels and
  converted with Vulkan's top-left NDC convention (`y = -1` at the top).
* Two frames in flight with per-frame persistently mapped host-coherent vertex
  buffers, image-available semaphores, per-swapchain-image render-done
  semaphores and fences; swapchain rebuild on resize/out-of-date.
* Offscreen mode renders through the same 4× MSAA pipeline (when supported) into
  a resolved `R8G8B8A8_UNORM` image, copies it to a staging buffer and
  writes PPM.

---

## Physics at a glance

The model is a planar rigid body with body-frame velocity `(u, v)` and yaw rate
`r`, a spinning wheel state `ω` per wheel, and three linearised suspension body
modes (heave, pitch, roll):

* **Tyres:** slip ratio `κ = (ωR − vx)/max(|vx|, 2)` and slip angle
  `α = atan(vy / max(|vx|, 2))`; combined-slip saturation
  `Fx = μN tanh(kκ κ)`, `Fy = −μN tanh(kα α)` limited by the friction circle
  `|F| ≤ μN`.
* **Wheels:** `Iω ω̇ = T_drive − sgn(ω)(T_brake + C_rr N R) − R Fx`, integrated
  **implicitly** in `ω` to stay stable at low speed; static lock regime for
  brakes/handbrake.
* **Suspension:** per-wheel `d_i = z + a_i p + b_i φ`,
  `F_s = −k d`, `F_d = −c ḋ` (different compression/rebound damping),
  `N_i = max(0, N0_i + F_s + F_d)`; body modes are driven by spring/damper
  moments plus the pitch/roll moments `h_cg · (Fx, Fy)` of tyre forces at road
  level.
* **Chassis:** `m(u̇ − r v) = ΣFx`, `m(v̇ + r u) = ΣFy`, `I_z ṙ = Σ(a_i Fy − b_i Fx)`,
  plus quadratic drag; per-wheel lateral acceleration
  `a_lat,i = Fy/m + ṙ a_i − r² b_i`.
* **Integration:** fixed `Δt = 1/240 s` semi-implicit Euler, 4 steps per 60 Hz
  frame, real-time accumulator; circle-chain collision hull with impulse +
  Coulomb friction response.
* **Steering:** speed-limited target angle, rate-limited actuator, Ackermann
  inner/outer wheel angles.
* **Semi truck joint:** two planar rigid bodies (8 t 6×4 tractor and 16 t
tandem-axle trailer) joined by an ideal pin at the fifth wheel. The trailer
kingpin is constrained to coincide with the tractor's fifth-wheel point; the
2-component joint force is solved from the acceleration constraint
`a_joint,tractor = a_joint,trailer` (a 2×2 linear system), the articulation
angle is `θ_trailer − θ_tractor`, and the trailer carries 59% of its weight on
the kingpin / 41% on its tandem wheels. Trailer wheels have brakes, tyre forces,
normal loads and suspension modes too.
* **Vehicles:** car (4 wheels, RWD, 1500 kg), bus (12 m, 4 wheels, RWD,
  12.5 t), truck (9.6 m, 6 wheels, 4 driven, 18 t), semi (6.4 m tractor +
  13.5 m trailer, 6+4 wheels, 8 t + 16 t). Full parameters are in `MATH.md`
  §12 and `src/sim.rs`.

The calculus connections (derivatives as rates, related rates, linearisation,
Euler's method, curvature and normal acceleration, friction-circle optimization,
first- and second-order ODEs / damped harmonic oscillator, work and moments) are
documented equation by equation in **[MATH.md](MATH.md)** with references such
as Stewart §3.7–3.11, §4.7, §6.4–6.5, §8.1–8.3, §9.1–9.2, §10.2–10.4,
§11.10, §12.2–12.4, §13.1–13.4, §14.3–14.8, §15.5 and §17.1–17.3.

---

## Verification notes

* `mathcar --selftest` → `SELFTEST PASSED` (see `MATH.md` §13 for values).
* Headless Vulkan rendering verified with Mesa `llvmpipe`
  (`MATHCAR_DEVICE=cpu`) and windowed Vulkan verified under KWin/Wayland with
  the Intel Iris Xe driver, including real arrow-key driving, vehicle
  switching, reset, pause and zoom keys, at the display rate (FIFO).
* A 12 s scripted demo runs collision-free for all four vehicles in the default
  arena (used for screenshots).
* Semi joint checks: static kingpin/axle load share sums to the combined weight;
  on a steady left turn the articulation reaches ~21° with a kingpin gap of
  ~3.6e-15 m and joint force ~29 kN; straight-line pull keeps articulation at
  0.0000° and the trailer tracks straight.

## Known limitations

* 2-D planar chassis; vertical suspension modes are linearised about static
  equilibrium and have no unsprung mass or tyre vertical compliance.
* Simplified smooth combined-slip tyre model (not a measured Pacejka curve),
  no camber, temperature, surface μ variation, or load-sensitive μ.
* Equal torque split among driven wheels, no gearbox/differential modelling.
* Collision hull is a chain of circles with instantaneous impulses; no damage.
* The fifth wheel is an ideal planar pin: no backlash, kingpin friction,
  vertical/dynamic coupler load transfer, or trailer air-brake/ABS logic; the
  joint constraint is enforced by projection each physics step.
* HUD is designed for a roughly 1024×740 or larger window; the world camera
  fills the space between the two fixed-width side panels.
