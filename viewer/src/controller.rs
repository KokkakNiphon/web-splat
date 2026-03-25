use cgmath::*;
use num_traits::Float;
use std::f32::consts::PI;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;
#[cfg(target_arch = "wasm32")]
use web_time::Duration;

use winit::keyboard::KeyCode;

use splats_core::camera::PerspectiveCamera;

#[derive(Debug, Clone)]
pub struct TouchState {
    pub touches: Vec<Touch>,
    pub last_touch_count: usize,
    pub last_pinch_distance: Option<f32>,
    pub last_touch_center: Option<(f32, f32)>,
}

#[derive(Debug, Clone)]
pub struct Touch {
    pub id: u64,
    pub position: (f32, f32),
    pub phase: TouchPhase,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

impl TouchState {
    pub fn new() -> Self {
        Self {
            touches: Vec::new(),
            last_touch_count: 0,
            last_pinch_distance: None,
            last_touch_center: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ControlMode {
    Orbit,
    Fly,
}

#[derive(Debug)]
pub struct CameraController {
    pub center: Point3<f32>,
    pub up: Option<Vector3<f32>>,
    amount: Vector3<f32>,
    shift: Vector2<f32>,
    rotation: Vector3<f32>,
    scroll: f32,
    pub speed: f32,
    pub sensitivity: f32,

    pub left_mouse_pressed: bool,
    pub right_mouse_pressed: bool,
    pub alt_pressed: bool,
    pub user_inptut: bool,

    pub touch_state: TouchState,
    pub mode: ControlMode,
}

impl CameraController {
    pub fn new(speed: f32, sensitivity: f32) -> Self {
        Self {
            center: Point3::origin(),
            amount: Vector3::zero(),
            shift: Vector2::zero(),
            rotation: Vector3::zero(),
            up: None,
            scroll: 0.0,
            speed,
            sensitivity,
            left_mouse_pressed: false,
            right_mouse_pressed: false,
            alt_pressed: false,
            user_inptut: false,
            touch_state: TouchState::new(),
            mode: ControlMode::Orbit,
        }
    }

    pub fn process_keyboard(&mut self, key: KeyCode, pressed: bool) -> bool {
        let amount = if pressed { 1.0 } else { 0.0 };
        let processed = match key {
            KeyCode::KeyW | KeyCode::ArrowUp => {
                self.amount.z = amount;
                true
            }
            KeyCode::KeyS | KeyCode::ArrowDown => {
                self.amount.z = -amount;
                true
            }
            KeyCode::KeyA | KeyCode::ArrowLeft => {
                self.amount.x = -amount;
                true
            }
            KeyCode::KeyD | KeyCode::ArrowRight => {
                self.amount.x = amount;
                true
            }
            KeyCode::KeyQ => {
                self.rotation.z = amount / self.sensitivity;
                true
            }
            KeyCode::KeyE => {
                self.rotation.z = -amount / self.sensitivity;
                true
            }
            KeyCode::Space => {
                self.amount.y = amount;
                true
            }
            KeyCode::ShiftLeft => {
                self.amount.y = -amount;
                true
            }
            _ => false,
        };
        self.user_inptut = processed;
        return processed;
    }

    pub fn process_mouse(&mut self, mouse_dx: f32, mouse_dy: f32) {
        if self.left_mouse_pressed {
            self.rotation.x += mouse_dx as f32;
            self.rotation.y += mouse_dy as f32;
            self.user_inptut = true;
        }
        if self.right_mouse_pressed {
            self.shift.y += -mouse_dx as f32;
            self.shift.x += mouse_dy as f32;
            self.user_inptut = true;
        }
    }

    pub fn process_scroll(&mut self, dy: f32) {
        self.scroll += -dy;
        self.user_inptut = true;
    }

    pub fn process_touch(&mut self, touch: Touch) {
        match touch.phase {
            TouchPhase::Started => {
                self.touch_state.touches.push(touch);
            }
            TouchPhase::Moved => {
                if let Some(existing_touch) = self
                    .touch_state
                    .touches
                    .iter_mut()
                    .find(|t| t.id == touch.id)
                {
                    existing_touch.position = touch.position;
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touch_state.touches.retain(|t| t.id != touch.id);
            }
        }

        self.handle_touch_gestures();
        self.user_inptut = true;
    }

    fn handle_touch_gestures(&mut self) {
        let touch_count = self.touch_state.touches.len();

        match touch_count {
            1 => {
                let touch = &self.touch_state.touches[0];
                if let Some(last_center) = self.touch_state.last_touch_center {
                    let dx = touch.position.0 - last_center.0;
                    let dy = touch.position.1 - last_center.1;

                    self.rotation.x += dx * 0.3;
                    self.rotation.y += dy * 0.3;
                }
                self.touch_state.last_touch_center = Some(touch.position);
            }
            2 => {
                let touch1 = &self.touch_state.touches[0];
                let touch2 = &self.touch_state.touches[1];

                let center_x = (touch1.position.0 + touch2.position.0) / 2.0;
                let center_y = (touch1.position.1 + touch2.position.1) / 2.0;
                let current_center = (center_x, center_y);

                let dx = touch2.position.0 - touch1.position.0;
                let dy = touch2.position.1 - touch1.position.1;
                let current_distance = (dx * dx + dy * dy).sqrt();

                if let Some(last_distance) = self.touch_state.last_pinch_distance {
                    let distance_change = current_distance - last_distance;
                    let zoom_factor = distance_change * 0.005;
                    self.scroll += zoom_factor;
                }

                if let Some(last_center) = self.touch_state.last_touch_center {
                    let center_dx = current_center.0 - last_center.0;
                    let center_dy = current_center.1 - last_center.1;

                    self.shift.y += -center_dx * 0.3;
                    self.shift.x += center_dy * 0.3;
                }

                self.touch_state.last_pinch_distance = Some(current_distance);
                self.touch_state.last_touch_center = Some(current_center);
            }
            _ => {
                self.touch_state.last_pinch_distance = None;
                self.touch_state.last_touch_center = None;
            }
        }

        self.touch_state.last_touch_count = touch_count;
    }

    #[allow(dead_code)]
    pub fn clear_touch_state(&mut self) {
        self.touch_state.touches.clear();
        self.touch_state.last_touch_count = 0;
        self.touch_state.last_pinch_distance = None;
        self.touch_state.last_touch_center = None;
    }

    pub fn reset_to_camera(&mut self, camera: PerspectiveCamera) {
        let inv_view = camera.rotation.invert();
        let forward = inv_view * Vector3::unit_z();
        let right = inv_view * Vector3::unit_x();

        self.center = closest_point(camera.position, forward, self.center);
        if let Some(up) = &self.up {
            let new_up = up - up.project_on(right);
            self.up = Some(new_up.normalize());
        }
    }

    pub fn update_camera(&mut self, camera: &mut PerspectiveCamera, dt: Duration) {
        let dt: f32 = dt.as_secs_f32();
        let mut dir = camera.position - self.center;
        let distance = dir.magnitude();

        dir = dir.normalize_to((distance.ln() + self.scroll * dt * 10. * self.speed).exp());

        let view_t: Matrix3<f32> = camera.rotation.invert().into();

        let x_axis = view_t.x;
        let y_axis = self.up.unwrap_or(view_t.y);
        let z_axis = view_t.z;

        let mut theta = Rad((self.rotation.x) * dt * self.sensitivity);
        let mut phi = Rad((-self.rotation.y) * dt * self.sensitivity);
        let mut eta = Rad::zero();

        if self.alt_pressed {
            eta = Rad(-self.rotation.y * dt * self.sensitivity);
            theta = Rad::zero();
            phi = Rad::zero();
        }

        let rot_theta = Quaternion::from_axis_angle(y_axis, theta);
        let rot_phi = Quaternion::from_axis_angle(x_axis, phi);
        let rot_eta = Quaternion::from_axis_angle(z_axis, eta);
        let rot = rot_theta * rot_phi * rot_eta;

        match self.mode {
            ControlMode::Orbit => {
                let offset = (self.shift.y * x_axis - self.shift.x * y_axis)
                    * dt
                    * self.speed
                    * 0.1
                    * distance;
                self.center += offset;
                camera.position += offset;

                let mut new_dir = rot.rotate_vector(dir);

                if angle_short(y_axis, new_dir) < Rad(0.1) {
                    new_dir = dir;
                }
                camera.position = self.center + new_dir;

                camera.rotation = Quaternion::look_at(-new_dir, y_axis);
            }
            ControlMode::Fly => {
                camera.rotation = camera.rotation * rot.invert();

                let view_t: Matrix3<f32> = camera.rotation.invert().into();
                let x_axis = view_t.x;
                let z_axis = view_t.z;

                let move_speed = dt * self.speed * 2.0 * distance.max(1.0);

                let forward = -z_axis;
                let right = x_axis;

                let mut move_vec: Vector3<f32> = Vector3::new(0.0, 0.0, 0.0);

                move_vec += forward * self.amount.z;
                move_vec += right * self.amount.x;
                move_vec += Vector3::unit_y() * self.amount.y;

                camera.position += move_vec * move_speed;

                self.center = camera.position + forward * distance;
            }
        }

        let mut decay = (0.8).powf(dt * 60.);
        if decay < 1e-4 {
            decay = 0.;
        }
        self.rotation *= decay;
        if self.rotation.magnitude() < 1e-4 {
            self.rotation = Vector3::zero();
        }
        self.shift *= decay;
        if self.shift.magnitude() < 1e-4 {
            self.shift = Vector2::zero();
        }
        self.scroll *= decay;
        if self.scroll.abs() < 1e-4 {
            self.scroll = 0.;
        }

        self.user_inptut = false;
    }
}

fn closest_point(orig: Point3<f32>, dir: Vector3<f32>, point: Point3<f32>) -> Point3<f32> {
    let dir = dir.normalize();
    let lhs = point - orig;

    let dot_p = lhs.dot(dir);
    return orig + dir * dot_p;
}

fn angle_short(a: Vector3<f32>, b: Vector3<f32>) -> Rad<f32> {
    let angle = a.angle(b);
    if angle > Rad(PI / 2.) {
        return Rad(PI) - angle;
    } else {
        return angle;
    }
}
