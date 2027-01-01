//! Instrumentation for single-pass synthetic pinhole views only.
use crate::conic::Ellipse;
use std::sync::OnceLock;

#[derive(serde::Deserialize)]
pub struct Cell {
    pub id: usize,
    pub word: u16,
    pub ellipse: [f64; 5],
    pub p: [f64; 2],
    pub radius: f64,
    pub visible: bool,
    pub h: [[f64; 3]; 3],
}

#[derive(serde::Deserialize)]
pub struct Scene {
    pub d: f64,
    pub cells: Vec<Cell>,
    pub h: [[f64; 3]; 3],
    pub tilt: [f32; 2],
}

pub fn scene() -> &'static Scene {
    static DATA: OnceLock<Scene> = OnceLock::new();
    DATA.get_or_init(|| serde_json::from_slice(&std::fs::read("scene.json").unwrap()).unwrap())
}

pub fn on(name: &str) -> bool {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("ORACLE").unwrap())
        .split('+')
        .any(|s| s == name)
}

pub fn near(x: f64, y: f64) -> Option<&'static Cell> {
    let dist = |c: &Cell| (x - c.p[0]).hypot(y - c.p[1]);
    scene()
        .cells
        .iter()
        .min_by(|a, b| dist(a).total_cmp(&dist(b)))
        .filter(|c| c.visible && dist(c) < scene().d * 0.25)
}

impl Cell {
    pub fn point(&self, theta: f64, r: f64) -> (f64, f64) {
        let v = self
            .h
            .map(|a| a[2] + r * (a[0] * theta.cos() + a[1] * theta.sin()));
        (v[0] / v[2], v[1] / v[2])
    }

    // Best constant shift of the fitted ellipse parameter from the true polar angle.
    pub fn shift(&self, e: &Ellipse) -> f64 {
        let (s, c) = e.angle.sin_cos();
        let mut v = [0.; 2];
        for i in 0..16 {
            let t = i as f64 * std::f64::consts::TAU / 16.;
            let (x, y) = self.point(t, 4.);
            let (u, w) = (x - e.cx, y - e.cy);
            let delta = ((c * w - s * u) / e.b).atan2((c * u + s * w) / e.a) - t;
            v[0] += delta.cos();
            v[1] += delta.sin();
        }
        v[1].atan2(v[0]) * 16. / std::f64::consts::TAU
    }
}

pub fn ray_model(p: [f32; 2]) -> Option<[f64; 5]> {
    let (x, y) = (p[0] as f64, p[1] as f64);
    if on("affine") {
        let [q, a] = scene().tilt;
        let r = scene().d / 2.;
        return Some([x, y, r, r * q as f64, a as f64]);
    }
    if on("ray")
        && let Some(c) = near(x, y)
    {
        let [cx, cy, a, b, angle] = c.ellipse;
        if (cx - x).hypot(cy - y) < b {
            return Some([cx, cy, a, b, angle]);
        }
    }
    None
}
