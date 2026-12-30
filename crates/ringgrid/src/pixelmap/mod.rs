//! Tools related to pixel mapping for undistortion

mod cameramodel;
mod distortion;
mod lens;
mod self_undistort;

pub use cameramodel::{CameraIntrinsics, CameraModel};
pub use distortion::{DivisionModel, RadialTangentialDistortion, UndistortConfig};
pub use lens::LensModel;
pub(crate) use self_undistort::estimate_self_undistort;
pub use self_undistort::{SelfUndistortConfig, SelfUndistortResult};

/// Mapping between raw image pixels and detector working-frame pixels.
///
/// The working frame is the coordinate system used by sampling/fitting stages.
/// For distortion-aware processing this is typically an undistorted pixel frame.
///
/// Implement this trait to plug in a custom distortion model. Both methods
/// must be approximate inverses of each other. Return `None` if a point
/// cannot be mapped (e.g. it falls outside the valid distortion domain).
///
/// Mappers are `Send + Sync`: detection may call one from several threads at
/// once (the `parallel` feature runs per-marker work on a thread pool).
///
/// Built-in implementations: [`CameraModel`] (Brown-Conrady radial-tangential)
/// and [`DivisionModel`] (single-parameter division model). [`LensModel`] is
/// either of them, for lens parameters that come from a file.
///
/// # Example
///
/// ```
/// use ringgrid::PixelMapper;
///
/// struct Identity;
///
/// impl PixelMapper for Identity {
///     fn image_to_working_pixel(&self, p: [f64; 2]) -> Option<[f64; 2]> {
///         Some(p)
///     }
///     fn working_to_image_pixel(&self, p: [f64; 2]) -> Option<[f64; 2]> {
///         Some(p)
///     }
/// }
/// ```
pub trait PixelMapper: Send + Sync {
    /// Map from image (distorted) pixel coordinates to working coordinates.
    fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]>;
    /// Map from working coordinates back to image (distorted) pixel coordinates.
    fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]>;
}
