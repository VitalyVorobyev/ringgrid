//! External pixel-mapper support for distortion-aware detection. The mapper
//! crosses the boundary as JSON with the same `MapperSpec` schema the Python
//! binding uses.

use serde::Deserialize;

use crate::status::RinggridStatus;

/// JSON spec for an external pixel mapper, tagged by `kind`:
///
/// - `{"kind": "camera", "intrinsics": {...}, "distortion": {...}}`
/// - `{"kind": "division", "lambda": ..., "cx": ..., "cy": ...}`
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum MapperSpec {
    Camera {
        intrinsics: ringgrid::CameraIntrinsics,
        distortion: ringgrid::RadialTangentialDistortion,
    },
    Division {
        lambda: f64,
        cx: f64,
        cy: f64,
    },
}

pub(crate) fn parse_mapper(json: &str) -> Result<MapperSpec, RinggridStatus> {
    serde_json::from_str(json).map_err(|_| RinggridStatus::ErrBadJson)
}

impl MapperSpec {
    /// The mapper this spec describes.
    pub(crate) fn to_mapper(&self) -> Box<dyn ringgrid::PixelMapper> {
        match *self {
            MapperSpec::Camera {
                intrinsics,
                distortion,
            } => Box::new(ringgrid::CameraModel {
                intrinsics,
                distortion,
            }),
            MapperSpec::Division { lambda, cx, cy } => {
                Box::new(ringgrid::DivisionModel::new(lambda, cx, cy))
            }
        }
    }
}
