//! Validation of configuration values: the error type, the rules the config
//! sections are checked with, and the limits several of them share.
//!
//! The rules live next to the fields they check: each section has a
//! `validate(&self, path)` whose `path` is where the section sits in the
//! document, so an error names the field the way the JSON form does.

/// Most samples a detector stage may be configured to take per marker along
/// one direction: rays, angles or radii. The defaults are 48 to 96.
pub(crate) const MAX_SAMPLES: usize = 4096;

/// Most RANSAC iterations per fit. The defaults are 200 and 2000.
pub(crate) const MAX_RANSAC_ITERS: usize = 100_000;

/// Most iterations of the other iterative steps. The defaults are 5 to 40.
pub(crate) const MAX_ITERS: usize = 10_000;

/// Smallest marker outer diameter (pixels) a scale prior may ask for.
pub(crate) const MIN_MARKER_DIAMETER_PX: f32 = 4.0;

/// Largest marker outer diameter (pixels) a scale prior may ask for, and the
/// largest proposal voting radius: they bound the radii each edge pixel votes
/// at.
pub(crate) const MAX_MARKER_DIAMETER_PX: f32 = 4096.0;

/// A configuration value that breaks a rule.
///
/// Returned by [`DetectConfig::validate`](crate::DetectConfig::validate) and,
/// inside [`DetectError::InvalidConfig`](crate::DetectError::InvalidConfig),
/// by every [`Detector`](crate::Detector) call. Fields are named by their
/// path in the JSON form, for example `advanced.decode.n_radial_rings`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ConfigError {
    /// A number is outside its allowed range, or is NaN.
    OutOfRange {
        /// Path of the field.
        field: String,
        /// The value it has.
        value: f64,
        /// Smallest allowed value.
        min: f64,
        /// Largest allowed value: infinite when there is no upper limit,
        /// `f64::MAX` when the value only has to be finite.
        max: f64,
    },
    /// The lower bound of a range is above its upper bound.
    ReversedRange {
        /// Path of the lower bound.
        min_field: String,
        /// Value of the lower bound.
        min: f64,
        /// Path of the upper bound.
        max_field: String,
        /// Value of the upper bound.
        max: f64,
    },
    /// A list has fewer or more entries than allowed.
    BadLength {
        /// Path of the field.
        field: String,
        /// Number of entries it has.
        len: usize,
        /// Largest allowed number of entries (the smallest is 1).
        max: usize,
    },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange {
                field,
                value,
                min,
                max,
            } => {
                write!(f, "`{field}` is {value}, but must be ")?;
                if *max == f64::INFINITY {
                    write!(f, "at least {min}")
                } else if *max == f64::MAX && *min == -f64::MAX {
                    f.write_str("finite")
                } else if *max == f64::MAX {
                    write!(f, "finite and at least {min}")
                } else {
                    write!(f, "between {min} and {max}")
                }
            }
            Self::ReversedRange {
                min_field,
                min,
                max_field,
                max,
            } => write!(
                f,
                "`{min_field}` ({min}) must not exceed `{max_field}` ({max})"
            ),
            Self::BadLength { field, len, max } => {
                write!(f, "`{field}` has {len} entries, but must have 1 to {max}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// `value` lies in `[min, max]`. NaN never does; an infinite value does only
/// when `max` is infinite, which is how a threshold is switched off.
pub(crate) fn check_range(
    path: &str,
    field: &str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<(), ConfigError> {
    if (min..=max).contains(&value) {
        return Ok(());
    }
    Err(ConfigError::OutOfRange {
        field: format!("{path}{field}"),
        value,
        min,
        max,
    })
}

/// `value` is a fraction: in `[0, 1]`.
pub(crate) fn check_fraction(path: &str, field: &str, value: f32) -> Result<(), ConfigError> {
    check_range(path, field, f64::from(value), 0.0, 1.0)
}

/// `value` is a non-negative threshold; infinity switches it off.
pub(crate) fn check_threshold(path: &str, field: &str, value: f64) -> Result<(), ConfigError> {
    check_range(path, field, value, 0.0, f64::INFINITY)
}

/// `value` is finite and not negative.
pub(crate) fn check_finite(path: &str, field: &str, value: f64) -> Result<(), ConfigError> {
    check_range(path, field, value, 0.0, f64::MAX)
}

/// A count that drives work lies in `[min, max]`.
pub(crate) fn check_count(
    path: &str,
    field: &str,
    value: usize,
    min: usize,
    max: usize,
) -> Result<(), ConfigError> {
    check_range(path, field, value as f64, min as f64, max as f64)
}

/// The bounds `[min, max]` of a range are in order.
pub(crate) fn check_order(
    path: &str,
    (min_field, min): (&str, f64),
    (max_field, max): (&str, f64),
) -> Result<(), ConfigError> {
    if min <= max {
        return Ok(());
    }
    Err(ConfigError::ReversedRange {
        min_field: format!("{path}{min_field}"),
        min,
        max_field: format!("{path}{max_field}"),
        max,
    })
}

/// A list has 1 to `max` entries.
pub(crate) fn check_len(
    path: &str,
    field: &str,
    len: usize,
    max: usize,
) -> Result<(), ConfigError> {
    if (1..=max).contains(&len) {
        return Ok(());
    }
    Err(ConfigError::BadLength {
        field: format!("{path}{field}"),
        len,
        max,
    })
}
