//! `ringgrid` — the published command-line tool.
//!
//! Generate printable calibration targets from a recipe, and detect them in
//! single images or whole directories. Built only with `--features cli`.
//!
//! ```text
//! ringgrid gen        <recipe.toml> --out DIR       # printable target artifacts
//! ringgrid gen-screen <template> --width-px W --height-px H
//!                     --pixel-pitch-mm P --marker-diameter-mm D --out DIR
//! ringgrid detect     --image P --target T --out J  # one image
//! ringgrid batch      --images DIR --target T --out-dir D
//!                     [--refine none|projective-center|photometric]
//! ringgrid example    --list | --name NAME [--out FILE]
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use ringgrid::CircleRefinementMethod;

use ringgrid::cli::{
    self, BatchOutcome, Format, TargetRecipe, build_detector, decoded_count, detect_file,
    image_files_in_dir, load_target, run_batch, write_target_artifacts,
};

#[derive(Parser)]
#[command(
    name = "ringgrid",
    version,
    about = "Generate ringgrid calibration targets and detect them in images"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate target artifacts (JSON spec + SVG/PNG/DXF) from a recipe.
    Gen(GenArgs),
    /// Fit a target to a display and render a native grayscale PNG for 1:1 viewing.
    ///
    /// Scales the template to the requested marker diameter, fits the grid
    /// with the most markers on the screen, and writes target_screen.png,
    /// target_spec.json (pass to `detect --target`) and screen.json.
    GenScreen(ScreenArgs),
    /// Detect markers in a single image.
    Detect(DetectArgs),
    /// Detect markers across every image in a directory.
    ///
    /// Exits with an error when any image failed, after processing the rest
    /// and writing the summary.
    Batch(BatchArgs),
    /// Write or list the built-in example recipes.
    Example(ExampleArgs),
}

#[derive(Args)]
struct GenArgs {
    /// Recipe file (`.toml` or `.json`). See `ringgrid example`.
    recipe: PathBuf,
    /// Output directory (created if absent).
    #[arg(long, default_value = "out")]
    out: PathBuf,
    /// Basename for printable artifacts (svg/png/dxf).
    #[arg(long, default_value = "target_print")]
    basename: String,
    /// Override the target name.
    #[arg(long)]
    name: Option<String>,
    /// Override the lattice pitch (mm).
    #[arg(long)]
    pitch_mm: Option<f32>,
    /// Override the PNG resolution (dpi).
    #[arg(long)]
    dpi: Option<f32>,
    /// Override the print margin (mm).
    #[arg(long)]
    margin_mm: Option<f32>,
    /// Override the emitted formats (comma-separated: json,svg,png,dxf).
    #[arg(long, value_delimiter = ',')]
    formats: Option<Vec<Format>>,
}

#[derive(Args)]
struct ScreenArgs {
    /// Template target spec or recipe: supplies the lattice kind, marker
    /// proportions, coding and origin dots (its size is ignored).
    template: PathBuf,
    /// Output directory for target_screen.png, target_spec.json and screen.json.
    #[arg(long, default_value = "out")]
    out: PathBuf,
    /// Native screen width in pixels, in the orientation it will be displayed.
    #[arg(long)]
    width_px: u32,
    /// Native screen height in pixels, in the orientation it will be displayed.
    #[arg(long)]
    height_px: u32,
    /// Physical size of one display pixel in mm (25.4 / ppi, or the measured
    /// active width divided by --width-px).
    #[arg(long)]
    pixel_pitch_mm: f64,
    /// Drawn outer marker diameter in mm, including the outer ring stroke.
    #[arg(long)]
    marker_diameter_mm: f64,
    /// Minimum white margin on each edge, in display pixels [default: 8].
    #[arg(long)]
    margin_px: Option<u32>,
}

#[derive(Args)]
struct DetectArgs {
    /// Input image.
    #[arg(long)]
    image: PathBuf,
    /// Target spec (`target_spec.json`) or recipe (`.toml`/`.json`).
    #[arg(long)]
    target: PathBuf,
    /// Output JSON path (stdout if omitted).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Approximate marker diameter (px) for focused single-pass detection
    /// (adaptive scale search when omitted; a `scale` in `--config` wins).
    #[arg(long)]
    marker_diameter: Option<f32>,
    /// Detection-config overlay (`.json`/`.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Center refinement (overrides `--config`; default from the config).
    #[arg(long, value_enum)]
    refine: Option<CircleRefinementMethod>,
}

#[derive(Args)]
struct BatchArgs {
    /// Directory of input images.
    #[arg(long)]
    images: PathBuf,
    /// Target spec or recipe.
    #[arg(long)]
    target: PathBuf,
    /// Directory for per-image `<stem>.json` results (created if absent).
    ///
    /// Images that would write the same file (`a.png` and `a.jpg`, or
    /// `summary.png` and the summary) are an error, reported before any
    /// image is processed.
    #[arg(long)]
    out_dir: PathBuf,
    /// Aggregate summary path (defaults to `<out_dir>/summary.json`).
    #[arg(long)]
    summary: Option<PathBuf>,
    /// Approximate marker diameter (px) for focused single-pass detection
    /// (adaptive scale search when omitted; a `scale` in `--config` wins).
    #[arg(long)]
    marker_diameter: Option<f32>,
    /// Detection-config overlay (`.json`/`.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Center refinement (overrides `--config`; default from the config).
    #[arg(long, value_enum)]
    refine: Option<CircleRefinementMethod>,
}

#[derive(Args)]
struct ExampleArgs {
    /// List available example recipes and exit.
    #[arg(long)]
    list: bool,
    /// Name of the example to emit (see `--list`).
    #[arg(long)]
    name: Option<String>,
    /// Write the example to this file (stdout if omitted).
    #[arg(long)]
    out: Option<PathBuf>,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init()
        .ok();

    let cli = Cli::parse();
    let result = match cli.command {
        Command::Gen(args) => run_gen(args),
        Command::GenScreen(args) => run_gen_screen(args),
        Command::Detect(args) => run_detect(args),
        Command::Batch(args) => run_batch_cmd(args),
        Command::Example(args) => run_example(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run_gen_screen(args: ScreenArgs) -> Result<(), String> {
    let template = cli::load_target(&args.template).map_err(|e| e.to_string())?;
    let mut options = ringgrid::ScreenTargetOptions::new(
        args.width_px,
        args.height_px,
        args.pixel_pitch_mm,
        args.marker_diameter_mm,
    );
    if let Some(margin) = args.margin_px {
        options = options.with_margin_px(margin);
    }
    let bundle = template
        .render_fitted_screen_target(&options)
        .map_err(|e| e.to_string())?;
    let metadata_json =
        serde_json::to_string_pretty(&bundle.metadata).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    for (name, bytes) in [
        ("target_screen.png", bundle.png_bytes.as_slice()),
        ("target_spec.json", bundle.json_text.as_bytes()),
        ("screen.json", metadata_json.as_bytes()),
    ] {
        let path = args.out.join(name);
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("wrote {}", path.display());
    }
    let m = &bundle.metadata;
    eprintln!(
        "{} markers ({} rows, up to {} columns), diameter {:.4} mm / {:.2} px",
        m.marker_count, m.rows, m.columns, m.drawn_marker_diameter_mm, m.drawn_marker_diameter_px
    );
    if let Some(band) = m.code_band_width_px {
        eprintln!("code band {:.2} display px wide", band);
    }
    Ok(())
}

fn run_gen(args: GenArgs) -> Result<(), String> {
    let mut recipe = load_recipe(&args.recipe)?;

    // CLI overrides take precedence over recipe fields.
    if let Some(name) = args.name {
        recipe.name = name;
    }
    if let Some(pitch) = args.pitch_mm {
        recipe.set_pitch_mm(pitch);
    }
    if let Some(dpi) = args.dpi {
        recipe.render.dpi = dpi;
    }
    if let Some(margin) = args.margin_mm {
        recipe.render.page.margin_mm = margin;
    }
    if let Some(formats) = args.formats {
        recipe.render.formats = formats;
    }

    let target = recipe.to_target().map_err(|e| e.to_string())?;
    let written = write_target_artifacts(&target, &args.out, &args.basename, &recipe.render)
        .map_err(|e| e.to_string())?;

    for path in &written {
        println!("wrote {}", path.display());
    }
    print_target_summary(&target, &recipe.render);
    Ok(())
}

/// Paper sizes a target might be printed on, smallest first (mm, portrait).
const PAPER_SIZES: &[(&str, f32, f32)] = &[
    ("A4", 210.0, 297.0),
    ("Letter", 215.9, 279.4),
    ("A3", 297.0, 420.0),
];

/// Describe what `gen` just produced: geometry, marker/dot counts, and the
/// physical print size — the facts you need before sending a target to a
/// printer, none of which are obvious from the four output paths alone.
fn print_target_summary(target: &ringgrid::TargetLayout, render: &cli::RenderRecipe) {
    let lattice = match target.lattice() {
        ringgrid::LatticeGeometry::Hex(hex) => {
            format!("hex {} rows x {} cols", hex.rows, hex.long_row_cols)
        }
        ringgrid::LatticeGeometry::Rect(rect) => {
            format!("rect {}x{}", rect.rows, rect.cols)
        }
        other => format!("{other:?}"),
    };
    let coding = if target.is_coded() { "coded" } else { "plain" };
    let dots = match target.fiducials() {
        Some(_) => format!("{} origin dots", target.fiducial_dots_mm().len()),
        None => "no origin dots".to_string(),
    };
    eprintln!(
        "target: {} — {lattice}, pitch {:.1} mm, {coding}, {dots}",
        target.name(),
        target.pitch_mm()
    );
    let (n_cells, n_coded) = (target.n_cells(), target.n_coded_cells());
    if target.is_coded() && n_coded < n_cells {
        eprintln!("markers: {n_cells} ({n_coded} coded)");
    } else {
        eprintln!("markers: {n_cells}");
    }

    let [width_mm, height_mm] = match target.page_size_mm(&render.to_render_options()) {
        Ok(size) => size,
        Err(err) => {
            eprintln!("print size: unavailable — {err}");
            return;
        }
    };
    let fits = PAPER_SIZES
        .iter()
        .find(|(_, w, h)| width_mm <= *w && height_mm <= *h);
    let note = match fits {
        Some((name, _, _)) => format!("fits {name}"),
        None => "exceeds A3 297x420 mm — use a plotter or tile the print".to_string(),
    };
    eprintln!("print size: {width_mm:.1} x {height_mm:.1} mm ({note})");

    if render.formats.contains(&cli::Format::Png) {
        let px = |mm: f32| {
            (f64::from(mm) * f64::from(render.dpi) / 25.4)
                .round()
                .max(1.0) as u32
        };
        eprintln!(
            "png: {} x {} px @ {:.0} dpi",
            px(width_mm),
            px(height_mm),
            render.dpi
        );
    }
    eprintln!("print at 100% scale, then verify the printed scale bar with a ruler");
}

fn run_detect(args: DetectArgs) -> Result<(), String> {
    let target = load_target(&args.target).map_err(|e| e.to_string())?;
    let overlay = args.config.as_deref().map(load_overlay).transpose()?;
    let detector = build_detector(target, args.marker_diameter, args.refine, overlay)
        .map_err(|e| e.to_string())?;

    let result = detect_file(&detector, &args.image).map_err(|e| e.to_string())?;

    let json = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
    match &args.out {
        Some(path) => {
            std::fs::write(path, &json).map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!(
                "detected {} markers ({} decoded){} -> {}",
                result.detected_markers.len(),
                decoded_count(&result),
                complete_note(result.board_frame.map(|f| f.complete)),
                path.display()
            );
        }
        None => println!("{json}"),
    }
    Ok(())
}

fn run_batch_cmd(args: BatchArgs) -> Result<(), String> {
    let target = load_target(&args.target).map_err(|e| e.to_string())?;
    let overlay = args.config.as_deref().map(load_overlay).transpose()?;
    let detector = build_detector(target, args.marker_diameter, args.refine, overlay)
        .map_err(|e| e.to_string())?;

    let images = image_files_in_dir(&args.images).map_err(|e| e.to_string())?;
    if images.is_empty() {
        return Err(format!("no images found in {}", args.images.display()));
    }
    let summary_path = args
        .summary
        .unwrap_or_else(|| args.out_dir.join("summary.json"));
    let outputs = batch_outputs(&images, &args.out_dir, &summary_path)?;
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("{}: {e}", args.out_dir.display()))?;

    let outcomes = run_batch(&detector, &images);

    let mut n_ok = 0usize;
    let mut n_complete = 0usize;
    let mut items = Vec::with_capacity(outcomes.len());
    for (outcome, output) in outcomes.iter().zip(&outputs) {
        let item = summarize_outcome(outcome, output)?;
        if outcome.result.is_some() {
            n_ok += 1;
        }
        if outcome
            .result
            .as_ref()
            .and_then(|r| r.board_frame)
            .is_some_and(|f| f.complete)
        {
            n_complete += 1;
        }
        items.push(item);
    }

    let summary = serde_json::json!({
        "n_images": outcomes.len(),
        "n_ok": n_ok,
        "n_complete": n_complete,
        "items": items,
    });
    let summary_json = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
    std::fs::write(&summary_path, summary_json)
        .map_err(|e| format!("{}: {e}", summary_path.display()))?;

    eprintln!(
        "batch: {} images, {n_ok} detected, {n_complete} complete -> {}",
        outcomes.len(),
        summary_path.display()
    );
    match outcomes.len() - n_ok {
        0 => Ok(()),
        n_failed => Err(format!(
            "{n_failed} of {} images failed; the summary says why",
            outcomes.len()
        )),
    }
}

/// The result file `<out_dir>/<stem>.json` of each image, or an error when
/// two of them, or one and the summary, are the same file.
fn batch_outputs(
    images: &[PathBuf],
    out_dir: &Path,
    summary_path: &Path,
) -> Result<Vec<PathBuf>, String> {
    // Names that differ in case only are one file on some file systems.
    let key = |path: &Path| {
        std::path::absolute(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .to_string_lossy()
            .to_lowercase()
    };
    let mut writers = HashMap::from([(key(summary_path), "the summary".to_string())]);
    let mut outputs = Vec::with_capacity(images.len());
    for image in images {
        let mut name = image.file_stem().unwrap_or_default().to_os_string();
        name.push(".json");
        let output = out_dir.join(name);
        let writer = image.display().to_string();
        if let Some(other) = writers.insert(key(&output), writer.clone()) {
            return Err(format!(
                "{other} and {writer} would both be written to {}; rename one of them",
                output.display()
            ));
        }
        outputs.push(output);
    }
    Ok(outputs)
}

/// Write one batch outcome's result to `path` and return its compact summary
/// entry.
fn summarize_outcome(outcome: &BatchOutcome, path: &Path) -> Result<serde_json::Value, String> {
    match &outcome.result {
        Some(result) => {
            let json = serde_json::to_string_pretty(result).map_err(|e| e.to_string())?;
            std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(serde_json::json!({
                "image": outcome.image.display().to_string(),
                "ok": true,
                "markers": result.detected_markers.len(),
                "decoded": decoded_count(result),
                "board_complete": result.board_frame.map(|f| f.complete),
                "output": path.display().to_string(),
            }))
        }
        None => Ok(serde_json::json!({
            "image": outcome.image.display().to_string(),
            "ok": false,
            "error": outcome.error,
        })),
    }
}

fn run_example(args: ExampleArgs) -> Result<(), String> {
    if args.list || args.name.is_none() {
        eprintln!("available example recipes:");
        for (name, _) in cli::EXAMPLE_RECIPES {
            println!("{name}");
        }
        return Ok(());
    }
    let name = args.name.expect("checked above");
    let text = cli::example_recipe(&name)
        .ok_or_else(|| format!("unknown example '{name}' (see --list)"))?;
    match &args.out {
        Some(path) => {
            std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!("wrote {} -> {}", name, path.display());
        }
        None => print!("{text}"),
    }
    Ok(())
}

fn load_recipe(path: &Path) -> Result<TargetRecipe, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        TargetRecipe::parse_json(&text).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        TargetRecipe::parse_toml(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn load_overlay(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        toml::from_str::<serde_json::Value>(&text).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        serde_json::from_str::<serde_json::Value>(&text)
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn complete_note(board_complete: Option<bool>) -> &'static str {
    match board_complete {
        Some(true) => ", board complete",
        Some(false) => ", board INCOMPLETE",
        None => "",
    }
}
