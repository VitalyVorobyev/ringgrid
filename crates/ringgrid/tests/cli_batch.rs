//! `ringgrid batch`: every image's result is kept, and a failed image makes
//! the run fail.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Batch {
    dir: PathBuf,
}

impl Batch {
    /// A fresh directory with a target and one file per `images` entry: a
    /// small blank image, or garbage when the name starts with `bad`.
    fn new(name: &str, images: &[&str]) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-batch-{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::write(
            dir.join("target.json"),
            ringgrid::TargetLayout::default_hex().to_json_string(),
        )
        .unwrap();
        for image in images {
            let path = dir.join("images").join(image);
            if image.starts_with("bad") {
                fs::write(path, b"not an image").unwrap();
            } else {
                image::GrayImage::new(32, 32).save(path).unwrap();
            }
        }
        Self { dir }
    }

    fn run(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ringgrid"))
            .args(["batch", "--marker-diameter", "32", "--images"])
            .arg(self.dir.join("images"))
            .arg("--target")
            .arg(self.dir.join("target.json"))
            .arg("--out-dir")
            .arg(self.dir.join("out"))
            .output()
            .unwrap()
    }

    fn summary(&self) -> serde_json::Value {
        let text = fs::read_to_string(self.dir.join("out/summary.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }
}

#[test]
fn results_and_summary_are_written() {
    let batch = Batch::new("ok", &["a.png", "b.jpg"]);
    assert!(batch.run().status.success());
    assert!(batch.dir.join("out/a.json").exists());
    assert!(batch.dir.join("out/b.json").exists());
    assert_eq!(batch.summary()["n_ok"], 2);
}

#[test]
fn colliding_outputs_are_an_error_before_any_work() {
    for (name, images) in [
        ("stems", ["a.png", "a.jpg"]),
        ("summary", ["a.png", "summary.png"]),
    ] {
        let batch = Batch::new(name, &images);
        let output = batch.run();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{name}: {stderr}");
        assert!(stderr.contains("would both be written to"), "{stderr}");
        assert!(!batch.dir.join("out").exists(), "{name}: nothing written");
    }
}

#[test]
fn a_failed_image_fails_the_run_after_the_others() {
    let batch = Batch::new("failed", &["bad.png", "good.png"]);
    let output = batch.run();
    assert!(!output.status.success());
    assert!(batch.dir.join("out/good.json").exists());
    let summary = batch.summary();
    assert_eq!(summary["n_images"], 2);
    assert_eq!(summary["n_ok"], 1);
    assert_eq!(summary["items"][0]["ok"], false);
}
