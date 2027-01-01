"""Build the instrumented detectors from pinned commits, in a disposable copy.

Nothing in the ringgrid or radsym checkout is changed, and what is checked out
there does not matter: the sources are exported from the commits below.
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "tools/out" / HERE.name
SRC = OUT / "src"
RADSYM = OUT / "radsym"
RS = SRC / "crates/ringgrid/src"
RINGGRID_COMMIT = "732a2fe8"
RADSYM_COMMIT = "9d42db8"  # branch `ellipses`: radsym 0.9.0 plus voting with a known tilt


def export(repo, commit, dest, *paths):
    """Replace `paths` in `dest` by their state at `commit`."""
    known = subprocess.run(
        ["git", "-C", repo, "cat-file", "-e", commit + "^{commit}"], check=False
    )
    if known.returncode:
        sys.exit(f"{repo} has no commit {commit}; e02 is defined for that commit only")
    for path in paths:
        target = dest / path
        shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", repo, "archive", commit, *paths], check=True, capture_output=True
    )
    # -m: new modification times, so that Cargo rebuilds what was patched before.
    subprocess.run(["tar", "-xm", "-C", dest], input=archive.stdout, check=True)


def patch(name, before, after):
    path = RS / (name + ".rs")
    code = path.read_text()
    assert code.count(before) == 1, (name, before)
    path.write_text(code.replace(before, after))


def build(name, locked=True):
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "ringgrid",
            "--features",
            "cli,parallel",
            "--bin",
            "ringgrid",
            *(["--locked"] if locked else []),
        ],
        cwd=SRC,
        check=True,
    )
    shutil.copy2(SRC / "target/release/ringgrid", OUT / name)


if __name__ == "__main__":
    export(
        ROOT,
        RINGGRID_COMMIT,
        SRC,
        "Cargo.toml",
        "Cargo.lock",
        "crates/ringgrid",
        "crates/ringgrid-cli",
        "xtask",
    )
    export(ROOT.parent / "radsym", RADSYM_COMMIT, RADSYM, "Cargo.toml", "crates")
    build("stock")
    shutil.copy2(HERE / "oracle.rs", RS / "oracle.rs")
    with (RS / "lib.rs").open("a") as f:
        f.write("\nmod oracle;\n")
    fit = "pipeline/fit_decode"
    patch(
        fit,
        "let select_elapsed = select_start.elapsed();",
        """
    use crate::oracle::{on,scene,near};
    let mut proposals=proposals;
    for p in &proposals { eprintln!("TRACE prop {} {}",p.x,p.y); }
    if on("snap") {
        for p in &mut proposals {
            if let Some(c)=near(p.x as f64,p.y as f64) { [p.x,p.y]=c.p.map(|x|x as f32); }
        }
    }
    if on("add") {
        for c in scene().cells.iter().filter(|c|c.visible) {
            if !proposals.iter().any(|p|near(p.x as f64,p.y as f64).is_some_and(|t|t.id==c.id)) {
                proposals.push(Proposal{x:c.p[0] as f32,y:c.p[1] as f32,score:0.});
            }
        }
    }
    let select_elapsed = select_start.elapsed();""",
    )
    patch(
        fit,
        "ctx.config.marker_scale().nominal_outer_radius_px(),",
        """crate::oracle::near(proposal.x as f64,proposal.y as f64)
        .filter(|_|crate::oracle::on("scale")).map(|c|c.radius as f32)
        .unwrap_or_else(||ctx.config.marker_scale().nominal_outer_radius_px()),""",
    )
    patch(
        fit,
        "let marker = marker_from_outer_fit",
        """let mut fit=fit;
    if crate::oracle::on("id") && let Some(c)=crate::oracle::near(fit.outer.cx,fit.outer.cy) {
        let rot=(8.+c.shift(&fit.outer)).rem_euclid(16.);
        fit.decode_result=Some(crate::marker::decode::DecodeResult{id:c.id,
            raw_word:c.word.rotate_left(rot.floor() as u32),rotation:rot as f32});
    }
    let marker = marker_from_outer_fit""",
    )
    patch(
        fit,
        "let accepted_before_dedup = markers.len();",
        """
    for m in &mut markers {
        eprintln!("TRACE fit {} {} {}",m.center[0],m.center[1],m.id.map_or(-1,|i|i as i32));
        if on("center") && let Some(c)=near(m.center[0],m.center[1]) { m.center=c.p; }
    }
    let accepted_before_dedup = markers.len();""",
    )
    patch(
        fit,
        "dedup_by_id(&mut markers);",
        """dedup_by_id(&mut markers);
    for m in &markers {eprintln!("TRACE keep {} {} {}",m.center[0],m.center[1],m.id.map_or(-1,|i|i as i32));}""",
    )
    dec = "marker/decode"
    patch(
        dec,
        "let n = config.samples_per_sector;",
        """let n = config.samples_per_sector;
    let gt=crate::oracle::near(ellipse.cx,ellipse.cy);""",
    )
    patch(
        dec,
        "match sampler.sample_checked(x as f32, y as f32) {",
        """let (x,y)=if let Some(c)=gt.filter(|_|crate::oracle::on("map")){
                    c.point(theta-std::f64::consts::PI,r*5.376)
                }else{(x,y)};
                match sampler.sample_checked(x as f32, y as f32) {""",
    )
    patch(
        dec,
        "// Grid sector `s` averages",
        """let best_p=if let Some(c)=gt.filter(|_|crate::oracle::on("phase")){
        let shift=if crate::oracle::on("map"){0.}else{c.shift(ellipse)};
        ((n as f64*(shift+0.5)-core_start as f64-0.5*core as f64).round() as i64).rem_euclid(n as i64) as usize
    }else{best_p};
    // Grid sector `s` averages""",
    )
    patch(
        dec,
        "phase: centre - 0.5,",
        """phase: centre - 0.5 + gt.filter(|_|crate::oracle::on("map")).map_or(0.,|c|(8.+c.shift(ellipse)) as f32),""",
    )
    patch(
        "pipeline/joint_center",
        "let Some(view) = result.homography.and_then(View::new) else {",
        """if crate::oracle::on("seed"){return;}
    let h=if crate::oracle::on("view"){result.homography.map(|_|crate::oracle::scene().h)}else{result.homography};
    let Some(view) = h.and_then(View::new) else {""",
    )
    prop = "proposal/mod"
    patch(
        prop,
        "suppress_within(\n        peaks,",
        """let peaks=peaks.inspect(|p|eprintln!("TRACE peak {} {}",p.x,p.y));
    suppress_within(
        peaks,""",
    )
    patch(
        "pipeline/anchor/mod",
        "match evidence {",
        """if crate::oracle::on("origin") {
        // Keep the relative labels, require consistency of every matched interior point.
        let pairs:Vec<_>=entries.iter().filter_map(|(c,p)|{
            let cell=target.lattice_coord_of_id(crate::oracle::near(p[0],p[1])?.id)?;
            Some((*c,cell))
        }).collect();
        if pairs.len()>=4 {
            let (c,b)=pairs[0];
            for &g in symmetry_table(target.lattice_kind()).iter(){
                let r=g.apply(c);
                let cm=CoordMap::new(g,[b.u-r.u,b.v-r.v]);
                if pairs.iter().all(|(a,b)|cm.apply(*a)==*b)
                    && let Some(h)=placement_homography(&entries,cm,target){
                    eprintln!("TRACE origin 0 0");
                    return Some(OriginResolution{coord_map:cm,h});
                }
            }
        }
    }
    match evidence {""",
    )
    patch(
        prop,
        "// Translate min_vote_frac",
        """let mut adjusted=config.clone();
    if crate::oracle::on("loose"){adjusted.min_distance*=0.5;}
    let config=&adjusted;
    // Translate min_vote_frac""",
    )
    patch(
        dec,
        "let band = sample_code_band(&sampler, outer_ellipse, config);",
        """let exact=crate::oracle::near(outer_ellipse.cx,outer_ellipse.cy).filter(|_|crate::oracle::on("ellipse")).map(|c|{
        let [cx,cy,a,b,angle]=c.ellipse;
        Ellipse{cx,cy,a,b,angle}
    });
    let mut band = sample_code_band(&sampler, exact.as_ref().unwrap_or(outer_ellipse), config);
    if let Some(e)=exact && let Some(c)=crate::oracle::near(e.cx,e.cy){
        band.phase+= (c.shift(outer_ellipse)-c.shift(&e)) as f32;
    }""",
    )
    patch(
        fit,
        "CandidateOutcome {\n        result,",
        """if let Err(reason)=&result{
        eprintln!("TRACE reject {} {} {}",proposal.x,proposal.y,reason.code());
    }
    CandidateOutcome {
        result,""",
    )
    patch(
        fit,
        "let mut markers: Vec<MarkerRecord> = Vec::new();",
        """for p in &proposals{eprintln!("TRACE input {} {}",p.x,p.y);}
    let mut markers: Vec<MarkerRecord> = Vec::new();""",
    )

    patch(
        "detector/outer_fit/mod",
        "if outer_estimate.status != OuterStatus::Ok",
        """let mut outer_estimate=outer_estimate;
    if crate::oracle::ray_model(center_prior).is_some(){
        outer_estimate.status=OuterStatus::Ok;
        outer_estimate.polarity=Some(Polarity::Pos);
        outer_estimate.hypotheses=vec![OuterHypothesis{r_outer_px:r_expected,peak_strength:1.,theta_consistency:1.,radius_model:None}];
    }
    if outer_estimate.status != OuterStatus::Ok""",
    )
    patch(
        "detector/outer_fit/sampling",
        "let r_star = hyp.r_outer_px;",
        """if let Some([cx,cy,a,b,angle])=crate::oracle::ray_model(center_prior) {
        let (s,c)=angle.sin_cos();
        let dx=center_prior[0] as f64-cx;
        let dy=center_prior[1] as f64-cy;
        let (u,v)=((c*dx+s*dy)/a,(c*dy-s*dx)/b);
        return collect(&|theta|{
            let (y,x)=(theta as f64-angle).sin_cos();
            let (p,q)=(x/a,y/b);
            let aa=p*p+q*q;
            let bb=u*p+v*q;
            ((-bb+(bb*bb+aa*(1.-u*u-v*v)).max(0.).sqrt())/aa) as f32
        });
    }
    let r_star = hyp.r_outer_px;""",
    )

    build("locked")
    with (SRC / "Cargo.toml").open("a") as f:
        f.write(
            f'\n[patch.crates-io]\nradsym = {{ path = "{RADSYM}/crates/radsym" }}\n'
        )
    patch(
        prop,
        "radsym::rsd_response_fused(gradient, &rsd_config).ok()",
        """if crate::oracle::on("tilt") || crate::oracle::on("bank"){
        let [q,a]=crate::oracle::scene().tilt;
        let tilts=if crate::oracle::on("bank"){radsym::Tilt::all_directions(0.5,6)}
            else{vec![radsym::Tilt::new(q,a)]};
        return radsym::rsd_response_fused_tilted(gradient,&rsd_config,&tilts).ok();
    }
    radsym::rsd_response_fused(gradient, &rsd_config).ok()""",
    )
    build("local", False)
