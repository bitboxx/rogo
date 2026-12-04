//! Guards on the CI workflows. A workflow is only exercised when it runs, and
//! the release one runs on a tag, so a fault in it shows at release time.

use std::fs;
use std::path::Path;

/// The jobs of a workflow file as (name, body), comment lines dropped.
fn jobs(workflow: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut in_jobs = false;
    for line in workflow.lines() {
        if line.trim_start().starts_with('#') {
            continue;
        }
        if line == "jobs:" {
            in_jobs = true;
            continue;
        }
        if !in_jobs {
            continue;
        }
        let is_header =
            line.starts_with("  ") && !line.starts_with("   ") && line.trim_end().ends_with(':');
        if is_header {
            out.push((line.trim().trim_end_matches(':').to_string(), String::new()));
        } else if let Some((_, body)) = out.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

/// cargo checks out a git dependency whole, submodules included, and its
/// libgit2 refuses a path past 260 characters on Windows unless git's
/// `core.longpaths` is on. The llama.cpp tree holds such paths, so when the
/// bindings were pinned to a git revision every Windows job failed with
/// "path too long" before it compiled anything. A crates.io dependency ships
/// only the files the crate lists, so the rule binds only while Cargo.lock
/// names a git source.
#[test]
fn windows_jobs_allow_long_paths_while_a_dependency_comes_from_git() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflows = root.join(".github").join("workflows");
    // The published crate leaves .github/ out.
    if !workflows.is_dir() {
        return;
    }
    let lock = fs::read_to_string(root.join("Cargo.lock")).expect("Cargo.lock");
    if !lock.contains("source = \"git+") {
        return;
    }

    let mut windows_jobs = 0;
    let mut missing = Vec::new();
    for entry in fs::read_dir(&workflows).expect("the workflows directory") {
        let path = entry.expect("a workflow entry").path();
        let text = fs::read_to_string(&path).expect("a workflow file");
        for (name, body) in jobs(&text) {
            let on_windows = body.contains("windows-latest") || body.contains("windows-20");
            if !(on_windows && body.contains("cargo ")) {
                continue;
            }
            windows_jobs += 1;
            if !body.contains("git config --global core.longpaths true") {
                let file = path.file_name().expect("a file name").to_string_lossy();
                missing.push(format!("{file}: {name}"));
            }
        }
    }
    missing.sort();

    assert!(
        windows_jobs > 0,
        "found no Windows job that runs cargo: the job parser no longer reads the workflows"
    );
    assert!(
        missing.is_empty(),
        "Cargo.lock names a git dependency, and these Windows jobs run cargo without \
         `git config --global core.longpaths true`: {missing:?}"
    );
}
