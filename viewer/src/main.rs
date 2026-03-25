use clap::Parser;
use std::{fs::File, path::PathBuf};
use viewer::{open_window, InputSource, RenderConfig};

#[derive(Debug, Parser)]
#[command(author, version, about)]
struct Opt {
    input: PathBuf,
    scene: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    no_vsync: bool,
    #[arg(long, default_value_t = false)]
    hdr: bool,
}

fn try_find_scene_file(input: &PathBuf, depth: u32) -> Option<PathBuf> {
    if let Some(parent) = input.parent() {
        let scene = parent.join("cameras.json");
        if scene.exists() {
            return Some(scene);
        }
        if depth == 0 {
            return None;
        }
        return try_find_scene_file(&parent.to_path_buf(), depth - 1);
    }
    return None;
}

#[cfg(not(target_arch = "wasm32"))]
#[pollster::main]
async fn main() {
    let mut opt = Opt::parse();

    if opt.scene.is_none() {
        opt.scene = try_find_scene_file(&opt.input, 2);
        log::warn!("No scene file specified, using {:?}", opt.scene);
    }

    let input = if opt.input.is_dir() {
        InputSource::Path(opt.input.clone())
    } else {
        let data_file = File::open(&opt.input).unwrap();
        InputSource::File(data_file)
    };

    let scene_file = opt.scene.as_ref().map(|p| File::open(p).unwrap());

    if opt.no_vsync {
        log::info!("V-sync disabled");
    }

    open_window(
        input,
        scene_file,
        RenderConfig {
            no_vsync: opt.no_vsync,
            hdr: opt.hdr,
        },
        Some(opt.input),
        opt.scene,
    )
    .await;
}

#[cfg(target_arch = "wasm32")]
fn main() {
    std::panic::set_hook(Box::new(console_error_panic_hook::hook));
    console_log::init().expect("could not initialize logger");
}
