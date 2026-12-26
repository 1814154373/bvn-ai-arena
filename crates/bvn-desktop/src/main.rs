#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
use tao::platform::windows::WindowExtWindows;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
#[link(name = "advapi32")]
extern "system" {}

#[cfg(windows)]
#[link(name = "dwmapi")]
extern "system" {
    fn DwmSetWindowAttribute(
        hwnd: isize,
        dw_attribute: u32,
        pv_attribute: *const i32,
        cb_attribute: u32,
    ) -> i32;
}

#[cfg(windows)]
fn apply_titlebar_theme(hwnd: isize, mode: &str) {
    let (dark, caption_color, text_color, border_color): (i32, i32, i32, i32) = match mode {
        // Win11 COLORREF = 0x00BBGGRR
        "aurora" => (1, 0x001E_120E, 0x00FB_F2EE, 0x0038_2820),
        "mist" => (0, 0x00FB_F8F5, 0x0030_2014, 0x00E4_DCE0),
        _ => (0, 0x00F2_F6F7, 0x0025_1C18, 0x00DB_DFE4), // warm paper #f7f6f2
    };
    unsafe {
        let _ = DwmSetWindowAttribute(hwnd, 20, &dark as *const i32, 4);
        let _ = DwmSetWindowAttribute(hwnd, 19, &dark as *const i32, 4);
        let _ = DwmSetWindowAttribute(hwnd, 34, &border_color as *const i32, 4);
        let _ = DwmSetWindowAttribute(hwnd, 35, &caption_color as *const i32, 4);
        let _ = DwmSetWindowAttribute(hwnd, 36, &text_color as *const i32, 4);
    }
}

fn locate_project_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut cur = exe.parent().map(Path::to_path_buf)?;
    for _ in 0..5 {
        if cur.join("viewer").join("dashboard.html").is_file()
            && cur.join("data").join("rules").join("sports_v1.json").is_file()
        {
            return Some(cur);
        }
        if let Some(parent) = cur.parent() {
            cur = parent.to_path_buf();
        } else {
            break;
        }
    }
    let cwd = std::env::current_dir().ok()?;
    if cwd.join("viewer").join("dashboard.html").is_file() {
        return Some(cwd);
    }
    None
}

fn find_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost free port");
    listener.local_addr().expect("local addr").port()
}

fn spawn_backend(root: &Path, port: u16) -> Result<Child, String> {
    let venv_py = root.join(".venv").join("Scripts").join("python.exe");
    let py_exe = if venv_py.is_file() {
        venv_py
    } else {
        PathBuf::from("python")
    };

    let mut cmd = Command::new(&py_exe);
    cmd.current_dir(root)
        .args([
            "-m",
            "bvn_arena.dashboard_server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn()
        .map_err(|e| format!("无法启动本地 Python 赛事后端 ({:?}): {}", py_exe, e))
}

fn wait_for_server(port: u16, child: &mut Child, timeout: Duration) -> Result<(), String> {
    let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("本地后端服务提前退出 (exit code: {:?})", status.code()));
        }
        if TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(80));
    }
    Err("等待本地赛事后端启动超时 (10s)。请确认已运行 `uv sync` 配置环境。".to_string())
}

fn stop_backend(child: &mut Option<Child>) {
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn main() {
    let root = match locate_project_root() {
        Some(r) => r,
        None => {
            eprintln!("未能定位 bvn-ai-arena 项目根目录（缺少 viewer/dashboard.html）。");
            std::process::exit(1);
        }
    };

    let port = find_free_port();
    let mut backend = match spawn_backend(&root, port) {
        Ok(c) => Some(c),
        Err(msg) => {
            eprintln!("{}", msg);
            std::process::exit(1);
        }
    };

    if let Err(msg) = wait_for_server(port, backend.as_mut().unwrap(), Duration::from_secs(10)) {
        stop_backend(&mut backend);
        eprintln!("{}", msg);
        std::process::exit(1);
    }

    let url = format!("http://127.0.0.1:{}/", port);
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("BVN AI Arena — AI 格斗赛事与观战中心")
        .with_inner_size(LogicalSize::new(1320.0, 820.0))
        .with_min_inner_size(LogicalSize::new(1040.0, 660.0))
        .build(&event_loop)
        .expect("Failed to create native window");

    #[cfg(windows)]
    let hwnd = window.hwnd();
    #[cfg(windows)]
    apply_titlebar_theme(hwnd, "paper");

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .with_ipc_handler(move |req| {
            let body = req.body();
            if let Some(theme) = body.strip_prefix("theme:") {
                #[cfg(windows)]
                apply_titlebar_theme(hwnd, theme.trim());
            }
        })
        .build(&window)
        .expect("Failed to initialize Edge WebView2");

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                stop_backend(&mut backend);
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                stop_backend(&mut backend);
            }
            _ => {}
        }
    });
}
