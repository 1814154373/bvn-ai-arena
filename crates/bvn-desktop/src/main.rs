#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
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
use std::ffi::OsStr;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
use tao::platform::windows::WindowExtWindows;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
#[cfg(windows)]
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
#[cfg(windows)]
const MB_OK: u32 = 0x0000_0000;
#[cfg(windows)]
const MB_ICONERROR: u32 = 0x0000_0010;

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[cfg(windows)]
#[link(name = "advapi32")]
extern "system" {}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(security_attributes: *mut core::ffi::c_void, name: *const u16) -> isize;
    fn SetInformationJobObject(
        job: isize,
        info_class: u32,
        info: *const core::ffi::c_void,
        info_len: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: isize, process: isize) -> i32;
    fn CloseHandle(handle: isize) -> i32;
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn MessageBoxW(hwnd: isize, text: *const u16, caption: *const u16, utype: u32) -> i32;
}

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
struct ProcessJob(isize);

#[cfg(windows)]
impl ProcessJob {
    fn create_kill_on_close() -> Option<Self> {
        unsafe {
            let job = CreateJobObjectW(core::ptr::null_mut(), core::ptr::null());
            if job == 0 {
                return None;
            }
            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                &info as *const _ as *const core::ffi::c_void,
                core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self(job))
        }
    }

    fn assign(&self, child: &Child) {
        unsafe {
            let _ = AssignProcessToJobObject(self.0, child.as_raw_handle() as isize);
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessJob {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                CloseHandle(self.0);
            }
            self.0 = 0;
        }
    }
}

fn report_fatal_error(msg: &str) {
    eprintln!("{}", msg);
    #[cfg(windows)]
    {
        let text: Vec<u16> = OsStr::new(msg)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let title: Vec<u16> = OsStr::new("BVN AI Arena 启动失败")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            MessageBoxW(0, text.as_ptr(), title.as_ptr(), MB_OK | MB_ICONERROR);
        }
    }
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
    if cwd.join("viewer").join("dashboard.html").is_file()
        && cwd.join("data").join("rules").join("sports_v1.json").is_file()
    {
        return Some(cwd);
    }
    None
}

fn find_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost free port");
    listener.local_addr().expect("local addr").port()
}

struct BackendHandle {
    child: Child,
    stderr_log: PathBuf,
    #[cfg(windows)]
    _job: Option<ProcessJob>,
}

fn spawn_backend(root: &Path, port: u16) -> Result<BackendHandle, String> {
    let venv_py = root.join(".venv").join("Scripts").join("python.exe");
    let py_exe = if venv_py.is_file() {
        venv_py
    } else {
        PathBuf::from("python")
    };

    let stderr_log = std::env::temp_dir().join(format!("bvn-desktop-{}.stderr.log", std::process::id()));
    let stderr_file = std::fs::File::create(&stderr_log)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(&py_exe);
    cmd.current_dir(root)
        .args([
            "-m",
            "bvn_arena.dashboard_server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--project-root",
        ])
        .arg(root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_file);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = cmd
        .spawn()
        .map_err(|e| format!("无法启动本地 Python 赛事后端 ({:?}): {}", py_exe, e))?;

    #[cfg(windows)]
    let job = {
        let j = ProcessJob::create_kill_on_close();
        if let Some(ref handle) = j {
            handle.assign(&child);
        }
        j
    };

    Ok(BackendHandle {
        child,
        stderr_log,
        #[cfg(windows)]
        _job: job,
    })
}

fn check_health(port: u16) -> bool {
    let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(150)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    buf.starts_with("HTTP/1.0 200")
        || buf.starts_with("HTTP/1.1 200")
            && buf.contains("\"ok\"")
            && buf.contains("true")
}

fn read_stderr_tail(path: &Path) -> String {
    let Ok(content) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let tail: String = trimmed.chars().rev().take(800).collect::<String>().chars().rev().collect();
    format!("\n\n后端输出：\n{}", tail)
}

fn wait_for_server(port: u16, handle: &mut BackendHandle, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(status)) = handle.child.try_wait() {
            let tail = read_stderr_tail(&handle.stderr_log);
            return Err(format!(
                "本地后端服务提前退出 (exit code: {:?}){}",
                status.code(),
                tail
            ));
        }
        if check_health(port) {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(80));
    }
    let tail = read_stderr_tail(&handle.stderr_log);
    Err(format!(
        "等待本地赛事后端 /api/health 就绪超时 (10s)。请确认已运行 `uv sync` 配置环境。{}",
        tail
    ))
}

fn stop_backend(handle: &mut Option<BackendHandle>) {
    if let Some(mut h) = handle.take() {
        let _ = h.child.kill();
        let _ = h.child.wait();
        let _ = std::fs::remove_file(&h.stderr_log);
        // Dropping `h._job` closes the Windows Job Object and terminates any
        // remaining descendant bot worker processes automatically.
    }
}

fn main() {
    let root = match locate_project_root() {
        Some(r) => r,
        None => {
            report_fatal_error("未能定位 bvn-ai-arena 项目根目录（缺少 viewer/dashboard.html 或 data/rules/sports_v1.json）。");
            std::process::exit(1);
        }
    };

    let port = find_free_port();
    let mut backend = match spawn_backend(&root, port) {
        Ok(h) => Some(h),
        Err(msg) => {
            report_fatal_error(&msg);
            std::process::exit(1);
        }
    };

    if let Err(msg) = wait_for_server(port, backend.as_mut().unwrap(), Duration::from_secs(10)) {
        stop_backend(&mut backend);
        report_fatal_error(&msg);
        std::process::exit(1);
    }

    let url = format!("http://127.0.0.1:{}/", port);
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("BVN AI Arena — 赛季管理 · Elo 联赛 · 跨届友谊赛")
        .with_inner_size(LogicalSize::new(1420.0, 880.0))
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
