//! Physical-pixel Win32 desktop. No window handles cross thread boundaries.

pub(crate) mod gdi;
mod input;

use std::{
    io,
    ptr::{null, null_mut},
};
use windows_sys::{
    Win32::{
        Foundation::{HWND, LPARAM, POINT, RECT},
        Graphics::Gdi::{EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFOEXW},
        UI::{
            HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI},
            Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON, VK_RBUTTON},
            WindowsAndMessaging::*,
        },
    },
    core::{PCWSTR, w},
};

use super::*;
use gdi::{Dib, PhysicalPixels};
pub(crate) use input::is_own_input;

pub(crate) const PILL_PROPERTY: PCWSTR = w!("DeskDive.Pill");

#[derive(Clone)]
pub struct Win32Desktop {
    core: Arc<DesktopCore>,
}

fn backend(error: io::Error) -> DesktopError {
    DesktopError::Backend(error.to_string())
}

impl Win32Desktop {
    pub fn new() -> Result<Self, DesktopError> {
        let desktop = Self {
            core: Arc::default(),
        };
        desktop.monitors()?;
        // Probe the actual input desktop. A service may have display metrics
        // but no permission to read pixels from the interactive session.
        Dib::capture(Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        })
        .map_err(|error| DesktopError::Unavailable(error.to_string()))?;
        Ok(desktop)
    }
}

fn rect(raw: RECT) -> Rect {
    Rect {
        x: raw.left,
        y: raw.top,
        width: raw.right.abs_diff(raw.left),
        height: raw.bottom.abs_diff(raw.top),
    }
}

unsafe extern "system" fn collect_monitor(
    monitor: HMONITOR,
    _: HDC,
    _: *mut RECT,
    data: LPARAM,
) -> i32 {
    // EnumDisplayMonitors invokes the callback synchronously.
    unsafe { &mut *(data as *mut Vec<HMONITOR>) }.push(monitor);
    1
}

fn monitor_info(monitor: HMONITOR) -> Result<MonitorInfo, DesktopError> {
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(monitor, (&raw mut info).cast()) } == 0 {
        return Err(backend(io::Error::last_os_error()));
    }
    let (mut dpi, mut vertical) = (0, 0);
    let result = unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dpi, &mut vertical) };
    if result < 0 || dpi == 0 {
        return Err(DesktopError::Backend(format!(
            "GetDpiForMonitor: {result:#x}"
        )));
    }
    let device = info
        .szDevice
        .split(|&ch| ch == 0)
        .next()
        .unwrap_or_default();
    Ok(MonitorInfo {
        id: String::from_utf16_lossy(device),
        bounds: rect(info.monitorInfo.rcMonitor),
        scale_factor: f64::from(dpi) / 96.0,
        primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0,
    })
}

pub(crate) fn exclude_from_capture(hwnd: HWND) -> bool {
    let mut actual = WDA_NONE;
    unsafe {
        SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) != 0
            && GetWindowDisplayAffinity(hwnd, &mut actual) != 0
            && actual == WDA_EXCLUDEFROMCAPTURE
    }
}

fn probe_exclusion() -> bool {
    unsafe {
        let hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            w!("STATIC"),
            null(),
            WS_POPUP,
            0,
            0,
            1,
            1,
            null_mut(),
            null_mut(),
            null_mut(),
            null(),
        );
        if hwnd.is_null() {
            return false;
        }
        let excluded = exclude_from_capture(hwnd);
        DestroyWindow(hwnd);
        excluded
    }
}

impl Driver for Win32Desktop {
    fn core(&self) -> &DesktopCore {
        &self.core
    }

    fn monitors(&self) -> Result<Vec<MonitorInfo>, DesktopError> {
        let _pixels = PhysicalPixels::enter().map_err(backend)?;
        let mut handles: Vec<HMONITOR> = Vec::new();
        let ok = unsafe {
            EnumDisplayMonitors(
                null_mut(),
                null(),
                Some(collect_monitor),
                (&raw mut handles) as LPARAM,
            )
        };
        if ok == 0 || handles.is_empty() {
            return Err(DesktopError::Unavailable(format!(
                "EnumDisplayMonitors: {}",
                io::Error::last_os_error()
            )));
        }
        let mut monitors = handles
            .into_iter()
            .map(monitor_info)
            .collect::<Result<Vec<_>, _>>()?;
        // A change in enumeration order alone does not invalidate a frame.
        monitors.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(monitors)
    }

    fn capture(&self, bounds: Rect) -> Result<RgbaImage, DesktopError> {
        Dib::capture(bounds).map_err(backend)
    }

    fn active_window(&self) -> Result<Option<WindowInfo>, DesktopError> {
        let _pixels = PhysicalPixels::enter().map_err(backend)?;
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return Ok(None);
            }
            let mut title = vec![0; GetWindowTextLengthW(hwnd) as usize + 1];
            let length = GetWindowTextW(hwnd, title.as_mut_ptr(), title.len() as i32);
            let mut class = [0; 256];
            let class_len = GetClassNameW(hwnd, class.as_mut_ptr(), class.len() as i32);
            let mut bounds = RECT::default();
            Ok(Some(WindowInfo {
                id: format!("{hwnd:p}"),
                title: String::from_utf16_lossy(&title[..length as usize]),
                app: (class_len > 0)
                    .then(|| String::from_utf16_lossy(&class[..class_len as usize])),
                bounds: (GetWindowRect(hwnd, &mut bounds) != 0).then(|| rect(bounds)),
            }))
        }
    }

    fn pointer(&self) -> Result<Option<(i32, i32, bool, bool)>, DesktopError> {
        // An unaware thread reads DPI-virtualized coordinates on scaled monitors.
        let _pixels = PhysicalPixels::enter().map_err(backend)?;
        let mut point = POINT::default();
        unsafe {
            if GetPhysicalCursorPos(&mut point) == 0 {
                return Err(backend(io::Error::last_os_error()));
            }
            Ok(Some((
                point.x,
                point.y,
                GetAsyncKeyState(VK_LBUTTON.into()) < 0,
                GetAsyncKeyState(VK_RBUTTON.into()) < 0,
            )))
        }
    }

    fn move_to(&self, x: i32, y: i32) -> Result<(), DesktopError> {
        input::move_to(x, y)
    }

    fn button(&self, button: MouseButton, pressed: bool) -> Result<(), DesktopError> {
        input::button(button, pressed)
    }

    fn wheel(&self, delta: i32) -> Result<(), DesktopError> {
        input::wheel(delta)
    }

    fn key(&self, key: &str, pressed: bool) -> Result<(), DesktopError> {
        input::key(key, pressed)
    }

    async fn type_text(&self, text: &str) -> Result<(), DesktopError> {
        driver::type_chars(text, input::type_char).await
    }

    fn input_events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>> {
        input::events()
    }

    fn caps(&self) -> Capabilities {
        Capabilities {
            capture: true,
            capture_exclusion: probe_exclusion(),
            input_injection: true,
            physical_input_monitoring: input::Hooks::install().is_ok(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn physical_cursor() -> (i32, i32) {
        let _pixels = PhysicalPixels::enter().unwrap();
        let mut point = POINT::default();
        assert_ne!(unsafe { GetPhysicalCursorPos(&mut point) }, 0);
        (point.x, point.y)
    }

    // Mixed-scale layouts (for example 100% beside 125%) are the regression
    // case, and CI runners have one unscaled display. Run on real hardware:
    // cargo test --locked pointer_lands_and_reads_back -- --ignored
    #[test]
    #[ignore = "moves the real cursor across every monitor"]
    fn pointer_lands_and_reads_back_on_every_monitor() {
        let desktop = Win32Desktop::new().unwrap();
        let start = physical_cursor();
        let mut failures = Vec::new();
        for monitor in desktop.monitors().unwrap() {
            let Rect {
                x,
                y,
                width,
                height,
            } = monitor.bounds;
            let at = |fx: i64, fy: i64| {
                (
                    x + (i64::from(width) * fx / 10) as i32,
                    y + (i64::from(height) * fy / 10) as i32,
                )
            };
            for target in [at(1, 1), at(5, 5), at(9, 9)] {
                desktop.move_to(target.0, target.1).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(30));
                let landed = physical_cursor();
                let reported = desktop.pointer().unwrap().map(|(x, y, ..)| (x, y));
                if landed != target || reported != Some(target) {
                    failures.push(format!(
                        "{} at {}x: target {target:?}, landed {landed:?}, reported {reported:?}",
                        monitor.id, monitor.scale_factor
                    ));
                }
            }
        }
        let _ = desktop.move_to(start.0, start.1);
        assert!(failures.is_empty(), "{failures:#?}");
    }

    // pointer() must enter PhysicalPixels itself: a DPI-unaware caller would
    // otherwise read virtualized coordinates on a scaled monitor.
    // cargo test --locked pointer_reports_physical_pixels -- --ignored
    #[test]
    #[ignore = "moves the real cursor and requires a scaled monitor"]
    fn pointer_reports_physical_pixels_from_an_unaware_thread() {
        use windows_sys::Win32::UI::HiDpi::{
            DPI_AWARENESS_CONTEXT_UNAWARE, SetThreadDpiAwarenessContext,
        };

        let desktop = Win32Desktop::new().unwrap();
        let monitor = desktop
            .monitors()
            .unwrap()
            .into_iter()
            .max_by(|a, b| a.scale_factor.total_cmp(&b.scale_factor))
            .unwrap();
        if (monitor.scale_factor - 1.0).abs() < f64::EPSILON {
            eprintln!("skipped: no scaled monitor");
            return;
        }
        let target = (
            monitor.bounds.x + monitor.bounds.width as i32 / 2,
            monitor.bounds.y + monitor.bounds.height as i32 / 2,
        );
        let start = physical_cursor();
        desktop.move_to(target.0, target.1).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let previous = unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_UNAWARE) };
        assert!(!previous.is_null(), "{}", io::Error::last_os_error());
        let reported = desktop.pointer().unwrap().map(|(x, y, ..)| (x, y));
        unsafe { SetThreadDpiAwarenessContext(previous) };
        let _ = desktop.move_to(start.0, start.1);
        assert_eq!(
            reported,
            Some(target),
            "{} at {}x",
            monitor.id,
            monitor.scale_factor
        );
    }
}
