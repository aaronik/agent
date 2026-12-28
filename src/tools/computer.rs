use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::agent::{CancellationToken, ImageAttachment};

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Status,
    Apps,
    OpenApp,
    Inspect,
    Press,
    Screenshot,
    Click,
    Scroll,
    Drag,
    Type,
    Key,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ComputerArgs {
    action: Action,
    /// App to launch/activate, or expected foreground app for selector press, type and key.
    bundle_id: Option<String>,
    /// Inspect or target the app menu bar instead of the focused window.
    menu_bar: Option<bool>,
    /// Preferred: exact AXIdentifier (identifier) from the latest inspect, with bundle_id only and matching menu_bar.
    identifier: Option<String>,
    /// Optional AX role to disambiguate an exact press label.
    role: Option<String>,
    /// Preferred for press: exact visible AX label from inspect, with bundle_id. No numeric control or inspection needed.
    label: Option<String>,
    /// One-use snapshot token for numeric press only; omit for live selectors.
    inspection: Option<String>,
    /// Numeric ID from the same inspection; invalid after input.
    control: Option<u32>,
    /// Latest screenshot token. Required for click, drag, scroll and wait_for.region_change.
    frame: Option<String>,
    /// Screenshot only: overlay a pixel grid labeled from the top-left. Defaults to false.
    grid: Option<bool>,
    /// Horizontal pixel position in the screenshot, from the left.
    x: Option<u32>,
    /// Vertical pixel position in the screenshot, from the top.
    y: Option<u32>,
    /// Drag destination in screenshot pixels.
    to_x: Option<u32>,
    /// Drag destination in screenshot pixels.
    to_y: Option<u32>,
    /// Click with the right button (defaults to left).
    #[serde(rename = "right_button")]
    _right_button: Option<bool>,
    /// Single or double click (defaults to 1).
    click_count: Option<u8>,
    /// Vertical scroll distance: negative up, positive down (±1–1200).
    pixels: Option<i32>,
    /// Text to insert without touching the clipboard (up to 512 UTF-16 code units).
    text: Option<String>,
    /// A–Z, 0–9, return, escape, tab, space, backspace, delete, left/right/up/down,
    /// home, end, pageup, or pagedown. Names are lowercase.
    key: Option<String>,
    /// Optional shortcut modifiers: cmd, shift, alt, ctrl.
    modifiers: Option<Vec<Modifier>>,
    /// Wait after input/open_app, or wait without sending input using inspect (AX) or screenshot (visual).
    wait_for: Option<WaitFor>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct WaitFor {
    /// Expected foreground app. Defaults to the action’s bundle_id; never inspect another app.
    bundle_id: Option<String>,
    /// Exact, untruncated focused window title. May be combined with a control condition.
    window_title: Option<String>,
    /// Case-sensitive substring of the focused window title. Use instead of window_title.
    window_title_contains: Option<String>,
    /// Exact AXIdentifier of a control to observe, not press.
    identifier: Option<String>,
    /// Exact AX role; use together with label instead of identifier.
    role: Option<String>,
    /// Exact, untruncated AX label; use together with role.
    label: Option<String>,
    /// With a control selector, also require its reported enabled state to equal this value.
    enabled: Option<bool>,
    /// Visual alternative to AX conditions. Compare this region to the supplied frame and wait for it to change and settle.
    region_change: Option<RegionChange>,
    /// Observation time budget in milliseconds, 1–10000. Default: 2500.
    #[schemars(range(min = 1, max = 10000))]
    timeout_ms: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct RegionChange {
    /// Left edge in screenshot pixels.
    x: u32,
    /// Top edge in screenshot pixels.
    y: u32,
    /// Region width in screenshot pixels (positive).
    width: u32,
    /// Region height in screenshot pixels (positive).
    height: u32,
    /// How long the changed region must stay still (milliseconds, default 400).
    #[schemars(range(min = 100, max = 5000))]
    settle_ms: Option<u32>,
}

impl WaitFor {
    fn validate(&self, allow_window_only: bool) -> Result<(), &'static str> {
        if !self.bundle_id.as_deref().is_some_and(valid_bundle) {
            return Err("wait_for requires a valid expected foreground bundle_id");
        }
        if self
            .timeout_ms
            .is_some_and(|ms| !(1..=10_000).contains(&ms))
        {
            return Err("wait_for timeout_ms must be between 1 and 10000");
        }
        let valid = |s: &str| !s.trim().is_empty() && !s.contains('\0');
        let control = match (&self.identifier, &self.role, &self.label) {
            (None, None, None) => false,
            (Some(id), None, None) if valid(id) => true,
            (None, Some(role), Some(label)) if valid(role) && valid(label) => true,
            _ => return Err("wait_for control requires either identifier or role + label"),
        };
        if let Some(region) = &self.region_change {
            if control
                || self.window_title.is_some()
                || self.window_title_contains.is_some()
                || self.enabled.is_some()
            {
                return Err("wait_for region_change cannot be combined with AX conditions");
            }
            if region.width == 0
                || region.height == 0
                || region.x.checked_add(region.width).is_none()
                || region.y.checked_add(region.height).is_none()
                || region
                    .settle_ms
                    .is_some_and(|ms| !(100..=5000).contains(&ms))
            {
                return Err(
                    "wait_for region_change requires a positive rectangle and settle_ms between 100 and 5000",
                );
            }
            return Ok(());
        }
        if (self.window_title.is_some() && self.window_title_contains.is_some())
            || [&self.window_title, &self.window_title_contains]
                .into_iter()
                .flatten()
                .any(|s| !valid(s))
        {
            return Err(
                "wait_for requires a nonempty window_title or window_title_contains, not both",
            );
        }
        if !control && self.enabled.is_some() {
            return Err("wait_for enabled requires a control selector");
        }
        if !control
            && self.window_title.is_none()
            && self.window_title_contains.is_none()
            && !allow_window_only
        {
            return Err(
                "input wait_for needs a window title condition or control selector; use inspect to wait for any app window",
            );
        }
        Ok(())
    }

    fn matches(&self, state: &Value) -> bool {
        if state["frontmost_app"]["bundle_id"].as_str() != self.bundle_id.as_deref()
            || state["scope"] != "window"
        {
            return false;
        }
        if let Some(title) = &self.window_title
            && (state["title_truncated"] == true || state["title"] != *title)
        {
            return false;
        }
        if let Some(text) = &self.window_title_contains
            && !state["title"]
                .as_str()
                .is_some_and(|title| title.trim_end_matches('…').contains(text))
        {
            return false;
        }
        if self.identifier.is_none() && self.role.is_none() {
            return true;
        }
        state["controls"].as_array().is_some_and(|rows| {
            rows.iter().any(|row| {
                let selected = match &self.identifier {
                    Some(id) => row["identifier"] == *id,
                    None => {
                        row["role"].as_str() == self.role.as_deref()
                            && row["label"].as_str() == self.label.as_deref()
                            && row["label_truncated"] != true
                    }
                };
                selected && self.enabled.is_none_or(|enabled| row["enabled"] == enabled)
            })
        })
    }
}

fn observe_after(
    mut reply: Value,
    wait: &WaitFor,
    cancel: &CancellationToken,
    mut probe: impl FnMut() -> Result<Value, String>,
) -> Result<Value, String> {
    let deadline = Instant::now() + Duration::from_millis(wait.timeout_ms.unwrap_or(2500).into());
    let mut state;
    let status = loop {
        if cancel.is_cancelled() {
            return Err("computer call cancelled; verify any input before retrying".into());
        }
        state = probe().unwrap_or_else(|error| json!({"observation_error": error}));
        if cancel.is_cancelled() {
            return Err("computer call cancelled; verify any input before retrying".into());
        }
        if wait.matches(&state) {
            break "matched";
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break "timed_out";
        }
        std::thread::sleep(Duration::from_millis(100).min(remaining));
        if Instant::now() >= deadline {
            break "timed_out";
        }
    };
    reply["wait"] = json!({"status":status, "state":state});
    Ok(reply)
}

struct VisualChange {
    baseline: String,
    stable: Option<(String, Duration)>,
    settle: Duration,
}

impl VisualChange {
    fn new(baseline: String, settle: Duration) -> Self {
        Self {
            baseline,
            stable: None,
            settle,
        }
    }

    fn sample(&mut self, hash: &str, elapsed: Duration) -> bool {
        if hash == self.baseline {
            self.stable = None;
        } else if let Some((previous, since)) = &self.stable
            && previous == hash
        {
            return elapsed - *since >= self.settle;
        } else {
            self.stable = Some((hash.to_owned(), elapsed));
        }
        false
    }
}

fn visual_reply(mut reply: Value, status: &str, mut state: Value) -> Value {
    if let Some(image) = state.as_object_mut().and_then(|state| state.remove("jpeg")) {
        reply["jpeg"] = image;
    }
    reply["wait"] = json!({"status":status, "state":state});
    reply
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Modifier {
    Cmd,
    Shift,
    Alt,
    Ctrl,
}

impl ComputerArgs {
    fn has_selector(&self) -> bool {
        self.identifier.is_some() || self.role.is_some() || self.label.is_some()
    }

    fn resolve(&self, scan: &Value, observed_id: Option<&str>) -> Result<u64, &'static str> {
        if scan["truncated"] != false {
            return Err("incomplete control scan; use a shortcut or a fresh snapshot target");
        }
        let row = self.unique_control(scan)?;
        if let Some(id) = observed_id
            && row["identifier"] != id
        {
            return Err("control identifier differs from observation; inspect again");
        }
        if row["enabled"] == false {
            return Err("matching control is disabled");
        }
        row["control"].as_u64().ok_or("missing control ID")
    }

    fn check_observation<'a>(&self, observed: &'a Value) -> Result<&'a Value, &'static str> {
        let scope = if self.menu_bar.unwrap_or(false) {
            "menu_bar"
        } else {
            "window"
        };
        if observed["frontmost_app"]["bundle_id"].as_str() != self.bundle_id.as_deref()
            || observed["scope"] != scope
        {
            return Err("inspect the target app and window or menu bar before selector press");
        }
        // The visible page can be partial. Require an observed target here, then
        // establish uniqueness against the complete live tree before dispatch.
        self.unique_control(observed)
    }

    fn unique_control<'a>(&self, scan: &'a Value) -> Result<&'a Value, &'static str> {
        let rows = scan["controls"].as_array().ok_or("missing controls")?;
        let mut matches = rows.iter().filter(|row| {
            if row["control"].as_u64().is_none() && row["actions_unknown"] != true {
                return false;
            }
            match &self.identifier {
                Some(id) => row["identifier"] == *id,
                None => {
                    self.role.as_deref().is_none_or(|role| row["role"] == role)
                        && row["label"].as_str() == self.label.as_deref()
                        && row["label_truncated"] != true
                }
            }
        });
        let control = matches
            .next()
            .ok_or("no matching pressable control; verify the target")?;
        if matches.next().is_some() {
            return Err("ambiguous control; use a more specific selector or fresh snapshot target");
        }
        if control["actions_unknown"] == true {
            return Err("cannot verify matching control actions; inspect again");
        }
        Ok(control)
    }

    fn default_wait_bundle(&mut self) {
        if let Some(wait) = &mut self.wait_for
            && wait.bundle_id.is_none()
        {
            wait.bundle_id.clone_from(&self.bundle_id);
        }
    }

    fn validate(&self) -> Result<(), &'static str> {
        if let Some(wait) = &self.wait_for {
            if matches!(self.action, Action::Status | Action::Apps) {
                return Err("wait_for is not supported for status or apps");
            }
            if matches!(self.action, Action::Inspect) && self.menu_bar == Some(true) {
                return Err("inspect wait_for only supports a focused window, not the menu bar");
            }
            wait.validate(matches!(self.action, Action::OpenApp | Action::Inspect))?;
            if wait.region_change.is_some() {
                if self.frame.as_deref().is_none_or(str::is_empty)
                    || matches!(self.action, Action::OpenApp | Action::Inspect)
                {
                    return Err(
                        "wait_for region_change requires a recent frame and input or screenshot",
                    );
                }
            } else if matches!(self.action, Action::Screenshot) {
                return Err("screenshot wait_for requires region_change");
            }
        }
        if self.grid.is_some() && !matches!(self.action, Action::Screenshot) {
            return Err("grid is only supported for screenshot");
        }
        let app = self.bundle_id.as_deref().is_some_and(valid_bundle);
        if self.has_selector() {
            let valid = |s: &String| !s.trim().is_empty() && !s.contains('\0');
            let complete = match (&self.identifier, &self.role, &self.label) {
                (Some(id), None, None) => valid(id),
                (None, role, Some(label)) => role.as_ref().is_none_or(valid) && valid(label),
                _ => false,
            };
            if !matches!(self.action, Action::Press)
                || !app
                || !complete
                || self.control.is_some()
                || self.inspection.is_some()
            {
                return Err(
                    "press by label or identifier requires bundle_id; leave out control and inspection",
                );
            }
            return Ok(());
        }
        match self.action {
            Action::Status | Action::Apps | Action::Inspect | Action::Screenshot => Ok(()),
            Action::OpenApp if app => Ok(()),
            Action::OpenApp => Err("open_app requires an installed app bundle_id"),
            Action::Press if self.control.is_some_and(|n| n > 0) && self.inspection.is_some() => {
                Ok(())
            }
            Action::Click | Action::Scroll | Action::Drag
                if self.frame.is_some() && self.x.is_some() && self.y.is_some() =>
            {
                if matches!(self.action, Action::Scroll)
                    && !self
                        .pixels
                        .is_some_and(|p| (-1200..=1200).contains(&p) && p != 0)
                {
                    return Err("scroll requires nonzero pixels between -1200 and 1200");
                }
                if matches!(self.action, Action::Drag)
                    && (self.to_x.is_none() || self.to_y.is_none())
                {
                    return Err("drag requires to_x and to_y");
                }
                if matches!(self.action, Action::Click)
                    && !matches!(self.click_count, None | Some(1 | 2))
                {
                    return Err("click_count must be 1 or 2");
                }
                Ok(())
            }
            Action::Type | Action::Key if !app => {
                Err("type and key require the current foreground app bundle_id")
            }
            Action::Type
                if self.text.as_ref().is_some_and(|s| {
                    !s.is_empty() && s.encode_utf16().count() <= 512 && !s.contains('\0')
                }) =>
            {
                Ok(())
            }
            Action::Key if self.key.as_deref().is_some_and(valid_key) => {
                if let Some(modifiers) = &self.modifiers
                    && modifiers
                        .iter()
                        .enumerate()
                        .any(|(i, modifier)| modifiers[..i].contains(modifier))
                {
                    return Err("key modifiers must not be repeated");
                }
                Ok(())
            }
            Action::Press => Err("press requires a positive control ID and inspection token"),
            Action::Click | Action::Scroll | Action::Drag => {
                Err("click, drag, and scroll require x, y, and a frame token")
            }
            Action::Type => Err("type requires 1–512 UTF-16 code units of non-NUL text"),
            Action::Key => Err("key requires a supported lowercase key name"),
        }
    }
}

fn valid_bundle(value: &str) -> bool {
    value.len() <= 255
        && value.contains('.')
        && value.split('.').all(|part| {
            !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

fn valid_key(key: &str) -> bool {
    matches!(key.as_bytes(), [b'a'..=b'z' | b'0'..=b'9'])
        || matches!(
            key,
            "return"
                | "escape"
                | "tab"
                | "space"
                | "backspace"
                | "delete"
                | "left"
                | "right"
                | "up"
                | "down"
                | "home"
                | "end"
                | "pageup"
                | "pagedown"
        )
}

#[derive(Clone, Debug)]
pub(super) struct Computer {
    native: Arc<Mutex<Option<Native>>>,
}

type Output = Result<(String, Option<ImageAttachment>), String>;

impl Computer {
    pub(super) fn new() -> Self {
        Self {
            native: Arc::default(),
        }
    }

    pub(super) async fn execute(
        &self,
        mut arguments: Value,
        cancellation: &CancellationToken,
    ) -> Output {
        if cancellation.is_cancelled() {
            return Err("computer call cancelled".into());
        }
        let mut args = serde_json::from_value::<ComputerArgs>(arguments.clone())
            .map_err(|error| format!("invalid computer arguments: {error}"))?;
        args.default_wait_bundle();
        args.validate()
            .map_err(|error| format!("invalid computer arguments: {error}"))?;
        let mut native = self
            .native
            .clone()
            .try_lock_owned()
            .map_err(|_| "computer is busy; run one action at a time")?;
        if let Some(fields) = arguments.as_object_mut() {
            fields.retain(|_, value| !value.is_null());
        }

        let cancel = cancellation.clone();
        // AX and capture can block on other processes. Retain the lock until the native action
        // finishes, even if the caller stops waiting, so a later call can't race it.
        let task = tokio::task::spawn_blocking(move || {
            if cancel.is_cancelled() {
                return Err("computer call cancelled".into());
            }
            if native.is_none() {
                // SAFETY: Both the argument and returned handle follow the bridge's ownership contract.
                let ptr = unsafe { agent_computer_create() };
                *native = Some(Native {
                    handle: std::ptr::NonNull::new(ptr)
                        .ok_or("cannot initialize macOS computer control")?,
                    observed: Value::Null,
                });
            }
            let native = native.as_mut().ok_or("computer is unavailable")?;
            // Resolve and consume the fresh token under one lock; never retry a dispatched press.
            if args.has_selector() {
                let observed = args.check_observation(&native.observed)?;
                let observed_id = observed["identifier"].as_str().map(str::to_owned);
                let observed_role = observed["role"].as_str().map(str::to_owned);
                let scan_args = json!({"action":"inspect", "menu_bar":args.menu_bar.unwrap_or(false),
                    "bundle_id":args.bundle_id, "selector_scan":true});
                let scan = native.execute(&scan_args, &cancel)?;
                let control = args.resolve(&scan, observed_id.as_deref())?;
                if args.label.is_some() {
                    let role =
                        observed_role.ok_or("observed control has no role; inspect again")?;
                    if !scan["controls"].as_array().is_some_and(|rows| {
                        rows.iter()
                            .any(|row| row["control"] == control && row["role"] == role)
                    }) {
                        return Err("control role changed since observation; inspect again".into());
                    }
                    arguments["role"] = json!(role);
                }
                arguments["control"] = json!(control);
                // Also pin the observed AXIdentifier when the caller used role + label.
                if let Some(id) = observed_id {
                    arguments["identifier"] = json!(id);
                }
                arguments["inspection"] = scan["inspection"].clone();
            }
            let observing = matches!(args.action, Action::Inspect);
            if observing || matches!(args.action, Action::OpenApp) {
                native.observed = Value::Null;
            }
            if let Some(fields) = arguments.as_object_mut() {
                fields.remove("wait_for");
            }
            let visual = args
                .wait_for
                .as_ref()
                .and_then(|wait| wait.region_change.as_ref().map(|region| (wait, region)));
            if let Some((wait, region)) = visual {
                let baseline = native.execute(
                    &json!({"action":"visual_begin", "bundle_id":wait.bundle_id,
                    "frame":args.frame, "region":region}),
                    &cancel,
                )?;
                let baseline = baseline["hash"]
                    .as_str()
                    .ok_or("missing visual wait baseline")?;
                let mut change = VisualChange::new(
                    baseline.to_owned(),
                    Duration::from_millis(region.settle_ms.unwrap_or(400).into()),
                );
                let result = (|| {
                    let reply = if matches!(args.action, Action::Screenshot) {
                        json!({})
                    } else {
                        native.execute(&arguments, &cancel)?
                    };
                    native.visual_wait(
                        reply,
                        wait,
                        &mut change,
                        args.grid.unwrap_or(false),
                        &cancel,
                    )
                })();
                // Release any retained sample, even when the input or observation failed.
                let _ = native.execute(&json!({"action":"visual_end"}), &CancellationToken::new());
                return read_reply(result?);
            }
            let mut reply = if observing && args.wait_for.is_some() {
                json!({"action":"inspect"})
            } else {
                native.execute(&arguments, &cancel)?
            };
            if let Some(wait) = &args.wait_for {
                native.observed = Value::Null;
                let probe = json!({"action":"wait_probe", "bundle_id":wait.bundle_id});
                reply = observe_after(reply, wait, &cancel, || native.execute(&probe, &cancel))?;
                let state = &reply["wait"]["state"];
                if state["inspection"].is_string() {
                    native.observed = state.clone();
                }
            } else if observing {
                native.observed = reply.clone();
            }
            read_reply(reply)
        });
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err("computer call cancelled; any already dispatched input cannot be undone".into()),
            result = task => result.map_err(|e| format!("computer worker failed: {e}"))?,
        }
    }
}

#[derive(Debug)]
struct Native {
    handle: std::ptr::NonNull<c_void>,
    // Only user-visible inspections establish scope. Private selector scans never rebind it.
    observed: Value,
}

// SAFETY: The handle owns a retained object with no thread-affine state. Access is
// exclusive through the mutex; asynchronous capture blocks don't retain this handle.
unsafe impl Send for Native {}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: This handle owns exactly one retained reference.
        unsafe { agent_computer_destroy(self.handle.as_ptr()) };
    }
}

impl Native {
    fn visual_wait(
        &mut self,
        reply: Value,
        wait: &WaitFor,
        change: &mut VisualChange,
        grid: bool,
        cancel: &CancellationToken,
    ) -> Result<Value, String> {
        let start = Instant::now();
        let budget = Duration::from_millis(wait.timeout_ms.unwrap_or(2500).into());
        let mut status = "timed_out";
        let mut observation_error = None;
        loop {
            let remaining = budget.saturating_sub(start.elapsed());
            if cancel.is_cancelled() {
                return Err("computer call cancelled; observe before retrying input".into());
            }
            if remaining.is_zero() {
                break;
            }
            let probe =
                json!({"action":"visual_sample", "timeout_ms":remaining.as_millis().max(1)});
            match self.execute(&probe, cancel) {
                Ok(sample) => {
                    observation_error = None;
                    if sample["hash"]
                        .as_str()
                        .is_some_and(|hash| change.sample(hash, start.elapsed()))
                    {
                        status = "matched";
                        break;
                    }
                }
                Err(error) => {
                    observation_error = Some(error);
                    break;
                }
            }
            std::thread::sleep(
                Duration::from_millis(65).min(budget.saturating_sub(start.elapsed())),
            );
        }
        if cancel.is_cancelled() {
            return Err("computer call cancelled; observe before retrying input".into());
        }
        let mut state = self
            .execute(&json!({"action":"visual_finish", "grid":grid}), cancel)
            .unwrap_or_else(|error| {
                status = "timed_out";
                json!({"observation_error": observation_error.as_ref().unwrap_or(&error)})
            });
        if let Some(error) = observation_error {
            state["observation_error"] = json!(error);
        }
        Ok(visual_reply(reply, status, state))
    }

    fn execute(&mut self, arguments: &Value, cancel: &CancellationToken) -> Result<Value, String> {
        let input = CString::new(arguments.to_string()).map_err(|_| "invalid computer JSON")?;
        extern "C" fn cancelled(context: *const c_void) -> bool {
            // SAFETY: The bridge uses this pointer only during the synchronous call below.
            unsafe { &*context.cast::<CancellationToken>() }.is_cancelled()
        }
        // SAFETY: Handle, NUL-terminated input, and callback context are live for this call.
        let reply = unsafe {
            agent_computer_execute(
                self.handle.as_ptr(),
                input.as_ptr(),
                cancelled,
                std::ptr::from_ref(cancel).cast(),
            )
        };
        if reply.is_null() {
            return Err("macOS computer bridge returned no result".into());
        }
        // SAFETY: The bridge returns a malloc-owned NUL-terminated JSON string.
        let value = unsafe { serde_json::from_slice::<Value>(CStr::from_ptr(reply).to_bytes()) };
        // SAFETY: Release the malloc-owned string once, even if JSON decoding failed.
        unsafe { libc::free(reply.cast()) };
        let value = value.map_err(|err| format!("invalid macOS computer response: {err}"))?;
        if let Some(error) = value["error"].as_str() {
            return Err(error.into());
        }
        Ok(value)
    }
}

fn read_reply(mut value: Value) -> Output {
    if let Some(error) = value["error"].as_str() {
        return Err(error.into());
    }
    let object = value
        .as_object_mut()
        .ok_or("invalid macOS computer response")?;
    let image = object
        .remove("jpeg")
        .map(|image| {
            let Value::String(data) = image else {
                return Err("invalid screenshot attachment");
            };
            if data.is_empty() {
                return Err("empty screenshot attachment");
            }
            Ok(ImageAttachment {
                label: None,
                media_type: "image/jpeg".into(),
                data,
            })
        })
        .transpose()?;
    Ok((value.to_string(), image))
}

unsafe extern "C" {
    fn agent_computer_create() -> *mut c_void;
    fn agent_computer_destroy(handle: *mut c_void);
    fn agent_computer_execute(
        handle: *mut c_void,
        input: *const c_char,
        cancelled: extern "C" fn(*const c_void) -> bool,
        context: *const c_void,
    ) -> *mut c_char;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn press(fields: Value) -> ComputerArgs {
        let mut input = json!({"action":"press", "bundle_id":"com.example.App"});
        input
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(input).unwrap()
    }

    #[test]
    fn exact_label_press_uses_the_observed_role_and_rejects_ambiguous_labels() {
        let args = press(json!({"label":"Next"}));
        assert!(args.validate().is_ok());
        let mut observed = json!({"scope":"window", "frontmost_app":{"bundle_id":"com.example.App"},
            "controls":[{"control":3,"role":"AXButton","label":"Next"}]});
        let row = args.check_observation(&observed).unwrap();
        assert_eq!(row["role"], "AXButton");
        observed["controls"]
            .as_array_mut()
            .unwrap()
            .push(json!({"control":4,"role":"AXMenuItem","label":"Next"}));
        assert!(args.check_observation(&observed).is_err());
    }

    #[test]
    fn opening_and_waiting_for_an_app_window_does_not_require_a_title() {
        for call in [
            json!({"action":"open_app", "bundle_id":"com.example.App", "wait_for":{"bundle_id":"com.example.App"}}),
            json!({"action":"inspect", "bundle_id":"com.example.App", "wait_for":{"window_title_contains":"Ready"}}),
        ] {
            let mut args: ComputerArgs = serde_json::from_value(call).unwrap();
            args.default_wait_bundle();
            assert!(args.validate().is_ok());
            let wait = args.wait_for.unwrap();
            assert!(!wait.matches(&json!({"frontmost_app":{"bundle_id":"com.example.App"}})));
            assert!(wait.matches(&json!({"frontmost_app":{"bundle_id":"com.example.App"},"scope":"window","title":"Document — Ready"})));
        }
    }

    #[test]
    fn visual_wait_requires_a_persistent_change_before_matching() {
        let mut wait = VisualChange::new("original".into(), Duration::from_millis(250));
        let mut sample = |hash, ms| wait.sample(hash, Duration::from_millis(ms));
        assert!(!sample("original", 0));
        assert!(!sample("transient", 100));
        assert!(!sample("original", 400));
        assert!(!sample("animation", 500));
        assert!(!sample("settled", 650));
        assert!(!sample("settled", 899));
        assert!(sample("settled", 900));
    }

    #[test]
    fn visual_wait_delivers_image_and_next_coordinate_frame() {
        let (content, image) = read_reply(visual_reply(
            json!({"dispatched":true}),
            "matched",
            json!({"frame":"next", "width":1600, "jpeg":"aGVsbG8="}),
        ))
        .unwrap();
        let result: Value = serde_json::from_str(&content).unwrap();
        assert_eq!(result["wait"]["state"]["frame"], "next");
        assert_eq!(result["dispatched"], true);
        assert!(!content.contains("aGVsbG8="));
        assert_eq!(image.unwrap().data, "aGVsbG8=");
    }

    #[test]
    fn wait_requires_the_expected_window_and_enabled_control() {
        let wait: WaitFor = serde_json::from_value(json!({"bundle_id":"com.example.App",
            "window_title":"Open", "role":"AXButton", "label":"Open", "enabled":true}))
        .unwrap();
        let mut state = json!({"frontmost_app":{"bundle_id":"com.example.Other"},
            "scope":"window", "title":"Open", "controls":[{"role":"AXButton","label":"Open"}]});
        assert!(!wait.matches(&state));
        state["frontmost_app"]["bundle_id"] = json!("com.example.App");
        assert!(!wait.matches(&state));
        state["controls"][0]["enabled"] = json!(true);
        assert!(wait.matches(&state));
        state["controls"][0]["label_truncated"] = json!(true);
        assert!(!wait.matches(&state));
        state["controls"][0]["label_truncated"] = json!(false);
        state["title_truncated"] = json!(true);
        assert!(!wait.matches(&state));
    }

    #[test]
    fn wait_returns_the_latest_state_on_timeout_without_replaying_input() {
        let cancel = CancellationToken::new();
        let wait: WaitFor = serde_json::from_value(json!({"bundle_id":"com.example.App",
            "identifier":"confirm", "timeout_ms":1}))
        .unwrap();
        let reply = observe_after(json!({"dispatched":true}), &wait, &cancel, || {
            Ok(
                json!({"frontmost_app":{"bundle_id":"com.example.App"}, "scope":"window",
                "title":"Still loading", "inspection":"last", "controls":[]}),
            )
        })
        .unwrap();
        assert_eq!(reply["dispatched"], true);
        assert_eq!(reply["wait"]["status"], "timed_out");
        assert_eq!(reply["wait"]["state"]["inspection"], "last");
    }

    #[test]
    fn wait_polls_until_match_and_cancels_before_observing() {
        let cancel = CancellationToken::new();
        let wait: WaitFor = serde_json::from_value(json!({"bundle_id":"com.example.App",
            "window_title":"Ready"}))
        .unwrap();
        let mut probes = 0;
        let reply = observe_after(
            json!({"action":"key", "dispatched":true}),
            &wait,
            &cancel,
            || {
                probes += 1;
                if probes == 1 {
                    return Err("window changed during inspection".into());
                }
                Ok(
                    json!({"frontmost_app":{"bundle_id":"com.example.App"}, "scope":"window",
                "title":"Ready", "inspection":"fresh"}),
                )
            },
        )
        .unwrap();
        assert_eq!(probes, 2);
        assert_eq!(reply["wait"]["status"], "matched");
        assert_eq!(reply["wait"]["state"]["inspection"], "fresh");
        cancel.cancel();
        assert!(
            observe_after(json!({"dispatched":true}), &wait, &cancel, || {
                panic!("cancelled wait must not probe");
            })
            .is_err()
        );
    }

    #[test]
    fn persistent_press_resolves_only_a_unique_live_control() {
        let id = press(json!({"identifier":"save"}));
        let pair = press(json!({"role":"AXButton", "label":"Save"}));
        assert!(id.validate().is_ok() && pair.validate().is_ok());
        let mut scan = json!({"truncated":false,"controls":[
            {"role":"AXStaticText","label":"Save"},
            {"control":7,"role":"AXButton","label":"Save","identifier":"save"}
        ]});
        assert_eq!(pair.resolve(&scan, None), Ok(7));
        assert!(
            press(json!({"identifier":"missing"}))
                .resolve(&scan, None)
                .is_err()
        );
        scan["controls"][1]["control"] = json!(9);
        scan["controls"][0] = json!({"control":1,"role":"AXButton","label":"Save"});
        assert_eq!(id.resolve(&scan, None), Ok(9));
        assert!(pair.resolve(&scan, None).is_err());
        scan["controls"][0]["identifier"] = json!("save");
        assert!(id.resolve(&scan, None).is_err());
        scan["controls"][0] = Value::Null;
        scan["truncated"] = json!(true);
        assert!(id.resolve(&scan, None).is_err());
    }

    #[test]
    fn live_selector_rejects_uncertain_matches_and_disabled_controls() {
        let save = press(json!({"identifier":"save"}));
        let mut scan = json!({"truncated":false,"controls":[
            {"control":1,"identifier":"save","enabled":false},
            {"identifier":"save","actions_unknown":true}
        ]});
        assert!(save.resolve(&scan, None).is_err());
        scan["controls"][0]["enabled"] = json!(true);
        assert!(save.resolve(&scan, None).is_err());
        scan["controls"][1]["identifier"] = json!("other");
        assert_eq!(save.resolve(&scan, None), Ok(1));
        scan["controls"][0]["enabled"] = json!(false);
        assert!(save.resolve(&scan, None).is_err());
    }

    #[test]
    fn label_selector_cannot_switch_to_a_different_observed_identifier() {
        let args = press(json!({"role":"AXButton","label":"Save"}));
        let observed = json!({"scope":"window","frontmost_app":{"bundle_id":"com.example.App"},
            "controls":[{"control":1,"identifier":"save","role":"AXButton","label":"Save"}]});
        let mut scan = json!({"truncated":false,"controls":[
            {"control":9,"identifier":"save","role":"AXButton","label":"Save"}
        ]});
        let expected = args.check_observation(&observed).unwrap()["identifier"].as_str();
        assert_eq!(args.resolve(&scan, expected), Ok(9));
        scan["controls"][0]["identifier"] = json!("replacement");
        assert!(args.resolve(&scan, expected).is_err());
    }

    #[test]
    fn selectors_require_a_matching_explicit_observation() {
        let save = press(json!({"identifier":"save"}));
        let menu = press(json!({"identifier":"save", "menu_bar":true}));
        let mut observed = json!({"frontmost_app":{"bundle_id":"com.example.App"},
        "scope":"window", "truncated":true, "controls":[
            {"control":1,"identifier":"save","role":"AXButton","label":"Save"},
            {"control":2,"role":"AXButton","label":"Next"}
        ]});
        assert!(save.check_observation(&Value::Null).is_err());
        assert!(save.check_observation(&observed).is_ok());
        assert!(menu.check_observation(&observed).is_err());
        assert!(
            press(json!({"identifier":"other"}))
                .check_observation(&observed)
                .is_err()
        );
        let next = press(json!({"role":"AXButton","label":"Next"}));
        assert!(next.check_observation(&observed).is_ok());
        observed["controls"][1]["label_truncated"] = json!(true);
        assert!(next.check_observation(&observed).is_err());
        observed["controls"][1]["identifier"] = json!("save");
        assert!(save.check_observation(&observed).is_err());
        observed["controls"][1] = Value::Null;
        observed["scope"] = json!("menu_bar");
        assert!(menu.check_observation(&observed).is_ok());
        observed["frontmost_app"]["bundle_id"] = json!("com.example.Other");
        assert!(menu.check_observation(&observed).is_err());
    }

    #[test]
    fn persistent_press_requires_app_and_one_complete_selector() {
        for fields in [
            json!({"identifier":"save", "bundle_id":null}),
            json!({"identifier":" "}),
            json!({"role":"AXButton"}),
            json!({"role":"AXButton", "label":""}),
            json!({"identifier":"save", "control":1, "inspection":"old"}),
            json!({"identifier":"save", "role":"AXButton", "label":"Save"}),
        ] {
            assert!(press(fields).validate().is_err());
        }
        assert!(
            press(json!({"control":1,"inspection":"old","bundle_id":null}))
                .validate()
                .is_ok()
        );
    }

    #[tokio::test]
    #[ignore = "requires Accessibility and Calculator frontmost in basic mode"]
    async fn calculator_live_scan_includes_buttons_with_zero_children() {
        let computer = Computer::new();
        let cancel = CancellationToken::new();
        let (status, _) = computer
            .execute(json!({"action":"status"}), &cancel)
            .await
            .unwrap();
        let app = "com.apple.calculator";
        assert_eq!(
            serde_json::from_str::<Value>(&status).unwrap()["frontmost_app"]["bundle_id"],
            app
        );
        computer
            .execute(json!({"action":"inspect"}), &cancel)
            .await
            .unwrap();
        let mut guard = computer.native.lock().await;
        let native = guard.as_mut().unwrap();
        for identifier in ["Five", "Add", "Equals"] {
            let args = press(json!({"bundle_id":app,"identifier":identifier}));
            let id = args.check_observation(&native.observed).unwrap()["identifier"]
                .as_str()
                .map(str::to_owned);
            let scan = native
                .execute(
                    &json!({"action":"inspect", "bundle_id":app, "selector_scan":true}),
                    &cancel,
                )
                .unwrap();
            args.resolve(&scan, id.as_deref()).unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "requires a local click-test window and Screen Recording and Accessibility permissions"]
    async fn two_pointer_clicks_reuse_one_screenshot() {
        // Set these to the bundle and two harmless targets in a dedicated test window.
        let app = std::env::var("AGENT_CLICK_TEST_APP").unwrap();
        let points: Vec<u32> = std::env::var("AGENT_CLICK_TEST_POINTS")
            .unwrap()
            .split(',')
            .map(|n| n.parse().unwrap())
            .collect();
        let [x, y, next_x, next_y] = points[..] else {
            panic!("expected x,y,next_x,next_y in screenshot pixels");
        };
        let computer = Computer::new();
        let cancel = CancellationToken::new();
        let (screen, image) = computer
            .execute(json!({"action":"screenshot", "grid":true}), &cancel)
            .await
            .unwrap();
        let screen: Value = serde_json::from_str(&screen).unwrap();
        assert_eq!(screen["frontmost_app"]["bundle_id"], app);
        assert_eq!(
            screen["grid"],
            json!({"step":50,"label_step":100,"origin":"top-left"})
        );
        assert_eq!(image.unwrap().media_type, "image/jpeg");
        let first = json!({"action":"click", "frame":screen["frame"], "x":x, "y":y});
        let second = json!({"action":"click", "frame":screen["frame"], "x":next_x, "y":next_y});
        computer.execute(first, &cancel).await.unwrap();
        computer.execute(second.clone(), &cancel).await.unwrap();
        let (new_screen, _) = computer
            .execute(json!({"action":"screenshot"}), &cancel)
            .await
            .unwrap();
        assert!(computer.execute(second, &cancel).await.is_err());
        let new_screen: Value = serde_json::from_str(&new_screen).unwrap();
        assert!(new_screen.get("grid").is_none());
        assert_eq!(screen["width"], new_screen["width"]);
        assert_eq!(screen["height"], new_screen["height"]);
        computer
            .execute(
                json!({"action":"key", "bundle_id":app, "key":"escape"}),
                &cancel,
            )
            .await
            .unwrap();
        let after_key = json!({"action":"click", "frame":new_screen["frame"], "x":x, "y":y});
        assert!(computer.execute(after_key, &cancel).await.is_err());
    }

    #[test]
    fn capture_payload_is_an_image_not_transcript_text() {
        let (content, image) =
            read_reply(json!({"width":1440,"height":900,"frame":"frame-id","jpeg":"abc"})).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&content).unwrap(),
            json!({"width":1440,"height":900,"frame":"frame-id"})
        );
        assert_eq!(image.unwrap().data, "abc");
        assert!(read_reply(json!({"jpeg":""})).is_err());
        assert!(read_reply(json!({"error":"screen recording permission needed"})).is_err());
    }
}
