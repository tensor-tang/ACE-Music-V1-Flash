//! The settings file shared by the service, the command line and the desktop launcher:
//! the model and song folders, the launch choices and whether setup has been completed.
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{fs, io, path::PathBuf};

pub fn path() -> PathBuf {
    crate::address::config_dir().join("settings.json")
}

fn read_file(path: &std::path::Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// The saved settings; an empty object when none were saved.
pub fn read() -> Value {
    let mut saved = read_file(&path())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    retain_launch_fields(&mut saved);
    saved
}

fn is_launch_field(name: &str) -> bool {
    matches!(
        name,
        "mode" | "loop_depth" | "model" | "step_lm" | "step_dit" | "step_vae"
    )
}

// Apply the same rules to active settings and either side of an interrupted switch.
fn retain_launch_fields(saved: &mut Value) {
    for path in [
        "/launch",
        "/pending_model/previous/launch",
        "/pending_model/requested/launch",
    ] {
        if let Some(fields) = saved.pointer_mut(path).and_then(Value::as_object_mut) {
            fields.retain(|key, _| is_launch_field(key) || LAUNCH_CHOICES.contains(&key.as_str()));
        }
    }
}

/// Replace the given top-level fields and keep the others; a null removes a field.
pub fn merge(values: &Value) -> io::Result<()> {
    let path = path();
    fs::create_dir_all(path.parent().expect("the settings file has a folder"))?;
    let mut saved = read();
    for (key, value) in values.as_object().into_iter().flatten() {
        if value.is_null() {
            saved
                .as_object_mut()
                .expect("settings are an object")
                .remove(key);
        } else {
            saved[key] = value.clone();
        }
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temporary, serde_json::to_vec_pretty(&saved)?)?;
    fs::rename(temporary, path)
}

/// Keep the last working selection until the new executor reports ready.
/// The desktop launcher and the service can be different processes.
#[derive(Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ModelSwitch {
    previous: Value,
    requested: Value,
}

impl ModelSwitch {
    fn selection(settings: &Value) -> Value {
        json!({"models":settings["models"], "audio":settings["audio"], "launch":settings["launch"]})
    }

    pub fn save(values: &Value, previous: &Value) -> io::Result<()> {
        let mut update = values.clone();
        let mut requested = Self::selection(previous);
        for key in ["models", "audio", "launch"] {
            if let Some(value) = values.get(key) {
                requested[key] = value.clone();
            }
        }
        update["pending_model"] = json!(Self {
            previous: Self::selection(previous),
            requested
        });
        merge(&update)
    }

    pub fn pending(saved: &Value) -> Option<Self> {
        let change: Self = serde_json::from_value(saved.get("pending_model")?.clone()).ok()?;
        (change.requested == Self::selection(saved)).then_some(change)
    }

    /// Ignore a late response from an older launch after a newer edit.
    pub fn finish(&self, success: bool) -> io::Result<bool> {
        if Self::pending(&read()).as_ref() != Some(self) {
            return Ok(false);
        }
        let mut update = if success {
            json!({})
        } else {
            Self::selection(&self.previous)
        };
        update["pending_model"] = Value::Null;
        merge(&update)?;
        Ok(true)
    }
}

/// The fields a manual launch may set besides `mode` and `loop_depth`: the plan's, and two
/// that no plan sets. `with_drafter` turns the prepared drafter on or off, `compile_audio`
/// becomes `ACEMUSIC_COMPILE`; left out, the service and the executor decide as before.
pub const LAUNCH_CHOICES: [&str; 11] = [
    "vram_4gb",
    "precision",
    "staged",
    "low_vram",
    "split_vocab",
    "decoder_half",
    "audio_vram_gib",
    "kv_cache_memory_bytes",
    "gpu_memory_utilization",
    "with_drafter",
    "compile_audio",
];

/// Check one manual launch choice: a name from `LAUNCH_CHOICES` with a value of its type.
pub fn check_launch_choice(name: &str, value: &Value) -> Result<()> {
    let valid = match name {
        "precision" => {
            if value
                .as_str()
                .and_then(crate::plan::Precision::parse)
                .is_none()
            {
                let names: Vec<&str> = crate::plan::Precision::ALL
                    .iter()
                    .map(|precision| precision.name())
                    .collect();
                bail!("Unknown precision {value}; use one of {}", names.join(", "));
            }
            true
        }
        "vram_4gb" | "staged" | "low_vram" | "split_vocab" | "decoder_half" | "with_drafter"
        | "compile_audio" => value.is_boolean(),
        "audio_vram_gib" | "gpu_memory_utilization" => value.as_f64().is_some_and(|n| n > 0.0),
        "kv_cache_memory_bytes" => value.as_u64().is_some_and(|n| n > 0),
        _ => bail!("Unknown launch choice {name}"),
    };
    if !valid {
        bail!("Invalid value for {name}");
    }
    Ok(())
}

/// Check the launch choices the page sends before they are saved: `{"mode": "auto"}`, or
/// `"manual"` with any of `LAUNCH_CHOICES`. Unknown fields and wrong types are refused,
/// so the settings file never holds something the service would silently ignore.
pub fn checked_launch(launch: &Value) -> Result<Value> {
    let fields = launch
        .as_object()
        .context("The launch choices must be an object")?;
    let mode = fields.get("mode").and_then(Value::as_str).unwrap_or("auto");
    if !matches!(mode, "auto" | "manual" | "off") {
        bail!("Unknown mode {mode}");
    }
    let mut checked = serde_json::Map::new();
    checked.insert("mode".into(), mode.into());
    if let Some(value) = fields.get("vram_4gb") {
        check_launch_choice("vram_4gb", value)?;
        checked.insert("vram_4gb".into(), value.clone());
    }
    // Core depth is independent of hardware tuning and applies in every launch mode.
    if let Some(depth) = fields.get("loop_depth") {
        if !depth.as_u64().is_some_and(|n| (1..=3).contains(&n)) {
            bail!("loop_depth must be an integer from 1 to 3");
        }
        checked.insert("loop_depth".into(), depth.clone());
    }
    for (key, allowed) in [
        (
            "model",
            &[
                "flash",
                crate::addons::STEP_MODEL,
                "yue2",
                crate::addons::STEP10_MODEL,
            ][..],
        ),
        ("step_lm", &crate::addons::STEP_LMS[..]),
        ("step_dit", &crate::addons::STEP_DITS[..]),
        ("step_vae", &crate::addons::STEP_VAES[..]),
    ] {
        if let Some(value) = fields.get(key) {
            if !value.as_str().is_some_and(|name| allowed.contains(&name)) {
                bail!("Invalid value for {key}");
            }
            checked.insert(key.into(), value.clone());
        }
    }
    if mode != "manual" {
        return Ok(Value::Object(checked));
    }
    for (name, value) in fields {
        if is_launch_field(name) {
            continue;
        }
        check_launch_choice(name, value)?;
        checked.insert(name.clone(), value.clone());
    }
    Ok(Value::Object(checked))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_card_memory_switch_is_independent_of_automatic_tuning() {
        for mode in ["auto", "manual", "off"] {
            let value = json!({"mode": mode, "vram_4gb": true});
            assert_eq!(checked_launch(&value).unwrap(), value);
        }
        assert!(checked_launch(&json!({"mode":"auto", "vram_4gb":"yes"})).is_err());
    }

    fn refusal(launch: Value) -> String {
        checked_launch(&launch).unwrap_err().to_string()
    }

    #[test]
    fn saved_settings_ignore_retired_fields_even_during_a_switch() {
        let launch = json!({"mode": "manual", "model": "flash", "loop_depth": 2, "staged": false});
        let mut saved = json!({"launch": launch, "models": "music", "unrelated": true});
        saved["launch"]["retired"] = true.into();
        saved["pending_model"] = json!({
            "previous": {"launch": saved["launch"]},
            "requested": {"launch": saved["launch"]}
        });
        retain_launch_fields(&mut saved);
        assert_eq!(saved["launch"], launch);
        assert_eq!(saved["pending_model"]["previous"]["launch"], launch);
        assert_eq!(saved["pending_model"]["requested"]["launch"], launch);
        assert_eq!(saved["models"], "music");
        assert_eq!(saved["unrelated"], true);
    }

    #[test]
    fn every_manual_choice_survives_a_round_trip() {
        let launch = json!({
            "mode": "manual", "loop_depth": 3, "precision": "mxfp8", "staged": true,
            "low_vram": true, "split_vocab": false, "decoder_half": true, "audio_vram_gib": 4,
            "kv_cache_memory_bytes": 536870912_u64, "gpu_memory_utilization": 0.3,
            "with_drafter": false, "compile_audio": true,
        });
        let text = serde_json::to_string(&checked_launch(&launch).unwrap()).unwrap();
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed, launch);
        // A second check of what was saved changes nothing.
        assert_eq!(checked_launch(&parsed).unwrap(), parsed);
    }

    #[test]
    fn every_documented_precision_is_accepted() {
        for name in ["bf16", "int8", "int4", "fp8", "mxfp8"] {
            let launch = json!({"mode": "manual", "precision": name});
            assert_eq!(checked_launch(&launch).unwrap(), launch, "{name}");
        }
    }

    #[test]
    fn a_wrong_precision_names_the_ones_there_are() {
        for wrong in [json!("fp16"), json!("INT8"), json!(8), json!(null)] {
            let message = refusal(json!({"mode": "manual", "precision": wrong}));
            assert_eq!(
                message,
                format!("Unknown precision {wrong}; use one of bf16, int8, int4, fp8, mxfp8")
            );
        }
    }

    #[test]
    fn the_new_switches_take_only_true_or_false() {
        for name in ["with_drafter", "compile_audio"] {
            for wrong in [json!("yes"), json!(1), json!(null)] {
                assert_eq!(
                    refusal(json!({"mode": "manual", name: wrong})),
                    format!("Invalid value for {name}")
                );
            }
            for value in [true, false] {
                let launch = json!({"mode": "manual", name: value});
                assert_eq!(checked_launch(&launch).unwrap(), launch);
            }
        }
    }

    #[test]
    fn choices_left_out_stay_out() {
        let checked = checked_launch(&json!({"mode": "manual", "precision": "int8"})).unwrap();
        let text = serde_json::to_string(&checked).unwrap();
        assert_eq!(text, r#"{"mode":"manual","precision":"int8"}"#);
        // Outside manual mode the fields are not saved, the new ones included.
        let auto = checked_launch(&json!({
            "mode": "auto", "with_drafter": true, "compile_audio": false, "precision": "int4"
        }))
        .unwrap();
        assert_eq!(auto, json!({"mode": "auto"}));
    }

    #[test]
    fn unknown_fields_and_modes_are_refused_as_before() {
        assert_eq!(
            refusal(json!({"mode": "manual", "drafter": true})),
            "Unknown launch choice drafter"
        );
        assert_eq!(refusal(json!({"mode": "fast"})), "Unknown mode fast");
        assert_eq!(
            refusal(json!({"mode": "manual", "audio_vram_gib": 0})),
            "Invalid value for audio_vram_gib"
        );
        assert_eq!(
            refusal(json!({"mode": "manual", "kv_cache_memory_bytes": -1})),
            "Invalid value for kv_cache_memory_bytes"
        );
        assert_eq!(
            refusal(json!({"mode": "auto", "loop_depth": 4})),
            "loop_depth must be an integer from 1 to 3"
        );
        for name in LAUNCH_CHOICES {
            assert!(
                !refusal(json!({"mode": "manual", name: "?"})).starts_with("Unknown launch"),
                "{name}"
            );
        }
    }
}
