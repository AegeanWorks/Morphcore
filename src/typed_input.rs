//! Typed input schema for `serve` and the schema sidecar (P11 M1).
//!
//! Declares named fields as `num`, `cyclic` (timestamp `sin`/`cos` over a period),
//! or `cat` (stable categorical hash in `[-1, 1]`), with an optional missingness
//! indicator slot. Fields are packed into the fixed `D = 8` slot vector purely at the
//! wrapper layer (`+0 B` in `Graph`); with no typed fields declared the legacy
//! numeric `x`/`features` path is unchanged.

use crate::serve::JsonVal;
use crate::D;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    /// Plain numeric feature (1 slot).
    Num,
    /// Categorical feature hashed deterministically into `[-1, 1]` (1 slot).
    Cat,
    /// Cyclic timestamp/angle encoded as `sin`, `cos` over `period` (2 slots).
    Cyclic,
}

impl FieldKind {
    pub const fn tag(self) -> &'static str {
        match self {
            FieldKind::Num => "num",
            FieldKind::Cat => "cat",
            FieldKind::Cyclic => "cyclic",
        }
    }

    pub fn parse(tag: &str) -> Option<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "num" | "number" => Some(FieldKind::Num),
            "cat" | "categorical" => Some(FieldKind::Cat),
            "cyclic" | "timestamp" => Some(FieldKind::Cyclic),
            _ => None,
        }
    }

    /// Slots consumed by the field itself (excluding its optional missingness indicator).
    pub const fn width(self) -> usize {
        match self {
            FieldKind::Cyclic => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedField {
    pub name: String,
    pub kind: FieldKind,
    /// First slot index in `0..D`.
    pub slot: u8,
    /// Cyclic period as `f32` bits (`0` for non-cyclic fields).
    pub period_bits: u32,
    /// Optional slot carrying `1.0` when the field is missing and `0.0` otherwise.
    pub indicator: Option<u8>,
}

impl TypedField {
    pub fn period(&self) -> f32 {
        f32::from_bits(self.period_bits)
    }

    pub fn width(&self) -> usize {
        self.kind.width()
    }

    pub fn end_slot(&self) -> usize {
        self.slot as usize + self.width()
    }

    /// Exclusive end of the slots this field occupies, including its indicator slot.
    pub fn reservation_end(&self) -> usize {
        let ind = self.indicator.map(|s| s as usize + 1).unwrap_or(0);
        self.end_slot().max(ind)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TypedInput {
    pub fields: Vec<TypedField>,
}

impl TypedInput {
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// First unused slot index after all declared fields.
    pub fn next_free_slot(&self) -> usize {
        self.fields
            .iter()
            .map(TypedField::reservation_end)
            .max()
            .unwrap_or(0)
    }

    pub fn find(&self, name: &str) -> Option<&TypedField> {
        let key = name.trim();
        self.fields
            .iter()
            .find(|f| f.name.eq_ignore_ascii_case(key))
    }

    pub fn names(&self) -> String {
        self.fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Declare a field, allocating slots in order in `slot_names`. Named slots are
    /// updated so narration, inspect and explain render meaningful names.
    pub fn declare(
        &mut self,
        slot_names: &mut [String; D],
        name: &str,
        kind: FieldKind,
        period: f32,
        indicator: bool,
    ) -> Result<TypedField, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("schema field needs a non-empty 'name'".to_string());
        }
        if name
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b < 0x20 || b == b'|' || b == b'\t')
        {
            return Err(format!(
                "schema field name '{name}' must not contain whitespace, '|' or control characters"
            ));
        }
        if self.find(name).is_some() {
            return Err(format!("duplicate schema field '{name}'"));
        }
        if slot_names
            .iter()
            .any(|s| s.eq_ignore_ascii_case(name))
        {
            return Err(format!(
                "schema field '{name}' collides with an existing bound feature name"
            ));
        }
        let start = self.next_free_slot();
        let width = kind.width();
        let need = width + usize::from(indicator);
        if start + need > D {
            return Err(format!(
                "schema field '{name}' needs {need} slot(s) but only {} of D={D} slots remain",
                D - start
            ));
        }
        let period_bits = if kind == FieldKind::Cyclic {
            if !period.is_finite() || period <= 0.0 {
                return Err(format!(
                    "cyclic field '{name}' needs a finite positive 'period'"
                ));
            }
            period.to_bits()
        } else {
            0
        };
        let field = TypedField {
            name: name.to_string(),
            kind,
            slot: start as u8,
            period_bits,
            indicator: indicator.then_some((start + width) as u8),
        };
        match kind {
            FieldKind::Cyclic => {
                slot_names[start] = format!("{name}_sin");
                slot_names[start + 1] = format!("{name}_cos");
            }
            _ => slot_names[start] = name.to_string(),
        }
        if let Some(ind) = field.indicator {
            slot_names[ind as usize] = format!("{name}_missing");
        }
        self.fields.push(field.clone());
        Ok(field)
    }

    /// Stable 64-bit FNV-1a hash of a canonical token mapped to `[-1, 1]`.
    pub fn hash_token(token: &str) -> f32 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in token.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let unit = ((h >> 11) as f64) / ((1u64 << 53) as f64);
        ((unit * 2.0 - 1.0) as f32).clamp(-1.0, 1.0)
    }

    /// Cyclic value -> `(sin, cos)` over `period`.
    pub fn cyclic_pair(value: f32, period: f32) -> (f32, f32) {
        let angle = (value / period) * core::f32::consts::TAU;
        (angle.sin(), angle.cos())
    }

    /// Encode a `{"features": {...}}` map using the declared field types. Missing or
    /// `null` values stay `NaN` (mean-imputed by the caller) and set the field's
    /// missingness indicator to `1.0`; present values clear it to `0.0`.
    pub fn encode(&self, obj: &JsonVal) -> Result<[f32; D], String> {
        let entries = obj
            .get("features")
            .and_then(JsonVal::as_obj)
            .ok_or_else(|| "typed schema requires a 'features' object".to_string())?;
        if entries.is_empty() {
            return Err("empty 'features' map".to_string());
        }
        let mut x = [f32::NAN; D];
        let mut indicators = [0.0f32; D];
        for f in &self.fields {
            if let Some(s) = f.indicator {
                indicators[s as usize] = 1.0;
            }
        }
        for (k, v) in entries {
            let fi = self
                .fields
                .iter()
                .position(|f| f.name.eq_ignore_ascii_case(k.trim()))
                .ok_or_else(|| {
                    format!(
                        "unknown feature '{k}' (declared: {})",
                        self.names()
                    )
                })?;
            let f = &self.fields[fi];
            let present = *v != JsonVal::Null;
            if let Some(s) = f.indicator {
                indicators[s as usize] = if present { 0.0 } else { 1.0 };
            }
            if !present {
                continue;
            }
            match f.kind {
                FieldKind::Num => {
                    let num = v
                        .as_f64()
                        .ok_or_else(|| format!("non-numeric value for feature '{k}'"))?
                        as f32;
                    if !num.is_finite() {
                        return Err(format!("non-finite value for feature '{k}'"));
                    }
                    x[f.slot as usize] = num;
                }
                FieldKind::Cyclic => {
                    let num = v
                        .as_f64()
                        .or_else(|| {
                            v.as_str()
                                .and_then(|s| s.trim().parse::<f64>().ok())
                        })
                        .ok_or_else(|| format!("cyclic feature '{k}' needs a numeric value"))?
                        as f32;
                    if !num.is_finite() {
                        return Err(format!("non-finite value for cyclic feature '{k}'"));
                    }
                    let (sin, cos) = Self::cyclic_pair(num, f.period());
                    x[f.slot as usize] = sin;
                    x[f.slot as usize + 1] = cos;
                }
                FieldKind::Cat => {
                    let token = match v {
                        JsonVal::Str(s) => s.clone(),
                        JsonVal::Num(n) => format!("{n}"),
                        JsonVal::Bool(b) => b.to_string(),
                        _ => {
                            return Err(format!(
                                "categorical feature '{k}' needs a string, number or bool"
                            ))
                        }
                    };
                    x[f.slot as usize] = Self::hash_token(&token);
                }
            }
        }
        for f in &self.fields {
            if let Some(s) = f.indicator {
                x[s as usize] = indicators[s as usize];
            }
        }
        Ok(x)
    }

    /// Serialize typed fields as `@type` sidecar lines (one per field).
    pub fn serialize_lines(&self) -> Vec<String> {
        self.fields
            .iter()
            .map(|f| {
                format!(
                    "@type\t{}\t{}\t{}\t{}\t{}",
                    f.name,
                    f.kind.tag(),
                    f.slot,
                    f.period_bits,
                    f.indicator
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "-".to_string())
                )
            })
            .collect()
    }

    /// Parse one `@type` sidecar line back into a field and name its slots.
    /// Returns `Ok(None)` for non-`@type` lines.
    pub fn parse_line(
        line: &str,
        slot_names: &mut [String; D],
    ) -> Result<Option<TypedField>, String> {
        let Some(rest) = line.strip_prefix("@type\t") else {
            return Ok(None);
        };
        let parts: Vec<&str> = rest.split('\t').collect();
        if parts.len() != 5 {
            return Err(format!("malformed @type sidecar line '{line}'"));
        }
        let name = parts[0].trim();
        let kind = FieldKind::parse(parts[1])
            .ok_or_else(|| format!("unknown typed field kind '{}'", parts[1]))?;
        let slot: u8 = parts[2]
            .parse()
            .map_err(|_| format!("bad typed field slot '{}'", parts[2]))?;
        let period_bits: u32 = parts[3]
            .parse()
            .map_err(|_| format!("bad typed field period '{}'", parts[3]))?;
        let indicator = if parts[4] == "-" {
            None
        } else {
            Some(
                parts[4]
                    .parse::<u8>()
                    .map_err(|_| format!("bad typed field indicator '{}'", parts[4]))?,
            )
        };
        if name.is_empty() {
            return Err("typed field needs a name".to_string());
        }
        let field = TypedField {
            name: name.to_string(),
            kind,
            slot,
            period_bits,
            indicator,
        };
        if field.reservation_end() > D {
            return Err(format!(
                "typed field '{name}' reserves past D={D} slots"
            ));
        }
        match kind {
            FieldKind::Cyclic => {
                slot_names[slot as usize] = format!("{name}_sin");
                slot_names[slot as usize + 1] = format!("{name}_cos");
            }
            _ => slot_names[slot as usize] = name.to_string(),
        }
        if let Some(ind) = indicator {
            slot_names[ind as usize] = format!("{name}_missing");
        }
        Ok(Some(field))
    }
}
