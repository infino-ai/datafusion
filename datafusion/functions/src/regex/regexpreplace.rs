// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Regex expressions
use memchr::memchr;

use arrow::array::ArrayDataBuilder;
use arrow::array::BufferBuilder;
use arrow::array::DictionaryArray;
use arrow::array::GenericStringArray;
use arrow::array::StringViewBuilder;
use arrow::array::downcast_dictionary_array;
use arrow::array::{Array, ArrayRef, OffsetSizeTrait};
use arrow::array::{ArrayAccessor, StringViewArray};
use arrow::array::{ArrayIter, AsArray, new_null_array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use datafusion_common::ScalarValue;
use datafusion_common::cast::{
    as_large_string_array, as_string_array, as_string_view_array,
};
use datafusion_common::exec_err;
use datafusion_common::plan_err;
use datafusion_common::{
    DataFusionError, Result, cast::as_generic_string_array, internal_err,
};
use datafusion_expr::ColumnarValue;
use datafusion_expr::function::Hint;
use datafusion_expr::{
    Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use regex::{CaptureLocations, Regex};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Replaces substrings in a string that match a [regular expression](https://docs.rs/regex/latest/regex/#syntax).",
    syntax_example = "regexp_replace(str, regexp, replacement[, flags])",
    sql_example = r#"```sql
> select regexp_replace('foobarbaz', 'b(..)', 'X\\1Y', 'g');
+------------------------------------------------------------------------+
| regexp_replace(Utf8("foobarbaz"),Utf8("b(..)"),Utf8("X\1Y"),Utf8("g")) |
+------------------------------------------------------------------------+
| fooXarYXazY                                                            |
+------------------------------------------------------------------------+
SELECT regexp_replace('aBc', '(b|d)', 'Ab\\1a', 'i');
+-------------------------------------------------------------------+
| regexp_replace(Utf8("aBc"),Utf8("(b|d)"),Utf8("Ab\1a"),Utf8("i")) |
+-------------------------------------------------------------------+
| aAbBac                                                            |
+-------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/regexp.rs)
"#,
    standard_argument(name = "str", prefix = "String"),
    argument(
        name = "regexp",
        description = "Regular expression to match against.
  Can be a constant, column, or function."
    ),
    argument(
        name = "replacement",
        description = "Replacement string expression to operate on. Can be a constant, column, or function, and any combination of operators."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. The following flags are supported:
- **g**: (global) Search globally and don't return after the first match
- **i**: case-insensitive: letters match both upper and lower case
- **m**: multi-line mode: ^ and $ match begin/end of line
- **s**: allow . to match \n
- **R**: enables CRLF mode: when multi-line mode is enabled, \r\n is used
- **U**: swap the meaning of x* and x*?"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplaceFunc {
    signature: Signature,
}
impl Default for RegexpReplaceFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpReplaceFunc {
    pub fn new() -> Self {
        Self {
            // The signature is user defined (see `coerce_types`) so that a
            // dictionary encoded string column is not cast row-by-row to a
            // plain string type before the function runs. Keeping the
            // dictionary lets the replacement run once per distinct value.
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

/// Returns true if `from` can be coerced to the string type `to`.
///
/// Mirrors the coercion previously provided by the uniform string signature
/// `Uniform(_, [Utf8View, LargeUtf8, Utf8])`: `Utf8View` accepts the plain
/// string types (and null), while `Utf8`/`LargeUtf8` accept any type.
/// Dictionary arguments are judged by their value type.
fn coercible_to_string(from: &DataType, to: &DataType) -> bool {
    match (to, from) {
        _ if from == to => true,
        (_, DataType::Dictionary(_, value)) => coercible_to_string(value, to),
        (DataType::Utf8View, DataType::Utf8 | DataType::LargeUtf8 | DataType::Null) => {
            true
        }
        (DataType::Utf8 | DataType::LargeUtf8, _) => true,
        _ => false,
    }
}

impl ScalarUDFImpl for RegexpReplaceFunc {
    fn name(&self) -> &str {
        "regexp_replace"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 3 && arg_types.len() != 4 {
            return plan_err!(
                "regexp_replace expects 3 or 4 arguments, got {}",
                arg_types.len()
            );
        }

        // Keep the first argument dictionary encoded when its values are
        // plain strings: the replacement then runs once per distinct value
        // instead of once per row. The remaining arguments coerce to the
        // dictionary value type so every downstream kernel sees a single
        // consistent string type.
        if let DataType::Dictionary(_, value_type) = &arg_types[0]
            && matches!(**value_type, DataType::Utf8 | DataType::LargeUtf8)
        {
            let mut coerced = vec![arg_types[0].clone()];
            coerced.resize(arg_types.len(), value_type.as_ref().clone());
            return Ok(coerced);
        }

        // Otherwise behave like a uniform string signature over
        // [Utf8View, LargeUtf8, Utf8]: leave the types alone when they
        // already agree on one accepted string type, else coerce everything
        // to the first accepted type all arguments can convert to.
        const CANDIDATES: [DataType; 3] =
            [DataType::Utf8View, DataType::LargeUtf8, DataType::Utf8];
        for candidate in &CANDIDATES {
            if arg_types.iter().all(|t| t == candidate) {
                return Ok(arg_types.to_vec());
            }
        }
        for candidate in &CANDIDATES {
            if arg_types.iter().all(|t| coercible_to_string(t, candidate)) {
                return Ok(vec![candidate.clone(); arg_types.len()]);
            }
        }
        plan_err!("regexp_replace does not support argument types {arg_types:?}")
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        use DataType::*;
        Ok(match &arg_types[0] {
            LargeUtf8 | LargeBinary => LargeUtf8,
            Utf8 | Binary => Utf8,
            Utf8View | BinaryView => Utf8View,
            Null => Null,
            Dictionary(_, t) => match **t {
                LargeUtf8 | LargeBinary => LargeUtf8,
                Utf8 | Binary => Utf8,
                Null => Null,
                _ => {
                    return plan_err!(
                        "the regexp_replace can only accept strings but got {:?}",
                        **t
                    );
                }
            },
            other => {
                return plan_err!(
                    "The regexp_replace function can only accept strings. Got {other}"
                );
            }
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let args = &args.args;

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let result = regexp_replace_func(args);
        if is_scalar {
            // If all inputs are scalar, keeps output as scalar
            let result = result.and_then(|arr| ScalarValue::try_from_array(&arr, 0));
            result.map(ColumnarValue::Scalar)
        } else {
            result.map(ColumnarValue::Array)
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn regexp_replace_func(args: &[ColumnarValue]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => specialize_regexp_replace::<i32>(args),
        DataType::LargeUtf8 => specialize_regexp_replace::<i64>(args),
        DataType::Utf8View => specialize_regexp_replace::<i32>(args),
        DataType::Dictionary(_, value_type) => match value_type.as_ref() {
            DataType::Utf8 => dictionary_regexp_replace::<i32>(args),
            DataType::LargeUtf8 => dictionary_regexp_replace::<i64>(args),
            other => {
                internal_err!(
                    "Unsupported dictionary value type {other:?} for function regexp_replace"
                )
            }
        },
        other => {
            internal_err!("Unsupported data type {other:?} for function regexp_replace")
        }
    }
}

/// `regexp_replace` over a dictionary encoded string column.
///
/// When the pattern, replacement and flags are all scalars the regex result
/// only depends on the string value, so it is computed once per distinct
/// dictionary value instead of once per row: the existing replacement kernels
/// run over `values()` and the result is re-expanded through the original
/// keys. The output is the flat string type declared by `return_type` (the
/// replaced strings are not dictionary encoded), so the final step casts the
/// rebuilt dictionary to its value type; that cast keeps null keys and null
/// dictionary values null.
///
/// All dictionary key types are supported. If the pattern, replacement or
/// flags vary per row, no work can be shared across rows and the input is
/// flattened and handled by the row-at-a-time path instead.
fn dictionary_regexp_replace<T: OffsetSizeTrait>(
    args: &[ColumnarValue],
) -> Result<ArrayRef> {
    let value_type = match args[0].data_type() {
        DataType::Dictionary(_, value_type) => value_type.as_ref().clone(),
        other => {
            return internal_err!(
                "Expected dictionary input for regexp_replace, got {other:?}"
            );
        }
    };

    let dict_array = match &args[0] {
        ColumnarValue::Array(array) => Arc::clone(array),
        ColumnarValue::Scalar(scalar) => {
            // A dictionary scalar holds a single value: flatten it and reuse
            // the scalar handling of the row-at-a-time dispatch.
            let flat = cast(&scalar.to_array()?, &value_type)?;
            let scalar = ScalarValue::try_from_array(&flat, 0)?;
            let mut flat_args = args.to_vec();
            flat_args[0] = ColumnarValue::Scalar(scalar);
            return specialize_regexp_replace::<T>(&flat_args);
        }
    };

    let rest_are_scalars = args[1..]
        .iter()
        .all(|arg| matches!(arg, ColumnarValue::Scalar(_)));
    if !rest_are_scalars {
        // Per-row pattern/replacement/flags: flatten the dictionary and let
        // the row-at-a-time path handle it.
        let flat = cast(&dict_array, &value_type)?;
        let mut flat_args = args.to_vec();
        flat_args[0] = ColumnarValue::Array(flat);
        return specialize_regexp_replace::<T>(&flat_args);
    }

    let dict_array = dict_array.as_ref();
    downcast_dictionary_array!(
        dict_array => {
            // Run the replacement once per distinct dictionary value. The
            // result has exactly one entry per dictionary value, with nulls
            // preserved.
            let mut value_args: Vec<ColumnarValue> = Vec::with_capacity(args.len());
            value_args.push(ColumnarValue::Array(Arc::clone(dict_array.values())));
            value_args.extend_from_slice(&args[1..]);
            let replaced = specialize_regexp_replace::<T>(&value_args)?;

            // Re-expand through the original keys, then materialize rows.
            let expanded: DictionaryArray<_> = dict_array.with_values(replaced);
            Ok(cast(&expanded, &value_type)?)
        }
        other => internal_err!(
            "Unsupported dictionary key type {other:?} for function regexp_replace"
        )
    )
}

/// replace POSIX capture groups (like \1 or \\1) with Rust Regex group (like ${1})
/// used by regexp_replace
/// Handles both single backslash (\1) and double backslash (\\1) which can occur
/// when SQL strings with escaped backslashes are passed through
///
/// Note: \0 is converted to ${0}, which in Rust's regex replacement syntax
/// substitutes the entire match. This is consistent with POSIX behavior where
/// \0 (or &) refers to the entire matched string.
fn regex_replace_posix_groups(replacement: &str) -> String {
    static CAPTURE_GROUPS_RE_LOCK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\{1,2}(\d+)").unwrap());
    CAPTURE_GROUPS_RE_LOCK
        .replace_all(replacement, "$${$1}")
        .into_owned()
}

struct ShortRegex {
    /// Shortened anchored regex used to extract capture group 1 directly.
    /// See [`try_build_short_extract_regex`] for details.
    short_re: Regex,
    /// Reusable capture locations for `short_re` to avoid per-row allocation.
    locs: CaptureLocations,
}

/// Holds the normal compiled regex together with the optional fast path used
/// for `regexp_replace(str, '^...(capture)...*$', '\1')`.
struct OptimizedRegex {
    /// Full regex used for the normal replacement path and as a correctness fallback.
    re: Regex,
    /// Precomputed state for the direct-extraction fast path, when applicable.
    short_re: Option<ShortRegex>,
}

impl OptimizedRegex {
    /// Builds any reusable state needed by the extraction fast path.
    ///
    /// The fast path is only enabled for single replacements where the pattern
    /// and replacement satisfy [`try_build_short_extract_regex`].
    fn new(re: Regex, limit: usize, pattern: &str, replacement: &str) -> Self {
        let short_re = if limit == 1 {
            try_build_short_extract_regex(pattern, replacement)
        } else {
            None
        };

        let short_re = short_re.map(|short_re| {
            let locs = short_re.capture_locations();
            ShortRegex { short_re, locs }
        });

        Self { re, short_re }
    }

    /// Applies the direct-extraction fast path when it preserves the result of
    /// `Regex::replacen`; otherwise falls back to the full regex replacement.
    fn replacen<'a>(
        &mut self,
        val: &'a str,
        limit: usize,
        replacement: &str,
    ) -> Cow<'a, str> {
        // If this pattern is not eligible for direct extraction, use the full regex.
        let Some(ShortRegex { short_re, locs }) = self.short_re.as_mut() else {
            return self.re.replacen(val, limit, replacement);
        };

        // If the shortened regex does not match, the original anchored regex would
        // also leave the input unchanged.
        if short_re.captures_read(locs, val).is_none() {
            return Cow::Borrowed(val);
        };

        // `captures_read` succeeded, so the overall shortened match is present.
        let match_end = locs.get(0).unwrap().1;
        if memchr(b'\n', &val.as_bytes()[match_end..]).is_some() {
            // If there is a newline after the match, we can't use the short
            // regex since it won't match across lines. Fall back to the full
            // regex replacement.
            return self.re.replacen(val, limit, replacement);
        };
        // The fast path only applies to `${1}` replacements, so the result is
        // either capture group 1 or the empty string if that group did not match.
        if let Some((start, end)) = locs.get(1) {
            Cow::Borrowed(&val[start..end])
        } else {
            Cow::Borrowed("")
        }
    }
}

/// For anchored patterns like `^...(capture)....*$` where the replacement
/// is `\1`, build a shorter regex (stripping trailing `.*$`) and use
/// `captures_read` with `CaptureLocations` for direct extraction — no
/// `expand()`, no `String` allocation.
/// This pattern appears in ClickBench Q28: which uses a regexp like
/// `^https?://(?:www\.)?([^/]+)/.*$`
fn try_build_short_extract_regex(pattern: &str, replacement: &str) -> Option<Regex> {
    if replacement != "${1}" || !pattern.starts_with('^') || !pattern.ends_with(".*$") {
        return None;
    }
    let short = &pattern[..pattern.len() - 3];
    let re = Regex::new(short).ok()?;
    if re.captures_len() != 2 {
        return None;
    }
    Some(re)
}

/// Replaces substring(s) matching a PCRE-like regular expression.
///
/// The full list of supported features and syntax can be found at
/// <https://docs.rs/regex/latest/regex/#syntax>
///
/// Supported flags with the addition of 'g' can be found at
/// <https://docs.rs/regex/latest/regex/#grouping-and-flags>
///
/// # Examples
///
/// ```ignore
/// # use datafusion::prelude::*;
/// # use datafusion::error::Result;
/// # #[tokio::main]
/// # async fn main() -> Result<()> {
/// let ctx = SessionContext::new();
/// let df = ctx.read_csv("tests/data/regex.csv", CsvReadOptions::new()).await?;
///
/// // use the regexp_replace function to replace substring(s) without flags
/// let df = df.with_column(
///     "a",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement")])
/// )?;
/// // use the regexp_replace function to replace substring(s) with flags
/// let df = df.with_column(
///     "b",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement"), col("flags")]),
/// )?;
///
/// // literals can be used as well
/// let df = df.with_column(
///     "c",
///     regexp_replace(vec![lit("foobarbequebaz"), lit("(bar)(beque)"), lit(r"\2")]),
/// )?;
///
/// df.show().await?;
///
/// # Ok(())
/// # }
/// ```
pub fn regexp_replace<'a, T: OffsetSizeTrait, U>(
    string_array: U,
    pattern_array: U,
    replacement_array: U,
    flags_array: Option<U>,
) -> Result<ArrayRef>
where
    U: ArrayAccessor<Item = &'a str>,
{
    // Default implementation for regexp_replace, assumes all args are arrays
    // and args is a sequence of 3 or 4 elements.

    // creating Regex is expensive so create hashmap for memoization
    let mut patterns: HashMap<String, Regex> = HashMap::new();

    let datatype = string_array.data_type().to_owned();

    let string_array_iter = ArrayIter::new(string_array);
    let pattern_array_iter = ArrayIter::new(pattern_array);
    let replacement_array_iter = ArrayIter::new(replacement_array);

    match flags_array {
        None => {
            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .map(|((string, pattern), replacement)| {
                    match (string, pattern, replacement) {
                        (Some(string), Some(pattern), Some(replacement)) => {
                            let replacement = regex_replace_posix_groups(replacement);
                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => match Regex::new(pattern) {
                                    Ok(re) => {
                                        patterns.insert(pattern.to_string(), re);
                                        Ok(patterns.get(pattern).unwrap())
                                    }
                                    Err(err) => {
                                        Err(DataFusionError::External(Box::new(err)))
                                    }
                                },
                            };

                            Some(re.map(|re| re.replace(string, replacement.as_str())))
                                .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
        Some(flags_array) => {
            let flags_array_iter = ArrayIter::new(flags_array);

            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .zip(flags_array_iter)
                .map(|(((string, pattern), replacement), flags)| {
                    match (string, pattern, replacement, flags) {
                        (Some(string), Some(pattern), Some(replacement), Some(flags)) => {
                            let replacement = regex_replace_posix_groups(replacement);

                            // format flags into rust pattern
                            let (pattern, replace_all) = if flags == "g" {
                                (pattern.to_string(), true)
                            } else if flags.contains('g') {
                                (
                                    format!(
                                        "(?{}){}",
                                        flags.to_string().replace('g', ""),
                                        pattern
                                    ),
                                    true,
                                )
                            } else {
                                (format!("(?{flags}){pattern}"), false)
                            };

                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(&pattern) {
                                Some(re) => Ok(re),
                                None => match Regex::new(pattern.as_str()) {
                                    Ok(re) => {
                                        patterns.insert(pattern.clone(), re);
                                        Ok(patterns.get(&pattern).unwrap())
                                    }
                                    Err(err) => {
                                        Err(DataFusionError::External(Box::new(err)))
                                    }
                                },
                            };

                            Some(re.map(|re| {
                                if replace_all {
                                    re.replace_all(string, replacement.as_str())
                                } else {
                                    re.replace(string, replacement.as_str())
                                }
                            }))
                            .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}

/// Get the first argument from the given string array.
///
/// Note: If the array is empty or the first argument is null,
/// then aborts early.
macro_rules! fetch_string_arg {
    ($ARG:expr, $NAME:expr, $ARRAY_SIZE:expr) => {{
        let string_array_type = ($ARG).data_type();
        match string_array_type {
            dt if $ARG.len() == 0 || $ARG.is_null(0) => {
                // Mimicking the existing behavior of regexp_replace, if any of the scalar arguments
                // are actually null, then the result will be an array of the same size as the first argument with all nulls.
                //
                // Also acts like an early abort mechanism when the input array is empty.
                return Ok(new_null_array(dt, $ARRAY_SIZE));
            }
            DataType::Utf8 => {
                let array = as_string_array($ARG)?;
                array.value(0)
            }
            DataType::LargeUtf8 => {
                let array = as_large_string_array($ARG)?;
                array.value(0)
            }
            DataType::Utf8View => {
                let array = as_string_view_array($ARG)?;
                array.value(0)
            }
            _ => unreachable!(
                "Invalid data type for regexp_replace: {}",
                string_array_type
            ),
        }
    }};
}
/// Special cased regex_replace implementation for the scenario where
/// the pattern, replacement and flags are static (arrays that are derived
/// from scalars). This means we can skip regex caching system and basically
/// hold a single Regex object for the replace operation. This also speeds
/// up the pre-processing time of the replacement string, since it only
/// needs to processed once.
fn regexp_replace_static_pattern_replace<T: OffsetSizeTrait>(
    args: &[ArrayRef],
) -> Result<ArrayRef> {
    let array_size = args[0].len();
    let pattern = fetch_string_arg!(&args[1], "pattern", array_size);
    let replacement = fetch_string_arg!(&args[2], "replacement", array_size);
    let flags = match args.len() {
        3 => None,
        4 => Some(fetch_string_arg!(&args[3], "flags", array_size)),
        other => {
            return exec_err!(
                "regexp_replace was called with {other} arguments. It requires at least 3 and at most 4."
            );
        }
    };

    // Embed the flag (if it exists) into the pattern. Limit will determine
    // whether this is a global match (as in replace all) or just a single
    // replace operation.
    let (pattern, limit) = match flags {
        Some("g") => (pattern.to_string(), 0),
        Some(flags) => (
            format!("(?{}){}", flags.to_string().replace('g', ""), pattern),
            !flags.contains('g') as usize,
        ),
        None => (pattern.to_string(), 1),
    };

    let re =
        Regex::new(&pattern).map_err(|err| DataFusionError::External(Box::new(err)))?;

    // Replaces the posix groups in the replacement string
    // with rust ones.
    let replacement = regex_replace_posix_groups(replacement);

    let mut opt_re = OptimizedRegex::new(re, limit, &pattern, &replacement);

    let string_array_type = args[0].data_type();
    match string_array_type {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let string_array = as_generic_string_array::<T>(&args[0])?;

            // We are going to create the underlying string buffer from its parts
            // to be able to re-use the existing null buffer for sparse arrays.
            let mut vals = BufferBuilder::<u8>::new({
                let offsets = string_array.value_offsets();
                (offsets[string_array.len()] - offsets[0])
                    .to_usize()
                    .unwrap()
            });
            let mut new_offsets = BufferBuilder::<T>::new(string_array.len() + 1);
            new_offsets.append(T::zero());

            string_array.iter().for_each(|val| {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str());
                    vals.append_slice(result.as_bytes());
                }
                new_offsets.append(T::from_usize(vals.len()).unwrap());
            });

            let data = ArrayDataBuilder::new(GenericStringArray::<T>::DATA_TYPE)
                .len(string_array.len())
                .nulls(string_array.nulls().cloned())
                .buffers(vec![new_offsets.finish(), vals.finish()])
                .build()?;
            let result_array = GenericStringArray::<T>::from(data);
            Ok(Arc::new(result_array) as ArrayRef)
        }
        DataType::Utf8View => {
            let string_view_array = as_string_view_array(&args[0])?;

            let mut builder = StringViewBuilder::with_capacity(string_view_array.len());

            for val in string_view_array.iter() {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str());
                    builder.append_value(result.as_ref());
                } else {
                    builder.append_null();
                }
            }

            let result = builder.finish();
            Ok(Arc::new(result) as ArrayRef)
        }
        _ => unreachable!(
            "Invalid data type for regexp_replace: {}",
            string_array_type
        ),
    }
}

/// Determine which implementation of the regexp_replace to use based
/// on the given set of arguments.
fn specialize_regexp_replace<T: OffsetSizeTrait>(
    args: &[ColumnarValue],
) -> Result<ArrayRef> {
    // This will serve as a dispatch table where we can
    // leverage it in order to determine whether the scalarity
    // of the given set of arguments fits a better specialized
    // function.
    let (is_source_scalar, is_pattern_scalar, is_replacement_scalar, is_flags_scalar) = (
        matches!(args[0], ColumnarValue::Scalar(_)),
        matches!(args[1], ColumnarValue::Scalar(_)),
        matches!(args[2], ColumnarValue::Scalar(_)),
        // The forth argument (flags) is optional; so in the event that
        // it is not available, we'll claim that it is scalar.
        matches!(args.get(3), Some(ColumnarValue::Scalar(_)) | None),
    );
    let len = args
        .iter()
        .fold(Option::<usize>::None, |acc, arg| match arg {
            ColumnarValue::Scalar(_) => acc,
            ColumnarValue::Array(a) => Some(a.len()),
        });
    let inferred_length = len.unwrap_or(1);
    match (
        is_source_scalar,
        is_pattern_scalar,
        is_replacement_scalar,
        is_flags_scalar,
    ) {
        // This represents a very hot path for the case where the there is
        // a single pattern that is being matched against and a single replacement.
        // This is extremely important to specialize on since it removes the overhead
        // of DF's in-house regex pattern cache (since there will be at most a single
        // pattern) and the pre-processing of the same replacement pattern at each
        // query.
        //
        // The flags needs to be a scalar as well since each pattern is actually
        // constructed with the flags embedded into the pattern itself. This means
        // even if the pattern itself is scalar, if the flags are an array then
        // we will create many regexes and it is best to use the implementation
        // that caches it. If there are no flags, we can simply ignore it here,
        // and let the specialized function handle it.
        (_, true, true, true) => {
            let hints = [
                Hint::Pad,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
            ];
            let args = args
                .iter()
                .zip(hints.iter().chain(std::iter::repeat(&Hint::Pad)))
                .map(|(arg, hint)| {
                    // Decide on the length to expand this scalar to depending
                    // on the given hints.
                    let expansion_len = match hint {
                        Hint::AcceptsSingular => 1,
                        Hint::Pad => inferred_length,
                    };
                    arg.to_array(expansion_len)
                })
                .collect::<Result<Vec<_>>>()?;
            regexp_replace_static_pattern_replace::<T>(&args)
        }

        // If there are no specialized implementations, we'll fall back to the
        // generic implementation.
        (_, _, _, _) => {
            let args = args
                .iter()
                .map(|arg| arg.to_array(inferred_length))
                .collect::<Result<Vec<_>>>()?;

            match (
                args[0].data_type(),
                args[1].data_type(),
                args[2].data_type(),
                args.get(3).map(|a| a.data_type()),
            ) {
                (
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    Some(DataType::Utf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i32>();
                    let pattern_array = args[1].as_string::<i32>();
                    let replacement_array = args[2].as_string::<i32>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i32>());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::Utf8View,
                    DataType::Utf8View,
                    DataType::Utf8View,
                    Some(DataType::Utf8View) | None,
                ) => {
                    let string_array = args[0].as_string_view();
                    let pattern_array = args[1].as_string_view();
                    let replacement_array = args[2].as_string_view();
                    let flags_array = args.get(3).map(|a| a.as_string_view());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    Some(DataType::LargeUtf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i64>();
                    let pattern_array = args[1].as_string::<i64>();
                    let replacement_array = args[2].as_string::<i64>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i64>());
                    regexp_replace::<i64, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use arrow::array::*;
    use arrow::datatypes::{
        Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type,
    };

    use super::*;

    /// Runs regexp_replace over a dictionary input and over its flattened
    /// (cast) twin and asserts the results are identical. Returns the
    /// dictionary-path result for further assertions.
    fn assert_dictionary_matches_flat(
        dict: ArrayRef,
        rest: &[ColumnarValue],
    ) -> ArrayRef {
        let value_type = match dict.data_type() {
            DataType::Dictionary(_, value_type) => value_type.as_ref().clone(),
            other => panic!("expected dictionary input, got {other:?}"),
        };
        let flat = cast(&dict, &value_type).expect("cast dictionary to flat");

        let mut dict_args = vec![ColumnarValue::Array(dict)];
        dict_args.extend_from_slice(rest);
        let mut flat_args = vec![ColumnarValue::Array(flat)];
        flat_args.extend_from_slice(rest);

        let dict_result = regexp_replace_func(&dict_args).expect("dictionary path");
        let flat_result = regexp_replace_func(&flat_args).expect("flat path");

        assert_eq!(dict_result.data_type(), flat_result.data_type());
        assert_eq!(dict_result.as_ref(), flat_result.as_ref());
        dict_result
    }

    fn utf8_scalar(value: &str) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::from(value))
    }

    /// Dictionary with null keys, a null value, an unused entry, duplicate
    /// values and an empty string, checked against the flattened path.
    fn exhaustive_test_dictionary() -> ArrayRef {
        let values = StringArray::from(vec![
            Some("hello world"),  // 0: normal
            None,                 // 1: null dictionary VALUE
            Some(""),             // 2: empty string
            Some("world world"),  // 3: several matches
            Some("hello world"),  // 4: duplicate of 0
            Some("unused world"), // 5: never referenced by any key
        ]);
        let keys = Int32Array::from(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            None, // null KEY
            Some(0),
            Some(3),
        ]);
        let dict =
            DictionaryArray::try_new(keys, Arc::new(values)).expect("valid dictionary");
        Arc::new(dict) as ArrayRef
    }

    #[test]
    fn test_dictionary_matches_flat_with_nulls_and_duplicates() {
        let result = assert_dictionary_matches_flat(
            exhaustive_test_dictionary(),
            &[utf8_scalar("world"), utf8_scalar("there")],
        );
        let expected = StringArray::from(vec![
            Some("hello there"),
            None,
            Some(""),
            Some("there world"), // no 'g' flag: only the first match replaced
            Some("hello there"),
            None,
            Some("hello there"),
            Some("there world"),
        ]);
        assert_eq!(result.as_ref(), &expected);
    }

    #[test]
    fn test_dictionary_matches_flat_global_flag() {
        let result = assert_dictionary_matches_flat(
            exhaustive_test_dictionary(),
            &[utf8_scalar("world"), utf8_scalar("there"), utf8_scalar("g")],
        );
        let expected = StringArray::from(vec![
            Some("hello there"),
            None,
            Some(""),
            Some("there there"),
            Some("hello there"),
            None,
            Some("hello there"),
            Some("there there"),
        ]);
        assert_eq!(result.as_ref(), &expected);
    }

    #[test]
    fn test_dictionary_matches_flat_capture_groups() {
        // POSIX style capture group references, with and without the global
        // flag, plus the anchored extraction shape that has its own fast path.
        let dict = exhaustive_test_dictionary();
        assert_dictionary_matches_flat(
            Arc::clone(&dict),
            &[utf8_scalar(r"(\w+) (\w+)"), utf8_scalar(r"\2 \1")],
        );
        assert_dictionary_matches_flat(
            Arc::clone(&dict),
            &[
                utf8_scalar(r"(\w+) (\w+)"),
                utf8_scalar(r"\2 \1"),
                utf8_scalar("g"),
            ],
        );

        let urls = StringArray::from(vec![
            Some("http://example.com/some/path"),
            Some("https://www.other.org/x"),
            None,
            Some("not a url"),
            Some(""),
        ]);
        let keys = Int32Array::from(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            None,
            Some(1),
        ]);
        let url_dict = Arc::new(
            DictionaryArray::try_new(keys, Arc::new(urls)).expect("valid dictionary"),
        ) as ArrayRef;
        assert_dictionary_matches_flat(
            url_dict,
            &[
                utf8_scalar(r"^https?://(?:www\.)?([^/]+)/.*$"),
                utf8_scalar(r"\1"),
            ],
        );
    }

    #[test]
    fn test_dictionary_matches_flat_multi_batch() {
        // Two batches with different dictionaries for the same expression:
        // each invocation must be self-consistent with its own dictionary.
        let rest = [utf8_scalar("a+"), utf8_scalar("_"), utf8_scalar("g")];

        let first = Arc::new(
            DictionaryArray::try_new(
                Int32Array::from(vec![Some(1), Some(0), None]),
                Arc::new(StringArray::from(vec![Some("aaa"), Some("bab")])) as ArrayRef,
            )
            .expect("valid dictionary"),
        ) as ArrayRef;
        assert_dictionary_matches_flat(first, &rest);

        let second = Arc::new(
            DictionaryArray::try_new(
                Int32Array::from(vec![Some(0), Some(0), Some(1)]),
                Arc::new(StringArray::from(vec![Some("xyz"), Some("a a a")])) as ArrayRef,
            )
            .expect("valid dictionary"),
        ) as ArrayRef;
        assert_dictionary_matches_flat(second, &rest);
    }

    #[test]
    fn test_dictionary_matches_flat_all_key_types() {
        macro_rules! check_key_type {
            ($KEY_ARRAY:ty) => {{
                let keys = <$KEY_ARRAY>::from(vec![Some(0), Some(1), None, Some(0)]);
                let values = StringArray::from(vec![Some("foobar"), None]);
                let dict = Arc::new(
                    DictionaryArray::try_new(keys, Arc::new(values))
                        .expect("valid dictionary"),
                ) as ArrayRef;
                let result = assert_dictionary_matches_flat(
                    dict,
                    &[utf8_scalar("o+"), utf8_scalar("0")],
                );
                let expected =
                    StringArray::from(vec![Some("f0bar"), None, None, Some("f0bar")]);
                assert_eq!(result.as_ref(), &expected);
            }};
        }
        check_key_type!(PrimitiveArray<Int8Type>);
        check_key_type!(PrimitiveArray<Int16Type>);
        check_key_type!(PrimitiveArray<Int32Type>);
        check_key_type!(PrimitiveArray<Int64Type>);
        check_key_type!(PrimitiveArray<UInt8Type>);
        check_key_type!(PrimitiveArray<UInt16Type>);
        check_key_type!(PrimitiveArray<UInt32Type>);
        check_key_type!(PrimitiveArray<UInt64Type>);
    }

    #[test]
    fn test_dictionary_matches_flat_large_utf8_values() {
        let values = LargeStringArray::from(vec![Some("aaa"), None, Some("")]);
        let keys = Int32Array::from(vec![Some(0), Some(1), Some(2), None, Some(0)]);
        let dict = Arc::new(
            DictionaryArray::try_new(keys, Arc::new(values)).expect("valid dictionary"),
        ) as ArrayRef;
        let result = assert_dictionary_matches_flat(
            dict,
            &[
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("a".to_string()))),
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("b".to_string()))),
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("g".to_string()))),
            ],
        );
        assert_eq!(result.data_type(), &DataType::LargeUtf8);
        let expected =
            LargeStringArray::from(vec![Some("bbb"), None, Some(""), None, Some("bbb")]);
        assert_eq!(result.as_ref(), &expected);
    }

    #[test]
    fn test_dictionary_matches_flat_null_pattern() {
        let result = assert_dictionary_matches_flat(
            exhaustive_test_dictionary(),
            &[
                ColumnarValue::Scalar(ScalarValue::Utf8(None)),
                utf8_scalar("x"),
            ],
        );
        assert_eq!(result.null_count(), result.len());
    }

    #[test]
    fn test_dictionary_matches_flat_empty_input() {
        let dict = Arc::new(
            DictionaryArray::try_new(
                Int32Array::from(Vec::<Option<i32>>::new()),
                Arc::new(StringArray::from(Vec::<Option<&str>>::new())) as ArrayRef,
            )
            .expect("valid dictionary"),
        ) as ArrayRef;
        let result =
            assert_dictionary_matches_flat(dict, &[utf8_scalar("a"), utf8_scalar("b")]);
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_dictionary_per_row_pattern_falls_back_to_flat() {
        // Pattern varies per row, so the once-per-distinct-value path does
        // not apply; the dictionary must be flattened and produce the same
        // rows as the plain string path.
        let dict = Arc::new(
            DictionaryArray::try_new(
                Int32Array::from(vec![Some(0), Some(1), None, Some(0)]),
                Arc::new(StringArray::from(vec![Some("abab"), Some("cdcd")])) as ArrayRef,
            )
            .expect("valid dictionary"),
        ) as ArrayRef;
        let patterns = Arc::new(StringArray::from(vec!["a", "c", "x", "b"])) as ArrayRef;
        let replacements =
            Arc::new(StringArray::from(vec!["1", "2", "3", "4"])) as ArrayRef;
        assert_dictionary_matches_flat(
            dict,
            &[
                ColumnarValue::Array(patterns),
                ColumnarValue::Array(replacements),
            ],
        );
    }

    #[test]
    fn test_dictionary_scalar_input() {
        let scalar = ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::from("foobar")),
        );
        let result = regexp_replace_func(&[
            ColumnarValue::Scalar(scalar),
            utf8_scalar("o+"),
            utf8_scalar("0"),
        ])
        .expect("scalar dictionary input");
        let expected = StringArray::from(vec![Some("f0bar")]);
        assert_eq!(result.as_ref(), &expected);
    }

    #[test]
    fn test_coerce_types_preserves_string_dictionary() {
        let func = RegexpReplaceFunc::new();
        for key in [DataType::Int32, DataType::UInt16] {
            for value in [DataType::Utf8, DataType::LargeUtf8] {
                let dict =
                    DataType::Dictionary(Box::new(key.clone()), Box::new(value.clone()));
                let coerced = func
                    .coerce_types(&[dict.clone(), DataType::Utf8, DataType::Utf8View])
                    .expect("coercion should succeed");
                assert_eq!(coerced, vec![dict, value.clone(), value.clone()]);
            }
        }
    }

    #[test]
    fn test_coerce_types_uniform_string_behavior() {
        let func = RegexpReplaceFunc::new();
        // Arguments already agreeing on one string type stay unchanged.
        let coerced = func
            .coerce_types(&[DataType::Utf8, DataType::Utf8, DataType::Utf8])
            .expect("coercion should succeed");
        assert_eq!(coerced, vec![DataType::Utf8; 3]);
        // Mixed string types coerce to Utf8View.
        let coerced = func
            .coerce_types(&[DataType::Utf8View, DataType::Utf8, DataType::LargeUtf8])
            .expect("coercion should succeed");
        assert_eq!(coerced, vec![DataType::Utf8View; 3]);
        // Non-string arguments coerce to LargeUtf8, like the previous signature.
        let coerced = func
            .coerce_types(&[DataType::Binary, DataType::Utf8, DataType::Utf8])
            .expect("coercion should succeed");
        assert_eq!(coerced, vec![DataType::LargeUtf8; 3]);
        // Wrong argument counts are rejected.
        assert!(
            func.coerce_types(&[DataType::Utf8, DataType::Utf8])
                .is_err()
        );
        assert!(func.coerce_types(&vec![DataType::Utf8; 5]).is_err());
    }

    #[test]
    fn test_regex_replace_posix_groups() {
        // Test that \1, \2, etc. are replaced with ${1}, ${2}, etc.
        assert_eq!(regex_replace_posix_groups(r"\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"\12"), "${12}");
        assert_eq!(regex_replace_posix_groups(r"X\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\1\2"), "${1}${2}");

        // Test double backslash (from SQL escaped strings like '\\1')
        assert_eq!(regex_replace_posix_groups(r"\\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"X\\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\\1\\2"), "${1}${2}");

        // Test 3 or 4 backslashes before digits to document expected behavior
        assert_eq!(regex_replace_posix_groups(r"\\\1"), r"\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\\1"), r"\\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\1\\\\2"), r"\${1}\\${2}");

        // Test that a lone backslash is NOT replaced (requires at least one digit)
        assert_eq!(regex_replace_posix_groups(r"\"), r"\");
        assert_eq!(regex_replace_posix_groups(r"foo\bar"), r"foo\bar");

        // Test that backslash followed by non-digit is preserved
        assert_eq!(regex_replace_posix_groups(r"\n"), r"\n");
        assert_eq!(regex_replace_posix_groups(r"\t"), r"\t");

        // Test \0 behavior: \0 is converted to ${0}, which in Rust's regex
        // replacement syntax substitutes the entire match. This is consistent
        // with POSIX behavior where \0 (or &) refers to the entire matched string.
        assert_eq!(regex_replace_posix_groups(r"\0"), "${0}");
        assert_eq!(
            regex_replace_posix_groups(r"prefix\0suffix"),
            "prefix${0}suffix"
        );
    }

    macro_rules! static_pattern_regexp_replace {
        ($name:ident, $T:ty, $O:ty) => {
            #[test]
            fn $name() {
                let values = vec!["abc", "acd", "abcd1234567890123", "123456789012abc"];
                let patterns = vec!["b"; 4];
                let replacement = vec!["foo"; 4];
                let expected =
                    vec!["afooc", "acd", "afoocd1234567890123", "123456789012afooc"];

                let values = <$T>::from(values);
                let patterns = <$T>::from(patterns);
                let replacements = <$T>::from(replacement);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace!(string_array, StringArray, i32);
    static_pattern_regexp_replace!(string_view_array, StringViewArray, i32);
    static_pattern_regexp_replace!(large_string_array, LargeStringArray, i64);

    macro_rules! static_pattern_regexp_replace_with_flags {
        ($name:ident, $T:ty, $O: ty) => {
            #[test]
            fn $name() {
                let values = vec![
                    "abc",
                    "aBc",
                    "acd",
                    "abcd1234567890123",
                    "aBcd1234567890123",
                    "123456789012abc",
                    "123456789012aBc",
                ];
                let expected = vec![
                    "afooc",
                    "afooc",
                    "acd",
                    "afoocd1234567890123",
                    "afoocd1234567890123",
                    "123456789012afooc",
                    "123456789012afooc",
                ];

                let values = <$T>::from(values);
                let patterns = StringArray::from(vec!["b"; 7]);
                let replacements = StringArray::from(vec!["foo"; 7]);
                let flags = StringArray::from(vec!["i"; 5]);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                    Arc::new(flags),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace_with_flags!(string_array_with_flags, StringArray, i32);
    static_pattern_regexp_replace_with_flags!(
        string_view_array_with_flags,
        StringViewArray,
        i32
    );
    static_pattern_regexp_replace_with_flags!(
        large_string_array_with_flags,
        LargeStringArray,
        i64
    );

    #[test]
    fn test_static_pattern_regexp_replace_early_abort() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec![None::<&str>; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_when_empty() {
        let values = StringArray::from(Vec::<Option<&str>>::new());
        let patterns = StringArray::from(Vec::<Option<&str>>::new());
        let replacements = StringArray::from(Vec::<Option<&str>>::new());
        let expected = StringArray::from(Vec::<Option<&str>>::new());

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_flags() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec!["a"; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let flags = StringArray::from(vec![None::<&str>; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_pattern_error() {
        let values = StringArray::from(vec!["abc"; 5]);
        // Deliberately using an invalid pattern to see how the single pattern
        // error is propagated on regexp_replace.
        let patterns = StringArray::from(vec!["["; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ]);
        let pattern_err = re.expect_err("broken pattern should have failed");
        assert_eq!(
            pattern_err.strip_backtrace(),
            "External error: regex parse error:\n    [\n    ^\nerror: unclosed character class"
        );
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_null_buffers() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![
            Some("foo"),
            None,
            Some("b"),
            None,
            Some("foo"),
            None,
            None,
            Some("c"),
        ]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 4);
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_sliced_null_buffer() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let values = values.slice(2, 5);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![Some("b"), None, Some("foo"), None, None]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();
        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 3);
    }
}
