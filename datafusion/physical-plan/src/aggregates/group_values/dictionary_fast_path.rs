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

//! Per-batch dictionary fast path for single-column group keys.
//!
//! When the only group column of a batch arrives dictionary-encoded with `D`
//! dictionary entries and `N` rows, interning every row costs `O(N)` hash
//! table probes even though at most `D` distinct values exist. This module
//! wraps an inner [`GroupValues`] and instead:
//!
//! 1. Scans the dictionary keys once, collecting the distinct dictionary
//!    positions actually referenced by this batch, in first-encounter row
//!    order (so assigned group ids match the per-row path exactly).
//! 2. Interns only those distinct entries through the inner [`GroupValues`]
//!    (at most `D + 1` rows, `+1` for a possible null group).
//! 3. Expands the resulting group ids back to all `N` rows with plain array
//!    indexing.
//!
//! Per-batch cost drops from `O(N)` probes to `O(D)` probes plus `O(N)` index
//! lookups. The dictionary is re-scanned on every batch, so inputs whose
//! dictionary changes from batch to batch (e.g. per-page dictionaries) stay
//! correct: interning deduplicates against the accumulated table.
//!
//! When `D` is close to `N` the probe savings vanish while the scan and
//! expansion passes remain, so near-unique batches fall back to the inner
//! implementation unchanged. Batches are checked independently: one stream
//! can mix fast-path and fallback batches.

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, DictionaryArray, PrimitiveArray};
use arrow::datatypes::{
    ArrowDictionaryKeyType, ArrowNativeType, DataType, Int32Type, Schema, UInt32Type,
};
use datafusion_common::Result;
use datafusion_expr::EmitTo;

use crate::aggregates::group_values::GroupValues;

/// Marks a dictionary position not yet seen in the current batch.
const UNSEEN: usize = usize::MAX;

/// Wraps `inner` with the dictionary fast path when the group schema is a
/// single `Dictionary(Int32 | UInt32, Utf8 | LargeUtf8 | Utf8View)` column.
///
/// Any other schema returns `inner` unchanged. Multi-column groups and other
/// key or value types always use the existing per-row interning.
pub fn maybe_dictionary_fast_path(
    schema: &Schema,
    inner: Box<dyn GroupValues>,
) -> Box<dyn GroupValues> {
    if schema.fields().len() != 1 {
        return inner;
    }
    let DataType::Dictionary(key_type, value_type) = schema.field(0).data_type() else {
        return inner;
    };
    if !matches!(
        value_type.as_ref(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    ) {
        return inner;
    }
    match key_type.as_ref() {
        DataType::Int32 => {
            Box::new(DictionaryFastPathGroupValues::<Int32Type>::new(inner))
        }
        DataType::UInt32 => {
            Box::new(DictionaryFastPathGroupValues::<UInt32Type>::new(inner))
        }
        _ => inner,
    }
}

/// [`GroupValues`] decorator interning dictionary batches by their distinct
/// entries instead of row by row. See the module docs for the algorithm.
///
/// All group state lives in `inner`; this type only keeps per-batch scratch
/// buffers, so emit / spill / clear behavior is exactly the inner's.
pub struct DictionaryFastPathGroupValues<K: ArrowDictionaryKeyType> {
    inner: Box<dyn GroupValues>,

    /// Scratch: dictionary position -> slot in `distinct_keys`, [`UNSEEN`] if
    /// the position has not appeared in the current batch.
    position_to_slot: Vec<usize>,

    /// Scratch: distinct dictionary keys of the current batch in
    /// first-encounter row order. `None` is the slot for null keys.
    distinct_keys: Vec<Option<K::Native>>,

    /// Scratch: group id assigned by `inner` for each slot of `distinct_keys`.
    distinct_group_ids: Vec<usize>,

    /// Batches interned via the fast path, for tests asserting which path ran.
    #[cfg(test)]
    fast_path_batches: usize,
}

impl<K: ArrowDictionaryKeyType> DictionaryFastPathGroupValues<K> {
    pub fn new(inner: Box<dyn GroupValues>) -> Self {
        Self {
            inner,
            position_to_slot: Vec::new(),
            distinct_keys: Vec::new(),
            distinct_group_ids: Vec::new(),
            #[cfg(test)]
            fast_path_batches: 0,
        }
    }

    #[cfg(test)]
    fn fast_path_batches(&self) -> usize {
        self.fast_path_batches
    }
}

/// Returns the batch's single group column as a dictionary of the expected
/// key type, or `None` if the batch does not fit the fast path shape.
fn single_dictionary_column<K: ArrowDictionaryKeyType>(
    cols: &[ArrayRef],
) -> Option<&DictionaryArray<K>> {
    match cols {
        [col] => col.as_any().downcast_ref::<DictionaryArray<K>>(),
        _ => None,
    }
}

impl<K: ArrowDictionaryKeyType> GroupValues for DictionaryFastPathGroupValues<K> {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        let Some(dict) = single_dictionary_column::<K>(cols) else {
            return self.inner.intern(cols, groups);
        };

        let num_rows = dict.len();
        let dict_len = dict.values().len();
        // The fast path pays one scan and one expansion pass over all rows to
        // save per-row probes. With more dictionary entries than half the
        // rows, the probe savings no longer cover those passes, so near-unique
        // batches keep the per-row path and cannot regress.
        if num_rows == 0 || dict_len * 2 > num_rows {
            return self.inner.intern(cols, groups);
        }

        // Pass 1: assign each row a slot in `distinct_keys`, creating slots in
        // first-encounter order. Null keys share one slot; keys pointing at a
        // null dictionary entry keep their own slot here and collapse into the
        // null group when the inner implementation interns the entry itself.
        self.position_to_slot.clear();
        self.position_to_slot.resize(dict_len, UNSEEN);
        self.distinct_keys.clear();
        let mut null_slot = UNSEEN;

        // `groups` is a reused buffer, so no explicit reservation: it reaches
        // steady-state capacity after the first batches.
        groups.clear();

        let keys = dict.keys();
        let raw_keys = keys.values().as_ref();
        match keys.nulls().filter(|nulls| nulls.null_count() > 0) {
            None => {
                for &key in raw_keys {
                    let position = key.as_usize();
                    let mut slot = self.position_to_slot[position];
                    if slot == UNSEEN {
                        slot = self.distinct_keys.len();
                        self.position_to_slot[position] = slot;
                        self.distinct_keys.push(Some(key));
                    }
                    groups.push(slot);
                }
            }
            Some(nulls) => {
                for (row, &key) in raw_keys.iter().enumerate() {
                    let slot = if nulls.is_null(row) {
                        if null_slot == UNSEEN {
                            null_slot = self.distinct_keys.len();
                            self.distinct_keys.push(None);
                        }
                        null_slot
                    } else {
                        let position = key.as_usize();
                        let mut slot = self.position_to_slot[position];
                        if slot == UNSEEN {
                            slot = self.distinct_keys.len();
                            self.position_to_slot[position] = slot;
                            self.distinct_keys.push(Some(key));
                        }
                        slot
                    };
                    groups.push(slot);
                }
            }
        }

        // Pass 2: intern only the distinct entries. Reusing the original
        // values array keeps this zero-copy; only the keys are rebuilt.
        let distinct_key_array: PrimitiveArray<K> =
            self.distinct_keys.iter().copied().collect();
        let distinct_dict: ArrayRef = Arc::new(DictionaryArray::<K>::try_new(
            distinct_key_array,
            Arc::clone(dict.values()),
        )?);
        self.inner
            .intern(&[distinct_dict], &mut self.distinct_group_ids)?;

        // Pass 3: expand the distinct group ids back to all rows.
        for group in groups.iter_mut() {
            *group = self.distinct_group_ids[*group];
        }

        #[cfg(test)]
        {
            self.fast_path_batches += 1;
        }
        Ok(())
    }

    fn size(&self) -> usize {
        self.inner.size()
            + self.position_to_slot.capacity() * size_of::<usize>()
            + self.distinct_keys.capacity() * size_of::<Option<K::Native>>()
            + self.distinct_group_ids.capacity() * size_of::<usize>()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.inner.emit(emit_to)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.inner.clear_shrink(num_rows);
        self.position_to_slot = Vec::new();
        self.distinct_keys = Vec::new();
        self.distinct_group_ids = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{AsArray, Int32Array, StringArray, UInt32Array};
    use arrow::compute::cast;
    use arrow::datatypes::{Field, Int16Type, SchemaRef};

    use crate::aggregates::group_values::new_group_values;
    use crate::aggregates::order::GroupOrdering;

    fn dict_schema(key: DataType, value: DataType) -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new(
            "g",
            DataType::Dictionary(Box::new(key), Box::new(value)),
            true,
        )]))
    }

    fn int32_dict(keys: &[Option<i32>], values: &[Option<&str>]) -> ArrayRef {
        Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(keys.to_vec()),
            Arc::new(StringArray::from(values.to_vec())),
        ))
    }

    /// Interns `batches` through both the fast path and the per-row path,
    /// asserting identical group ids per batch and identical emitted arrays.
    ///
    /// Returns how many batches took the fast path and the emitted columns.
    fn assert_matches_per_row_path<K: ArrowDictionaryKeyType>(
        schema: &SchemaRef,
        batches: &[ArrayRef],
    ) -> (usize, Vec<ArrayRef>) {
        let mut fast = DictionaryFastPathGroupValues::<K>::new(
            new_group_values(Arc::clone(schema), &GroupOrdering::None).unwrap(),
        );
        let mut base =
            new_group_values(Arc::clone(schema), &GroupOrdering::None).unwrap();

        let mut fast_groups = Vec::new();
        let mut base_groups = Vec::new();
        for batch in batches {
            fast.intern(std::slice::from_ref(batch), &mut fast_groups)
                .unwrap();
            base.intern(std::slice::from_ref(batch), &mut base_groups)
                .unwrap();
            assert_eq!(
                fast_groups, base_groups,
                "group ids must match the per-row path"
            );
        }
        assert_eq!(fast.len(), base.len(), "group counts must match");

        let fast_emit = fast.emit(EmitTo::All).unwrap();
        let base_emit = base.emit(EmitTo::All).unwrap();
        assert_eq!(fast_emit.len(), base_emit.len());
        for (fast_col, base_col) in fast_emit.iter().zip(base_emit.iter()) {
            assert_eq!(
                fast_col.to_data(),
                base_col.to_data(),
                "emitted group values must match the per-row path"
            );
        }
        (fast.fast_path_batches(), fast_emit)
    }

    #[test]
    fn repeated_keys_take_fast_path_and_match() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // 12 rows, 3 dictionary entries: well under the D <= N/2 threshold.
        let keys = [0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1, 2].map(Some);
        let batch = int32_dict(&keys, &[Some("a"), Some("b"), Some("c")]);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 1, "expected the fast path to run");
        assert_eq!(emit[0].len(), 3);
    }

    #[test]
    fn null_keys_and_null_values_share_one_group() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // Row pattern: "a", key->null value, null key, "b", repeated. Null
        // keys and keys pointing at a null dictionary entry must land in the
        // same group, exactly like the materialized column would.
        let keys = vec![
            Some(0),
            Some(1),
            None,
            Some(2),
            Some(0),
            None,
            Some(1),
            Some(2),
            Some(0),
            Some(1),
        ];
        let batch = int32_dict(&keys, &[Some("a"), None, Some("b")]);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 1);
        // Groups: "a", null (shared), "b".
        assert_eq!(emit[0].len(), 3);
        assert_eq!(emit[0].null_count(), 1);
    }

    #[test]
    fn unused_dictionary_entries_create_no_groups() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // 8 dictionary entries but only 2 are referenced. Interning the whole
        // values array would fabricate 6 groups no input row belongs to.
        let values = ["a", "b", "c", "d", "e", "f", "g", "h"].map(Some);
        let keys = [3, 6, 3, 3, 6, 6, 3, 6, 3, 3, 6, 6, 3, 6, 3, 6].map(Some);
        let batch = int32_dict(&keys, &values);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 1);
        assert_eq!(emit[0].len(), 2, "unused entries must not become groups");
    }

    #[test]
    fn duplicate_dictionary_entries_collapse_into_one_group() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // Positions 0 and 1 hold the same string; both key values must map to
        // a single group.
        let keys = [0, 1, 0, 1, 0, 1, 0, 1].map(Some);
        let batch = int32_dict(&keys, &[Some("same"), Some("same")]);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 1);
        assert_eq!(emit[0].len(), 1);
    }

    #[test]
    fn dictionary_may_change_between_batches() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // Same logical values, different per-batch dictionaries (as produced
        // by per-page dictionaries): group ids must stay consistent.
        let batch1 = int32_dict(
            &[0, 1, 2, 1, 0, 2, 0, 1].map(Some),
            &[Some("a"), Some("b"), Some("c")],
        );
        let batch2 =
            int32_dict(&[1, 0, 1, 0, 1, 1, 0, 0].map(Some), &[Some("d"), Some("b")]);
        let batch3 = int32_dict(
            &[
                Some(0),
                None,
                Some(0),
                None,
                Some(0),
                Some(0),
                None,
                Some(0),
            ],
            &[Some("a")],
        );

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch1, batch2, batch3]);
        assert_eq!(fast_batches, 3);
        // Groups: a, b, c, d, null.
        assert_eq!(emit[0].len(), 5);
    }

    #[test]
    fn near_unique_batch_falls_back() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        let values: Vec<String> = (0..8).map(|i| format!("v{i}")).collect();
        let value_refs: Vec<Option<&str>> =
            values.iter().map(|v| Some(v.as_str())).collect();
        // D == N: every row is a distinct dictionary entry.
        let keys: Vec<Option<i32>> = (0..8).map(Some).collect();
        let batch = int32_dict(&keys, &value_refs);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 0, "near-unique batch must use the fallback");
        assert_eq!(emit[0].len(), 8);
    }

    #[test]
    fn mixed_fast_path_and_fallback_batches_stay_consistent() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        // Batch 1 is repetitive (fast path), batch 2 is near-unique
        // (fallback) and overlaps batch 1's values, batch 3 is repetitive
        // again and overlaps batch 2's values.
        let batch1 =
            int32_dict(&[0, 1, 0, 1, 0, 1, 0, 1].map(Some), &[Some("a"), Some("b")]);
        let batch2 = int32_dict(
            &[0, 1, 2, 3].map(Some),
            &[Some("b"), Some("c"), Some("d"), Some("e")],
        );
        let batch3 =
            int32_dict(&[0, 1, 0, 1, 1, 0, 0, 1].map(Some), &[Some("e"), Some("f")]);

        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch1, batch2, batch3]);
        assert_eq!(fast_batches, 2);
        // Groups: a, b, c, d, e, f.
        assert_eq!(emit[0].len(), 6);
    }

    #[test]
    fn empty_batch_falls_back() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        let batch = int32_dict(&[], &[Some("a")]);
        let (fast_batches, emit) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 0);
        assert!(emit.is_empty() || emit[0].is_empty());
    }

    #[test]
    fn sliced_input_matches() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        let keys = vec![
            Some(0),
            None,
            Some(1),
            Some(0),
            None,
            Some(1),
            Some(0),
            Some(1),
            Some(0),
            None,
        ];
        let full = int32_dict(&keys, &[Some("a"), Some("b")]);
        let sliced = full.slice(2, 6);

        let (fast_batches, _) =
            assert_matches_per_row_path::<Int32Type>(&schema, &[sliced]);
        assert_eq!(fast_batches, 1);
    }

    #[test]
    fn uint32_keys_supported() {
        let schema = dict_schema(DataType::UInt32, DataType::Utf8);
        let keys = [0u32, 1, 0, 1, 1, 0, 0, 1].map(Some);
        let batch: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::new(
            UInt32Array::from(keys.to_vec()),
            Arc::new(StringArray::from(vec![Some("x"), Some("y")])),
        ));

        let (fast_batches, emit) =
            assert_matches_per_row_path::<UInt32Type>(&schema, &[batch]);
        assert_eq!(fast_batches, 1);
        assert_eq!(emit[0].len(), 2);
    }

    #[test]
    fn matches_materialized_utf8_path() {
        let dict_schema = dict_schema(DataType::Int32, DataType::Utf8);
        let utf8_schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("g", DataType::Utf8, true)]));

        let batches = vec![
            int32_dict(
                &[
                    Some(0),
                    Some(1),
                    None,
                    Some(2),
                    Some(0),
                    Some(2),
                    None,
                    Some(1),
                ],
                &[Some("a"), None, Some("b")],
            ),
            int32_dict(&[0, 1, 1, 0, 1, 0, 0, 1].map(Some), &[Some("c"), Some("a")]),
        ];

        let mut fast = DictionaryFastPathGroupValues::<Int32Type>::new(
            new_group_values(Arc::clone(&dict_schema), &GroupOrdering::None).unwrap(),
        );
        let mut utf8_gv = new_group_values(utf8_schema, &GroupOrdering::None).unwrap();

        let mut fast_groups = Vec::new();
        let mut utf8_groups = Vec::new();
        for batch in &batches {
            let materialized = cast(batch.as_ref(), &DataType::Utf8).unwrap();
            fast.intern(std::slice::from_ref(batch), &mut fast_groups)
                .unwrap();
            utf8_gv.intern(&[materialized], &mut utf8_groups).unwrap();
            assert_eq!(fast_groups, utf8_groups);
        }
        assert_eq!(fast.fast_path_batches(), 2);

        let fast_emit = fast.emit(EmitTo::All).unwrap();
        let utf8_emit = utf8_gv.emit(EmitTo::All).unwrap();
        let fast_as_utf8 = cast(fast_emit[0].as_ref(), &DataType::Utf8).unwrap();
        assert_eq!(fast_as_utf8.to_data(), utf8_emit[0].to_data());
    }

    #[test]
    fn wrapper_only_applies_to_supported_single_dictionary_schemas() {
        // Observable behavior check: for schemas the wrapper does not claim,
        // `maybe_dictionary_fast_path` must still produce correct results by
        // returning the inner implementation.
        let unsupported = [
            // Unsupported key type.
            dict_schema(DataType::Int16, DataType::Utf8),
            // Unsupported value type.
            dict_schema(DataType::Int32, DataType::Int64),
            // Not a dictionary.
            Arc::new(Schema::new(vec![Field::new("g", DataType::Utf8, true)])),
        ];
        for schema in unsupported {
            let inner =
                new_group_values(Arc::clone(&schema), &GroupOrdering::None).unwrap();
            // Must not panic and must keep working as a plain GroupValues.
            let gv = maybe_dictionary_fast_path(&schema, inner);
            assert!(gv.is_empty());
            assert_eq!(gv.len(), 0);
        }

        // An Int16-keyed dictionary batch is not claimed by an Int32-typed
        // fast path: the downcast declines before any dictionary scanning.
        let int16_batch: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(
            arrow::array::Int16Array::from(vec![Some(0i16), Some(0)]),
            Arc::new(StringArray::from(vec![Some("a")])),
        ));
        assert!(
            single_dictionary_column::<Int32Type>(std::slice::from_ref(&int16_batch))
                .is_none()
        );
    }

    #[test]
    fn multi_column_input_falls_back() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        let mut fast = DictionaryFastPathGroupValues::<Int32Type>::new(
            new_group_values(Arc::clone(&schema), &GroupOrdering::None).unwrap(),
        );
        let dict = int32_dict(&[0, 0, 0, 0].map(Some), &[Some("a")]);
        let other: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3, 4]));
        let mut groups = Vec::new();
        // Two columns never take the fast path, whatever their types.
        let _ = fast.intern(&[dict, other], &mut groups);
        assert_eq!(fast.fast_path_batches(), 0);
    }

    #[test]
    fn emitted_type_stays_dictionary() {
        let schema = dict_schema(DataType::Int32, DataType::Utf8);
        let batch =
            int32_dict(&[0, 1, 0, 1, 0, 1, 0, 1].map(Some), &[Some("a"), Some("b")]);
        let mut fast = DictionaryFastPathGroupValues::<Int32Type>::new(
            new_group_values(Arc::clone(&schema), &GroupOrdering::None).unwrap(),
        );
        let mut groups = Vec::new();
        fast.intern(&[batch], &mut groups).unwrap();
        let emit = fast.emit(EmitTo::All).unwrap();
        let dict = emit[0].as_dictionary::<Int32Type>();
        assert_eq!(dict.len(), 2);
    }
}
