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

//! Oracle tests for grouping on dictionary-encoded columns.
//!
//! Each test runs the same aggregation twice: once over a dictionary-encoded
//! group column and once over its materialized (cast to Utf8) twin, and
//! asserts identical results. This pins the partial-stage dictionary fast
//! path (and its fallback) to the semantics of plain string grouping,
//! including null keys, null dictionary entries, unused entries, and
//! dictionaries that change from batch to batch.

use super::*;
use arrow::array::{ArrayRef, Int64Array};
use arrow::compute::cast;
use arrow::datatypes::Int32Type;

/// One batch of test data: dictionary keys, per-batch dictionary values, and
/// an Int64 aggregation input starting at `v_start`.
#[derive(Clone)]
struct DictBatch {
    keys: Vec<Option<i32>>,
    values: Vec<Option<&'static str>>,
    v_start: i64,
}

/// Registers `t_dict` (Dictionary(Int32, Utf8) group column) and `t_plain`
/// (the same data with the group column cast to Utf8) in a fresh context.
async fn register_dict_and_plain_tables(
    batches: &[DictBatch],
    target_partitions: usize,
) -> Result<SessionContext> {
    let dict_type =
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let dict_schema = Arc::new(Schema::new(vec![
        Field::new("g", dict_type, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let plain_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Utf8, true),
        Field::new("v", DataType::Int64, true),
    ]));

    let mut dict_batches = Vec::new();
    let mut plain_batches = Vec::new();
    for batch in batches {
        let dict: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(batch.keys.clone()),
            Arc::new(StringArray::from(batch.values.clone())),
        ));
        let v: ArrayRef = Arc::new(Int64Array::from(
            (0..batch.keys.len())
                .map(|i| {
                    // Sprinkle nulls into the aggregated column as well.
                    (i % 7 != 3).then_some(batch.v_start + i as i64)
                })
                .collect::<Vec<_>>(),
        ));
        let plain = cast(dict.as_ref(), &DataType::Utf8)?;
        dict_batches.push(RecordBatch::try_new(
            Arc::clone(&dict_schema),
            vec![Arc::clone(&dict), Arc::clone(&v)],
        )?);
        plain_batches.push(RecordBatch::try_new(
            Arc::clone(&plain_schema),
            vec![plain, v],
        )?);
    }

    let ctx = SessionContext::new_with_config(
        SessionConfig::new().with_target_partitions(target_partitions),
    );
    ctx.register_table(
        "t_dict",
        Arc::new(MemTable::try_new(dict_schema, vec![dict_batches])?),
    )?;
    ctx.register_table(
        "t_plain",
        Arc::new(MemTable::try_new(plain_schema, vec![plain_batches])?),
    )?;
    Ok(ctx)
}

/// Runs `sql` against both tables and asserts identical printed results.
async fn assert_dict_matches_plain(ctx: &SessionContext, sql: &str) -> Result<()> {
    let dict_results = ctx
        .sql(&sql.replace("{table}", "t_dict"))
        .await?
        .collect()
        .await?;
    let plain_results = ctx
        .sql(&sql.replace("{table}", "t_plain"))
        .await?
        .collect()
        .await?;
    assert_eq!(
        batches_to_string(&dict_results),
        batches_to_string(&plain_results),
        "dictionary and materialized group-by must produce identical results for {sql}"
    );
    Ok(())
}

// Aggregates are aliased so both tables produce identical column headers.
const GROUP_BY_QUERIES: &[&str] = &[
    "SELECT g, COUNT(*) AS c, COUNT(v) AS cv, SUM(v) AS s, MIN(v) AS mn, \
     MAX(v) AS mx FROM {table} GROUP BY g ORDER BY g ASC NULLS FIRST",
    "SELECT g, AVG(v) AS a, COUNT(DISTINCT v) AS cd FROM {table} \
     GROUP BY g ORDER BY g ASC NULLS FIRST",
    "SELECT COUNT(*) AS c FROM (SELECT g FROM {table} GROUP BY g)",
];

/// Repetitive batches (few distinct values, many rows): the partial stage
/// takes the dictionary fast path. Covers null keys, null dictionary
/// entries, unused entries, and per-batch (changing) dictionaries.
#[tokio::test]
async fn dict_group_by_matches_materialized_low_cardinality() -> Result<()> {
    let cycle_a = [Some(0), Some(1), None, Some(2), Some(3), Some(1)];
    let batch_a = DictBatch {
        // 96 rows over 4 referenced entries, incl. a null entry (idx 1) and
        // null keys; entry "unused_a" (idx 4) is never referenced.
        keys: (0..96).map(|i| cycle_a[i % cycle_a.len()]).collect(),
        values: vec![
            Some("apple"),
            None,
            Some("banana"),
            Some("cherry"),
            Some("unused_a"),
        ],
        v_start: 0,
    };
    let cycle_b = [Some(1), Some(0), Some(1), None, Some(2)];
    let batch_b = DictBatch {
        // Different dictionary for the same logical values plus a new one:
        // positions shift between batches, so any cached per-batch mapping
        // must be rebuilt.
        keys: (0..90).map(|i| cycle_b[i % cycle_b.len()]).collect(),
        values: vec![Some("banana"), Some("date"), Some("apple")],
        v_start: 1000,
    };
    let batch_c = DictBatch {
        // All-null-key batch with a dictionary of only unused entries.
        keys: vec![None; 24],
        values: vec![Some("unused_b"), Some("unused_c")],
        v_start: 2000,
    };

    for partitions in [1, 3] {
        let ctx = register_dict_and_plain_tables(
            &[batch_a.clone(), batch_b.clone(), batch_c.clone()],
            partitions,
        )
        .await?;
        for sql in GROUP_BY_QUERIES {
            assert_dict_matches_plain(&ctx, sql).await?;
        }
    }
    Ok(())
}

/// Near-unique batch (D == N): the partial stage must fall back to per-row
/// interning and still produce identical results.
#[tokio::test]
async fn dict_group_by_matches_materialized_near_unique() -> Result<()> {
    let values: Vec<String> = (0..64).map(|i| format!("unique_{i:03}")).collect();
    let leaked: Vec<Option<&'static str>> = values
        .into_iter()
        .map(|v| Some(&*Box::leak(v.into_boxed_str())))
        .collect();
    let batch = DictBatch {
        keys: (0..64).map(Some).collect(),
        values: leaked,
        v_start: 0,
    };

    let ctx = register_dict_and_plain_tables(&[batch], 2).await?;
    for sql in GROUP_BY_QUERIES {
        assert_dict_matches_plain(&ctx, sql).await?;
    }
    Ok(())
}

/// Mix of repetitive and near-unique batches in one table: fast-path and
/// fallback batches must intern into one consistent group table.
#[tokio::test]
async fn dict_group_by_mixed_batch_shapes() -> Result<()> {
    let repetitive = DictBatch {
        keys: (0..80).map(|i| Some(i % 3)).collect(),
        values: vec![Some("x"), Some("y"), Some("z")],
        v_start: 0,
    };
    let near_unique = DictBatch {
        keys: (0..8).map(Some).collect(),
        values: vec![
            Some("x"),
            Some("q0"),
            Some("q1"),
            Some("q2"),
            Some("q3"),
            Some("q4"),
            Some("y"),
            Some("q5"),
        ],
        v_start: 500,
    };

    let ctx = register_dict_and_plain_tables(&[repetitive, near_unique], 1).await?;
    for sql in GROUP_BY_QUERIES {
        assert_dict_matches_plain(&ctx, sql).await?;
    }
    Ok(())
}
