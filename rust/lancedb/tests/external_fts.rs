// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

use std::{collections::HashMap, sync::Arc, time::Instant};

use arrow_array::{
    ArrayRef, BooleanArray, FixedSizeListArray, RecordBatch, StringArray, UInt64Array,
    cast::AsArray,
    types::{Float32Type, UInt64Type},
};
use arrow_schema::{Field, Schema};
use futures::TryStreamExt;
use lance_core::datatypes::FTS_SOURCE_KEY;
use lance_index::{optimize::OptimizeOptions, scalar::FullTextSearchQuery};
use lancedb::{
    Table, connect,
    index::{Index, scalar::FtsIndexBuilder, vector::IvfFlatIndexBuilder},
    query::{ExecutableQuery, QueryBase, Select},
    rerankers::rrf::RRFReranker,
    table::OptimizeAction,
};

const FILTER: &str =
    "repository_id = 'main' AND language = 'rust' AND path LIKE 'src/%' AND imports_only = false";

struct Corpus {
    text: String,
    ranges: Vec<(u64, u64)>,
}

impl Corpus {
    fn new(rows: usize) -> Self {
        let mut text = String::new();
        let mut ranges = Vec::with_capacity(rows);
        for i in 0..rows {
            let start = text.len();
            let symbol = match i {
                0..=4 => "parseTokenStream",
                5 => "parseTokenStream parseTokenStream",
                6 => "readConfig",
                _ => "decodeRecord",
            };
            text.push_str(&format!(
                "fn {symbol}() {{ /* документами номер {i} */ }}\n"
            ));
            for n in 0..6 {
                text.push_str(&format!(
                    "let record_{n} = schema.lookup(field_{i}).unwrap_or_default();\n"
                ));
            }
            ranges.push((start as u64, text.len() as u64));
        }
        Self { text, ranges }
    }

    fn file(&self) -> RecordBatch {
        RecordBatch::try_from_iter([
            ("id", Arc::new(StringArray::from(vec!["f"])) as ArrayRef),
            (
                "text",
                Arc::new(StringArray::from(vec![self.text.as_str()])) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    fn chunks(&self, range: std::ops::Range<usize>, external: bool) -> RecordBatch {
        let strings = |value: fn(usize) -> &'static str| -> ArrayRef {
            Arc::new(StringArray::from_iter_values(range.clone().map(value)))
        };
        let vector = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            range.clone().map(|i| Some([Some(i as f32), Some(1.0)])),
            2,
        );
        let mut columns: Vec<(&str, ArrayRef)> = vec![
            (
                "id",
                Arc::new(StringArray::from_iter_values(
                    range.clone().map(|i| format!("k{i}")),
                )),
            ),
            ("file_id", strings(|_| "f")),
            (
                "start_byte",
                Arc::new(UInt64Array::from_iter_values(
                    range.clone().map(|i| self.ranges[i].0),
                )),
            ),
            (
                "end_byte",
                Arc::new(UInt64Array::from_iter_values(
                    range.clone().map(|i| self.ranges[i].1),
                )),
            ),
            (
                "repository_id",
                strings(|i| if i == 1 { "other" } else { "main" }),
            ),
            (
                "language",
                strings(|i| if i == 2 { "java" } else { "rust" }),
            ),
            (
                "path",
                strings(|i| if i == 3 { "lib/mod.rs" } else { "src/f.rs" }),
            ),
            (
                "imports_only",
                Arc::new(BooleanArray::from_iter(range.clone().map(|i| Some(i == 4)))),
            ),
            ("vector", Arc::new(vector)),
        ];
        if !external {
            columns.push((
                "text",
                Arc::new(StringArray::from_iter_values(range.map(|i| {
                    let (start, end) = self.ranges[i];
                    &self.text[start as usize..end as usize]
                }))),
            ));
        }
        let fields = columns
            .iter()
            .map(|(name, array)| {
                let field = Field::new(*name, array.data_type().clone(), false);
                if external && *name == "id" {
                    field.with_metadata(HashMap::from([(FTS_SOURCE_KEY.into(), "key-v1".into())]))
                } else {
                    field
                }
            })
            .collect::<Vec<_>>();
        RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns.into_iter().map(|(_, a)| a).collect(),
        )
        .unwrap()
    }
}

// Reconstruct the document lookup from two pinned tables, without a text column in chunks.
async fn bind(chunks: &Table, files: &Table) -> Table {
    let chunks_snapshot = chunks.query_snapshot().await.unwrap();
    let ds = chunks_snapshot.dataset().unwrap().get().await.unwrap();
    let revision = ds.snapshot_identity().unwrap();
    let mut locations = HashMap::new();
    let mut batches = chunks_snapshot
        .query()
        .select(Select::columns(&[
            "id",
            "file_id",
            "start_byte",
            "end_byte",
        ]))
        .execute()
        .await
        .unwrap();
    while let Some(batch) = batches.try_next().await.unwrap() {
        for row in 0..batch.num_rows() {
            let id = batch["id"].as_string::<i32>().value(row);
            let start = batch["start_byte"].as_primitive::<UInt64Type>().value(row) as usize;
            let end = batch["end_byte"].as_primitive::<UInt64Type>().value(row) as usize;
            assert_eq!(batch["file_id"].as_string::<i32>().value(row), "f");
            locations.insert(id.to_owned(), start..end);
        }
    }
    let locations = Arc::new(locations);
    let file = files
        .query_snapshot()
        .await
        .unwrap()
        .query()
        .only_if("id = 'f'")
        .execute()
        .await
        .unwrap()
        .try_next()
        .await
        .unwrap()
        .unwrap();
    chunks
        .with_fts_source("id", &revision, move |keys| {
            let locations = locations.clone();
            let file = file.clone();
            async move {
                let text = file["text"].as_string::<i32>().value(0);
                Ok(keys
                    .iter()
                    .flatten()
                    .map(|k| (k.to_owned(), text[locations[k].clone()].to_owned()))
                    .collect())
            }
        })
        .await
        .unwrap()
}

async fn index(table: &Table, column: &str) {
    let params = FtsIndexBuilder::code()
        .split_identifiers(true)
        .preserve_original(true)
        .language("Russian")
        .unwrap()
        .stem(true)
        .num_workers(1);
    table
        .create_index(&[column], Index::FTS(params))
        .name("documents".into())
        .replace(true)
        .execute()
        .await
        .unwrap();
}

async fn search(table: &Table, term: &str, hybrid: bool) -> lancedb::Result<Vec<(String, f32)>> {
    let query = table
        .query()
        .full_text_search(FullTextSearchQuery::new(term.into()))
        .only_if(FILTER)
        .select(Select::columns(&["id"]))
        .limit(8);
    let (mut batches, score) = if hybrid {
        let query = query
            .nearest_to(&[6.1f32, 1.0][..])?
            .nprobes(2)?
            .rerank(Arc::new(RRFReranker::default()));
        let plan = query.explain_plan(false).await?;
        assert!(plan.contains("ANNIvf"), "{plan}");
        (query.execute().await?, "_relevance_score")
    } else {
        (query.execute().await?, "_score")
    };
    let mut hits = vec![];
    while let Some(batch) = batches.try_next().await? {
        let ids = batch["id"].as_string::<i32>();
        let scores = batch[score].as_primitive::<Float32Type>();
        hits.extend((0..batch.num_rows()).map(|i| (ids.value(i).to_owned(), scores.value(i))));
    }
    Ok(hits)
}

#[tokio::test]
async fn compare_bm25_and_hybrid_with_stored_documents() {
    let dir = tempfile::tempdir().unwrap();
    let db = connect(dir.path().to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let corpus = Corpus::new(129);
    let file = corpus.file();
    let files = db.create_table("files", file).execute().await.unwrap();
    let stored = db
        .create_table("stored", corpus.chunks(0..128, false))
        .execute()
        .await
        .unwrap();
    let chunks = db
        .create_table("chunks", corpus.chunks(0..128, true))
        .execute()
        .await
        .unwrap();
    assert!(
        chunks
            .schema()
            .await
            .unwrap()
            .field_with_name("text")
            .is_err()
    );
    for table in [&chunks, &stored] {
        table
            .create_index(&["id"], Index::BTree(Default::default()))
            .execute()
            .await
            .unwrap();
        table
            .create_index(
                &["vector"],
                Index::IvfFlat(IvfFlatIndexBuilder::default().num_partitions(2)),
            )
            .execute()
            .await
            .unwrap();
    }
    index(&stored, "text").await;
    index(&bind(&chunks, &files).await, "id").await;
    let chunks = db.open_table("chunks").execute().await.unwrap();
    assert_eq!(
        chunks.count_rows(Some("id = 'k5'".into())).await.unwrap(),
        1
    );
    assert!(
        chunks
            .list_indices()
            .await
            .unwrap()
            .iter()
            .any(|i| i.name == "id_idx")
    );
    for term in ["token", "parseTokenStream", "документ"] {
        let reference = search(&stored, term, false).await.unwrap();
        assert!(!reference.is_empty(), "{term}");
        if term == "token" {
            assert_eq!(
                reference.iter().map(|h| h.0.as_str()).collect::<Vec<_>>(),
                ["k5", "k0"]
            );
        }
        assert_eq!(search(&chunks, term, false).await.unwrap(), reference);
    }
    let reference = search(&stored, "token", true).await.unwrap();
    assert!(reference.iter().any(|hit| hit.0 == "k6"));
    assert_eq!(search(&chunks, "token", true).await.unwrap(), reference);
    chunks
        .add(corpus.chunks(128..129, true))
        .execute()
        .await
        .unwrap();
    stored
        .add(corpus.chunks(128..129, false))
        .execute()
        .await
        .unwrap();
    let err = search(&chunks, "128", false).await.unwrap_err();
    assert!(err.to_string().contains("missing FTS source"), "{err}");
    let pinned = bind(&chunks.query_snapshot().await.unwrap(), &files).await;
    let err = pinned.drop_index("documents").await.unwrap_err();
    assert!(err.to_string().contains("cannot be modified"), "{err}");
    let chunks = bind(&chunks, &files).await;
    let reference = search(&stored, "128", false).await.unwrap();
    assert_eq!(reference[0].0, "k128");
    assert_eq!(search(&chunks, "128", false).await.unwrap(), reference);
    for hybrid in [false, true] {
        assert_eq!(
            search(&chunks, "token 128", hybrid).await.unwrap(),
            search(&stored, "token 128", hybrid).await.unwrap()
        );
    }
    for table in [&chunks, &stored] {
        table
            .optimize(OptimizeAction::Index(
                OptimizeOptions::append().index_names(vec!["documents".into()]),
            ))
            .await
            .unwrap();
    }
    let chunks = db.open_table("chunks").execute().await.unwrap();
    assert_eq!(
        search(&chunks, "128", false).await.unwrap(),
        search(&stored, "128", false).await.unwrap()
    );
    assert_eq!(search(&pinned, "128", false).await.unwrap(), reference);
    assert!(pinned.version().await.unwrap() < chunks.version().await.unwrap());
    chunks.drop_index("documents").await.unwrap();
    let chunks = db.open_table("chunks").execute().await.unwrap();
    index(&bind(&chunks, &files).await, "id").await;
    let chunks = db.open_table("chunks").execute().await.unwrap();
    assert_eq!(
        search(&chunks, "token", true).await.unwrap(),
        search(&stored, "token", true).await.unwrap()
    );
}

fn bytes(path: &std::path::Path) -> u64 {
    if path.is_file() {
        return path.metadata().unwrap().len();
    }
    std::fs::read_dir(path)
        .unwrap()
        .map(|entry| bytes(&entry.unwrap().path()))
        .sum()
}

// Run explicitly with --ignored --nocapture. No timing thresholds in CI.
#[tokio::test]
#[ignore = "reports paired storage and wall-clock measurements"]
async fn measure_external_fts() {
    const ROWS: usize = 32768;
    let dir = tempfile::tempdir().unwrap();
    let db = connect(dir.path().to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let corpus = Corpus::new(ROWS);
    let file = corpus.file();
    let files = db.create_table("files", file).execute().await.unwrap();
    let mut reference = None;
    for (name, external) in [("stored", false), ("chunks", true)] {
        let table = db
            .create_table(name, corpus.chunks(0..ROWS, external))
            .execute()
            .await
            .unwrap();
        let start = Instant::now();
        let table = if external {
            bind(&table, &files).await
        } else {
            table
        };
        let lookup = start.elapsed();
        index(&table, if external { "id" } else { "text" }).await;
        let build = start.elapsed();
        let table = db.open_table(name).execute().await.unwrap();
        let hits = search(&table, "token", false).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(reference.get_or_insert_with(|| hits.clone()), &hits);
        let mut queries = Vec::new();
        for _ in 0..31 {
            let start = Instant::now();
            assert_eq!(search(&table, "token", false).await.unwrap(), hits);
            queries.push(start.elapsed());
        }
        queries.sort();
        let root = dir.path().join(format!("{name}.lance"));
        eprintln!(
            "{name} rows={ROWS} input={} lookup={lookup:?} build_including_lookup={build:?} query_median={:?} data={} index={}",
            corpus.text.len(),
            queries[15],
            bytes(&root.join("data")),
            bytes(&root.join("_indices"))
        );
    }
}
