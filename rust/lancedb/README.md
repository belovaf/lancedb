# LanceDB Rust SDK

<a href="https://crates.io/crates/lancedb">![img](https://img.shields.io/crates/v/lancedb)</a>
<a href="https://docs.rs/lancedb/latest/lancedb/">![Docs.rs](https://img.shields.io/docsrs/lancedb)</a>

LanceDB is the multimodal lakehouse for AI, where teams store, generate features, search, and curate the data that trains their models. Built on the open [Lance format](https://lance.org).

- **Transform**: add feature columns without rewriting the table.
- **Search**: vector, full-text and hybrid search with SQL filters.
- **Curate**: filter, sample, merge and delete rows; tag and time-travel versions.
- **Train**: stream shuffled, split batches into your training loop.

Every Lance dataset is already a LanceDB table:

```rust
let db = lancedb::connect("/data").execute().await?;
let tbl = db.open_table("frames").execute().await?; // opens /data/frames.lance
```

Docs: https://docs.lancedb.com

> [!TIP]
> A transitive dependency of `lancedb` is `lzma-sys`, which uses dynamic linking
> by default. If you want to statically link `lzma-sys`, you should activate it's
> `static` feature by adding the following to your dependencies:
>
> ```toml
> lzma-sys = { version = "*", features = ["static"] }
> ```

## Full-text search over externally stored documents

This fork of LanceDB Embedded can index a document per row while keeping the
source text in another table. For example, each row in a chunks table can
identify a byte range in an immutable file revision. BM25, filters, vector
search and reciprocal rank fusion all refer to the chunk row.

At table creation, mark a top-level UTF-8 field as the document key. A key
must always identify the same text. Include the file revision and byte range
in the key, or use a unique ID derived from them. Use a new key when content
changes. The marker is immutable, so migrating a table requires a new field
or table.

```rust
use arrow_schema::{DataType, Field};
use std::collections::HashMap;

let id = Field::new("id", DataType::Utf8, false).with_metadata(HashMap::from([
    ("lance:fts_source".into(), "key-v1".into()),
]));
```

Bind a lookup to the exact chunks revision you used to prepare the source.
In this example, `lookup` is an application callback that takes an
`arrow_array::StringArray` and asynchronously returns
`lance::Result<HashMap<String, String>>`. Each batch contains up to 2048 keys.
Return one entry for every distinct key. An empty document is a valid entry.
A missing entry fails the operation.

```rust
use lancedb::index::{Index, scalar::FtsIndexBuilder};

let ds = chunks.dataset().unwrap().get().await?;
let revision = ds.snapshot_identity().unwrap();
let chunks = chunks.with_fts_source("id", &revision, lookup).await?;
let params = FtsIndexBuilder::code()
    .split_identifiers(true)
    .preserve_original(true)
    .language("Russian")?
    .stem(true);
chunks.create_index(&["id"], Index::FTS(params))
    .name("documents".into())
    .execute().await?;
```

Use the returned handle for subsequent operations. It keeps its own view of
the table and observes its own commits. A read-only handle stays read-only.
Naming the index separately keeps a B-tree named `id_idx` available for key
lookups. Projections and ordinary comparisons on `id` still return and
compare keys.

A fully covered search works after reopening without the callback. After an
append or update, bind the new revision to search the uncovered rows or run
`chunks.optimize_indices(OptimizeOptions::append().index_names(vec!["documents".into()])).await?`
with `lance_index::optimize::OptimizeOptions`. Rebind before rebuilding with
`.replace(true)`. Bind after compaction if another step needs source text.

For recovery, retain matching file and chunk snapshots together. Resolve keys
using the pinned chunk locations and check each file revision and UTF-8 range.
The application owns this cross-table consistency check. Physical row addresses
can change on compaction and must never serve as durable document keys.

Use this fork for all FTS readers and writers of marked fields. Clients that
ignore the marker may tokenize keys. External FTS does not support namespace
pushdown, index-only fast search, FTS as a post-filter, or direct cursor
reads of uncovered text. Ordinary SQL prefilters and hybrid RRF are supported.
