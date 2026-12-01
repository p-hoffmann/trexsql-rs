use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use crate::{
    DuckDBType, FromValue, Parameters, Result, ToValue,
    connection::{Connection, Context},
    data_chunk::DataChunkRef,
    enums::LogicalTypeID,
    environment::{Environment, StorageLocation},
    error::Error,
    storage_extension::{
        AttachInfo, DeleteInfo, InsertInfo, InsertSink, NameList, StorageExtensionBuilder, StorageExtensionCallbacks,
        TableBind,
    },
};

type Rows = Arc<Mutex<Vec<(i64, Option<String>)>>>;
type InsertTarget = (String, String, Vec<(String, LogicalTypeID)>);

#[derive(Default)]
struct Calls {
    list_schemas: AtomicUsize,
    list_tables: AtomicUsize,
    bind: AtomicUsize,
    dropped: AtomicUsize,
    options: Mutex<Vec<(String, String)>>,
    appends: AtomicUsize,
    finished: AtomicUsize,
    sinks_dropped: AtomicUsize,
    insert_targets: Mutex<Vec<InsertTarget>>,
    deletes: Mutex<Vec<(String, String, String)>>,
}

/// Schemas `Sales` (Orders, Items, Ghost, Broken) and `hr` (people).
///
/// Attached with the path `writable`, `Sales.Orders` has the columns `id BIGINT, note VARCHAR` and stores inserted
/// rows in `rows`.
struct FakeRemote {
    calls: Arc<Calls>,
    rows: Rows,
}

impl FakeRemote {
    fn new(calls: &Arc<Calls>) -> Self {
        Self {
            calls: calls.clone(),
            rows: Rows::default(),
        }
    }
}

struct FakeCatalog {
    label: String,
    writable: bool,
    calls: Arc<Calls>,
}

/// Buffers rows until `finish`. A negative id fails the append, and -2 also makes the drop panic; the note
/// `fail commit` fails `finish`.
struct FakeSink {
    rows: Rows,
    pending: Vec<(i64, Option<String>)>,
    calls: Arc<Calls>,
    panic_on_drop: bool,
}

impl Drop for FakeSink {
    fn drop(&mut self) {
        self.calls.sinks_dropped.fetch_add(1, Ordering::SeqCst);
        if self.panic_on_drop {
            panic!("the remote rollback panicked");
        }
    }
}

impl InsertSink for FakeSink {
    fn append(&mut self, _context: &Context, chunk: &DataChunkRef<'_>) -> Result<()> {
        self.calls.appends.fetch_add(1, Ordering::SeqCst);
        let ids = chunk.get_vector_at::<i64>(0)?.reader()?;
        let notes = chunk.get_vector_at::<String>(1)?.reader()?;
        for row in 0..chunk.row_count()? {
            let id = *ids.get(row)?.expect("id is not NULL");
            if id < 0 {
                self.panic_on_drop = id == -2;
                return Err(Error::invalid_input("the remote rejected the row".to_owned()));
            }
            self.pending.push((id, notes.get(row)?.map(str::to_owned)));
        }
        Ok(())
    }

    fn finish(mut self: Box<Self>, _context: &Context) -> Result<()> {
        self.calls.finished.fetch_add(1, Ordering::SeqCst);
        if self
            .pending
            .iter()
            .any(|(_, note)| note.as_deref() == Some("fail commit"))
        {
            return Err(Error::invalid_input("the remote commit failed".to_owned()));
        }
        let pending = std::mem::take(&mut self.pending);
        self.rows.lock().unwrap().extend(pending);
        Ok(())
    }
}

impl Drop for FakeCatalog {
    fn drop(&mut self) {
        self.calls.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

impl StorageExtensionCallbacks for FakeRemote {
    type Catalog = FakeCatalog;

    const WRITABLE: bool = true;

    fn attach(&self, _context: &Context, info: &AttachInfo<'_>) -> Result<FakeCatalog> {
        if info.path()? == "refuse" {
            return Err(Error::invalid_input("the remote refused the connection".to_owned()));
        }
        let mut options = Vec::new();
        for (name, value) in info.options()? {
            options.push((name, String::from_value(&value)?.unwrap_or_default()));
        }
        *self.calls.options.lock().unwrap() = options;
        if let Some(schema) = info.option("SCHEMA")? {
            info.set_default_schema(&String::from_value(&schema)?.unwrap_or_default())?;
        }
        Ok(FakeCatalog {
            label: format!("{}@{}", info.name()?, info.path()?),
            writable: info.path()? == "writable",
            calls: self.calls.clone(),
        })
    }

    fn list_schemas(&self, _context: &Context, _catalog: &FakeCatalog, names: &NameList<'_>) -> Result<()> {
        self.calls.list_schemas.fetch_add(1, Ordering::SeqCst);
        names.add("Sales")?;
        names.add("hr")
    }

    fn list_tables(
        &self,
        _context: &Context,
        _catalog: &FakeCatalog,
        schema: &str,
        names: &NameList<'_>,
    ) -> Result<()> {
        self.calls.list_tables.fetch_add(1, Ordering::SeqCst);
        let tables: &[&str] = match schema {
            "Sales" => &["Orders", "Items", "Ghost", "Broken"],
            "hr" => &["people"],
            _ => &[],
        };
        tables.iter().try_for_each(|table| names.add(table))
    }

    fn bind_table(
        &self,
        context: &Context,
        catalog: &FakeCatalog,
        schema: &str,
        table: &str,
        bind: &TableBind<'_>,
    ) -> Result<()> {
        self.calls.bind.fetch_add(1, Ordering::SeqCst);
        match (schema, table) {
            ("Sales", "Orders") if catalog.writable => {
                bind.set_function_name("repeat_row")?;
                bind.add_parameter(0i64.value(context)?)?;
                bind.add_parameter("".value(context)?)?;
                bind.add_parameter_with_name("num_rows", 0i64.value(context)?)?;
                bind.add_column("id", &i64::logical_type(context)?)?;
                bind.add_column("note", &String::logical_type(context)?)?;
            }
            ("Sales", "Orders") => {
                // The catalog state reaches the bind: the repeated value is the database's label.
                bind.set_function_name("repeat")?;
                bind.add_parameter(catalog.label.as_str().value(context)?)?;
                bind.add_parameter(3i64.value(context)?)?;
            }
            ("Sales", "Items") => {
                bind.set_function_name("repeat")?;
                bind.add_parameter(7i64.value(context)?)?;
                bind.add_parameter(2i64.value(context)?)?;
                bind.add_column("item_id", &i64::logical_type(context)?)?;
            }
            ("Sales", "Broken") => return Err(Error::invalid_input("the remote table is unreadable".to_owned())),
            ("hr", "people") => {
                bind.set_function_name("test_all_types")?;
                bind.add_parameter_with_name("use_large_enum", true.value(context)?)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn insert(&self, _context: &Context, catalog: &FakeCatalog, info: &InsertInfo<'_>) -> Result<Box<dyn InsertSink>> {
        if info.table()? == "Items" {
            return Err(Error::invalid_input("the remote table is read-only".to_owned()));
        }
        let columns = info
            .columns()?
            .into_iter()
            .map(|(name, logical_type)| Ok((name, logical_type.id()?)))
            .collect::<Result<Vec<_>>>()?;
        self.calls
            .insert_targets
            .lock()
            .unwrap()
            .push((info.schema()?.to_owned(), info.table()?.to_owned(), columns));
        Ok(Box::new(FakeSink {
            rows: self.rows.clone(),
            pending: Vec::new(),
            calls: catalog.calls.clone(),
            panic_on_drop: false,
        }))
    }

    fn delete(&self, _context: &Context, _catalog: &FakeCatalog, info: &DeleteInfo<'_>) -> Result<u64> {
        self.calls.deletes.lock().unwrap().push((
            info.schema()?.to_owned(),
            info.table()?.to_owned(),
            info.predicate()?.to_owned(),
        ));
        let mut rows = self.rows.lock().unwrap();
        let before = rows.len();
        match info.predicate()? {
            r#"("id" = 7)"# => rows.retain(|(id, _)| *id != 7),
            "" => rows.clear(),
            _ => {}
        }
        Ok((before - rows.len()) as u64)
    }
}

/// [`FakeRemote`] without the write callbacks.
struct ReadOnlyRemote(FakeRemote);

impl StorageExtensionCallbacks for ReadOnlyRemote {
    type Catalog = FakeCatalog;

    fn attach(&self, context: &Context, info: &AttachInfo<'_>) -> Result<FakeCatalog> {
        self.0.attach(context, info)
    }

    fn list_schemas(&self, context: &Context, catalog: &FakeCatalog, names: &NameList<'_>) -> Result<()> {
        self.0.list_schemas(context, catalog, names)
    }

    fn list_tables(&self, context: &Context, catalog: &FakeCatalog, schema: &str, names: &NameList<'_>) -> Result<()> {
        self.0.list_tables(context, catalog, schema, names)
    }

    fn bind_table(
        &self,
        context: &Context,
        catalog: &FakeCatalog,
        schema: &str,
        table: &str,
        bind: &TableBind<'_>,
    ) -> Result<()> {
        self.0.bind_table(context, catalog, schema, table, bind)
    }
}

fn single_i64(conn: &Connection, sql: &str) -> Result<i64> {
    let mut query = conn.query(sql, Parameters::None)?;
    let chunk = query.next_chunk()?.expect("one row");
    Ok(*chunk.get_vector_at::<i64>(0)?.reader()?.get(0)?.expect("non-NULL"))
}

fn single_string(conn: &Connection, sql: &str) -> Result<String> {
    let mut query = conn.query(sql, Parameters::None)?;
    let chunk = query.next_chunk()?.expect("one row");
    let vector = chunk.get_vector_at::<String>(0)?;
    let value = vector.reader()?.get(0)?.expect("non-NULL").to_string();
    Ok(value)
}

fn error_text(conn: &Connection, sql: &str) -> String {
    match conn
        .query(sql, Parameters::None)
        .and_then(|mut q| q.next_chunk().map(|_| ()))
    {
        Ok(()) => "<no error>".to_owned(),
        Err(error) => error.to_string(),
    }
}

#[test]
fn test_storage_extension_attach_and_query() -> Result<()> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let calls = Arc::new(Calls::default());
    StorageExtensionBuilder::new(FakeRemote::new(&calls)).register(&instance, "fake")?;
    let conn = instance.connect()?;

    conn.execute(
        "ATTACH 'remote' AS r (TYPE fake, SCHEMA 'Sales', TOKEN 'secret')",
        Parameters::None,
    )?;
    assert_eq!(
        *calls.options.lock().unwrap(),
        vec![
            ("schema".to_owned(), "Sales".to_owned()),
            ("token".to_owned(), "secret".to_owned())
        ]
    );
    assert_eq!(calls.list_schemas.load(Ordering::SeqCst), 0, "listing is lazy");

    assert_eq!(
        single_string(&conn, "SELECT * FROM r.Sales.Orders LIMIT 1")?,
        "r@remote"
    );
    assert_eq!(single_i64(&conn, "SELECT count(*) FROM r.sales.orders")?, 3);
    // The SCHEMA option made Sales the default schema.
    assert_eq!(single_i64(&conn, "SELECT count(*) FROM r.Orders")?, 3);
    assert_eq!(single_i64(&conn, "SELECT sum(item_id)::BIGINT FROM r.Sales.Items")?, 14);
    assert_eq!(single_i64(&conn, "SELECT count(*) FROM r.hr.people")?, 3);

    assert_eq!(calls.list_schemas.load(Ordering::SeqCst), 1);
    assert_eq!(calls.list_tables.load(Ordering::SeqCst), 2);
    assert_eq!(calls.bind.load(Ordering::SeqCst), 3, "each table is bound once");

    assert!(error_text(&conn, "SELECT * FROM r.Sales.Ghost").contains("Ghost"));
    assert!(error_text(&conn, "SELECT * FROM r.Sales.Broken").contains("the remote table is unreadable"));
    assert!(error_text(&conn, "CREATE TABLE r.Sales.t (i INTEGER)").contains("read-only"));

    assert_eq!(calls.dropped.load(Ordering::SeqCst), 0);
    conn.execute("DETACH r", Parameters::None)?;
    assert_eq!(
        calls.dropped.load(Ordering::SeqCst),
        1,
        "DETACH drops the catalog state"
    );

    assert!(error_text(&conn, "ATTACH 'refuse' AS r (TYPE fake)").contains("the remote refused the connection"));
    Ok(())
}

#[test]
fn test_storage_extension_type_name_taken() -> Result<()> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let calls = Arc::new(Calls::default());
    StorageExtensionBuilder::new(FakeRemote::new(&calls)).register(&instance, "fake")?;
    let again = StorageExtensionBuilder::new(FakeRemote::new(&calls)).register(&instance, "FAKE");
    assert!(again.is_err());
    Ok(())
}

fn writable_db(calls: &Arc<Calls>) -> Result<(Rows, Connection)> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let remote = FakeRemote::new(calls);
    let rows = remote.rows.clone();
    StorageExtensionBuilder::new(remote).register(&instance, "fake")?;
    let conn = instance.connect()?;
    conn.execute("ATTACH 'writable' AS db (TYPE fake)", Parameters::None)?;
    Ok((rows, conn))
}

#[test]
fn insert_reaches_the_sink() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let inserted = conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'first'), (2, NULL)"#,
        Parameters::None,
    )?;

    assert_eq!(inserted, 2);
    assert_eq!(*rows.lock().unwrap(), vec![(1, Some("first".to_owned())), (2, None)]);
    assert_eq!(calls.finished.load(Ordering::SeqCst), 1);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 1);
    assert_eq!(
        *calls.insert_targets.lock().unwrap(),
        vec![(
            "Sales".to_owned(),
            "Orders".to_owned(),
            vec![
                ("id".to_owned(), LogicalTypeID::BigInt),
                ("note".to_owned(), LogicalTypeID::Varchar)
            ]
        )]
    );
    Ok(())
}

#[test]
fn failed_insert_drops_the_sink_without_finish() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let error = error_text(
        &conn,
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'kept back'), (-1, 'bad')"#,
    );

    assert!(error.contains("the remote rejected the row"), "{error}");
    assert_eq!(calls.finished.load(Ordering::SeqCst), 0);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 1);
    assert!(rows.lock().unwrap().is_empty());

    conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (3, 'after')"#,
        Parameters::None,
    )?;
    assert_eq!(*rows.lock().unwrap(), vec![(3, Some("after".to_owned()))]);
    assert_eq!(calls.finished.load(Ordering::SeqCst), 1);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn delete_passes_the_predicate() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;
    conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (7, 'a'), (8, 'b'), (7, 'c')"#,
        Parameters::None,
    )?;

    let deleted = conn.execute(r#"DELETE FROM db."Sales"."Orders" WHERE id = 7"#, Parameters::None)?;

    assert_eq!(deleted, 2);
    assert_eq!(
        *calls.deletes.lock().unwrap(),
        vec![("Sales".to_owned(), "Orders".to_owned(), r#"("id" = 7)"#.to_owned())]
    );
    assert_eq!(*rows.lock().unwrap(), vec![(8, Some("b".to_owned()))]);
    Ok(())
}

#[test]
fn read_only_type_rejects_writes() -> Result<()> {
    let env = Environment::new()?;
    let instance = env.open(StorageLocation::InMemory)?;
    let calls = Arc::new(Calls::default());
    StorageExtensionBuilder::new(ReadOnlyRemote(FakeRemote::new(&calls))).register(&instance, "fake")?;
    let conn = instance.connect()?;
    conn.execute("ATTACH 'writable' AS db (TYPE fake)", Parameters::None)?;

    let read_only = r#"Cannot modify "db": databases attached through a C API storage extension are read-only"#;
    for sql in [
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'x')"#,
        r#"DELETE FROM db."Sales"."Orders" WHERE id = 7"#,
    ] {
        let error = error_text(&conn, sql);
        assert!(error.contains(read_only), "{sql}: {error}");
    }
    assert!(calls.insert_targets.lock().unwrap().is_empty());
    assert!(calls.deletes.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn insert_spanning_chunks_reaches_one_sink() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let inserted = conn.execute(
        r#"INSERT INTO db."Sales"."Orders" SELECT range, 'n' || range FROM range(5000)"#,
        Parameters::None,
    )?;

    assert_eq!(inserted, 5000);
    assert!(calls.appends.load(Ordering::SeqCst) > 1);
    assert_eq!(calls.finished.load(Ordering::SeqCst), 1);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 1);
    let expected = (0..5000).map(|id| (id, Some(format!("n{id}")))).collect::<Vec<_>>();
    assert_eq!(*rows.lock().unwrap(), expected);
    Ok(())
}

#[test]
fn panicking_sink_drop_does_not_abort() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let error = error_text(&conn, r#"INSERT INTO db."Sales"."Orders" VALUES (-2, 'bad')"#);

    assert!(error.contains("the remote rejected the row"), "{error}");
    assert_eq!(calls.finished.load(Ordering::SeqCst), 0);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 1);
    assert_eq!(single_i64(&conn, "SELECT 42::BIGINT")?, 42);
    conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'after')"#,
        Parameters::None,
    )?;
    assert_eq!(*rows.lock().unwrap(), vec![(1, Some("after".to_owned()))]);
    Ok(())
}

#[test]
fn failed_finish_fails_the_insert() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let error = error_text(&conn, r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'fail commit')"#);

    assert!(error.contains("the remote commit failed"), "{error}");
    assert_eq!(calls.finished.load(Ordering::SeqCst), 1);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 1);
    assert!(rows.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn failed_insert_callback_creates_no_sink() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;

    let error = error_text(&conn, r#"INSERT INTO db."Sales"."Items" VALUES (1)"#);

    assert!(error.contains("the remote table is read-only"), "{error}");
    assert_eq!(calls.appends.load(Ordering::SeqCst), 0);
    assert_eq!(calls.sinks_dropped.load(Ordering::SeqCst), 0);
    conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'after')"#,
        Parameters::None,
    )?;
    assert_eq!(rows.lock().unwrap().len(), 1);
    Ok(())
}

#[test]
fn delete_without_where_passes_an_empty_predicate() -> Result<()> {
    let calls = Arc::new(Calls::default());
    let (rows, conn) = writable_db(&calls)?;
    conn.execute(
        r#"INSERT INTO db."Sales"."Orders" VALUES (1, 'a'), (2, 'b')"#,
        Parameters::None,
    )?;

    let deleted = conn.execute(r#"DELETE FROM db."Sales"."Orders""#, Parameters::None)?;

    assert_eq!(deleted, 2);
    assert_eq!(
        *calls.deletes.lock().unwrap(),
        vec![("Sales".to_owned(), "Orders".to_owned(), String::new())]
    );
    assert!(rows.lock().unwrap().is_empty());
    Ok(())
}
