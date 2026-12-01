//! Storage extensions: `ATTACH '<path>' AS db (TYPE <type>)` backed by callbacks.
//!
//! A storage extension serves a read-only catalog whose schemas and tables come from a
//! [`StorageExtensionCallbacks`] implementation, which is the shape of a remote-database connector:
//!
//! - [`attach`](StorageExtensionCallbacks::attach) validates the path and options and returns per-database state,
//! - [`list_schemas`](StorageExtensionCallbacks::list_schemas) and
//!   [`list_tables`](StorageExtensionCallbacks::list_tables) report names,
//! - [`bind_table`](StorageExtensionCallbacks::bind_table) names the table function that reads one table.
//!
//! DuckDB caches every answer for as long as the database stays attached, lists lazily, and binds a table on first
//! use. A lookup of a schema or table that was not listed asks the list callback again, so one created remotely
//! after the listing is found; names are only added. A failed callback is not cached. The scan function must be a plain table function, not a table in-out
//! function such as `range`.
//!
//! # Writes
//!
//! A type that sets [`WRITABLE`](StorageExtensionCallbacks::WRITABLE) also serves `INSERT` and `DELETE`:
//!
//! - [`insert`](StorageExtensionCallbacks::insert) opens an [`InsertSink`] per statement, which receives the rows in
//!   chunks and is [finished](InsertSink::finish) once after the last one; a failed statement drops it unfinished,
//! - [`delete`](StorageExtensionCallbacks::delete) deletes the rows matching a [predicate](DeleteInfo::predicate)
//!   rendered from the statement's `WHERE` clause.
//!
//! DuckDB keeps no copy of the rows and does not undo remote writes when a statement or its transaction fails or rolls
//! back. Other statements that modify the database (UPDATE, MERGE, RETURNING, ON CONFLICT, DDL) still fail, and
//! without `WRITABLE` INSERT and DELETE fail as read-only too.

use crate::{
    Result,
    builder_helpers::{OpaqueHandle, get_opaque_data_ref, get_opaque_data_ref_mut, handle_unwind, into_opaque},
    check_api_call,
    connection::Context,
    data_chunk::DataChunkRef,
    error::{DuckDBError, Error},
    ffi,
    ffi_str::DuckDBStr,
    handles::StorageExtensionBuilderLink,
    logical_type::LogicalType,
    qualified_name::QualifiedName,
    raw::{FromRaw, RawExt},
    value::Value,
    vector::StorageKind,
};

/// The ATTACH being served.
#[derive(Debug)]
pub struct AttachInfo<'a> {
    info: ffi::duckdb_v2_storage_attach_info_handle,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl AttachInfo<'_> {
    /// The name the database is attached as.
    pub fn name(&self) -> Result<&str> {
        check_api_call!(ffi::duckdb_v2_storage_attach_info_get_name, self.info, RET)
            .map(|name| DuckDBStr::from_raw(name).as_str().unwrap_or_default())
    }

    /// The attached path, with a leading `<type>:` prefix already stripped when it selected the type.
    pub fn path(&self) -> Result<&str> {
        check_api_call!(ffi::duckdb_v2_storage_attach_info_get_path, self.info, RET)
            .map(|path| DuckDBStr::from_raw(path).as_str().unwrap_or_default())
    }

    /// The `(KEY value)` options passed on to the storage extension, lowercased and ordered by name.
    pub fn options(&self) -> Result<Vec<(String, Value)>> {
        let count = check_api_call!(ffi::duckdb_v2_storage_attach_info_get_option_count, self.info, RET)?;
        let mut options = Vec::with_capacity(count as usize);
        for index in 0..count {
            let name = check_api_call!(
                ffi::duckdb_v2_storage_attach_info_get_option_name,
                self.info,
                index,
                RET
            )?;
            let name = DuckDBStr::from_raw(name).as_str().unwrap_or_default().to_owned();
            let handle = check_api_call!(
                ffi::duckdb_v2_storage_attach_info_get_option_value,
                self.info,
                index,
                RET
            )?;
            options.push((name, Value { handle }));
        }
        Ok(options)
    }

    /// The value of the option `name` (matched case-insensitively), if it was given.
    pub fn option(&self, name: &str) -> Result<Option<Value>> {
        Ok(self
            .options()?
            .into_iter()
            .find(|(option, _)| option.eq_ignore_ascii_case(name))
            .map(|(_, value)| value))
    }

    /// Set the schema that `<database>.<table>` and `USE <database>` resolve to. Defaults to `main`.
    pub fn set_default_schema(&self, schema: &str) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_storage_attach_info_set_default_schema,
            self.info,
            &schema.into()
        )
    }
}

/// Collects the names reported by a list callback.
#[derive(Debug)]
pub struct NameList<'a> {
    info: ffi::duckdb_v2_storage_list_info_handle,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl NameList<'_> {
    /// Report one schema or table. Names match case-insensitively; a repeated name is kept once.
    pub fn add(&self, name: &str) -> Result<()> {
        check_api_call!(ffi::duckdb_v2_storage_list_info_add_name, self.info, &name.into())
    }
}

/// Names the table function that reads one table.
#[derive(Debug)]
pub struct TableBind<'a> {
    info: ffi::duckdb_v2_storage_bind_info_handle,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl TableBind<'_> {
    /// Name the table function, optionally qualified by schema and catalog. Not naming one makes the table unknown.
    pub fn set_function(&self, name: &QualifiedName) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_storage_bind_info_set_function_name,
            self.info,
            name.raw()
        )
    }

    /// Name an unqualified table function.
    pub fn set_function_name(&self, name: &str) -> Result<()> {
        self.set_function(&QualifiedName::from_parts(&[name])?)
    }

    /// Append a positional argument. Requires the function to be named first.
    pub fn add_parameter(&self, value: Value) -> Result<()> {
        check_api_call!(ffi::duckdb_v2_storage_bind_info_add_argument, self.info, value.handle)
    }

    /// Append a named argument, as `name := value`. Requires the function to be named first.
    pub fn add_parameter_with_name(&self, name: &str, value: Value) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_storage_bind_info_add_named_argument,
            self.info,
            &name.into(),
            value.handle,
        )
    }

    /// Declare the next column. Optional: without declarations the columns are those the function binds to; with
    /// them, they must match the function's columns in order and type, and listing the table no longer binds it.
    pub fn add_column(&self, name: &str, logical_type: &LogicalType) -> Result<()> {
        check_api_call!(
            ffi::duckdb_v2_storage_bind_info_add_column,
            self.info,
            &name.into(),
            logical_type.handle,
        )
    }
}

/// The INSERT statement being served.
#[derive(Debug)]
pub struct InsertInfo<'a> {
    info: ffi::duckdb_v2_storage_insert_info_handle,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl InsertInfo<'_> {
    /// The schema of the target table, as [`list_schemas`](StorageExtensionCallbacks::list_schemas) reported it.
    pub fn schema(&self) -> Result<&str> {
        borrowed_str(check_api_call!(
            ffi::duckdb_v2_storage_insert_info_get_schema_name,
            self.info,
            RET
        )?)
    }

    /// The target table, as [`list_tables`](StorageExtensionCallbacks::list_tables) reported it.
    pub fn table(&self) -> Result<&str> {
        borrowed_str(check_api_call!(
            ffi::duckdb_v2_storage_insert_info_get_table_name,
            self.info,
            RET
        )?)
    }

    /// Table columns in the order chunks arrive.
    pub fn columns(&self) -> Result<Vec<(String, LogicalType)>> {
        let count = check_api_call!(ffi::duckdb_v2_storage_insert_info_get_column_count, self.info, RET)?;
        let mut columns = Vec::with_capacity(count as usize);
        for index in 0..count {
            let name = check_api_call!(
                ffi::duckdb_v2_storage_insert_info_get_column_name,
                self.info,
                index,
                RET
            )?;
            let name = borrowed_str(name)?.to_owned();
            let handle = check_api_call!(
                ffi::duckdb_v2_storage_insert_info_get_column_type,
                self.info,
                index,
                RET
            )?;
            columns.push((name, LogicalType { handle }));
        }
        Ok(columns)
    }
}

/// One INSERT statement's rows. Dropped without `finish` when the statement fails.
///
/// Chunks arrive from one thread at a time, but not always the same one.
pub trait InsertSink: Send + 'static {
    /// Receive the next rows: one vector per table column, in the order of [`InsertInfo::columns`] and with their
    /// types. Columns the statement did not name carry their default. An error fails the statement.
    fn append(&mut self, context: &Context, chunk: &DataChunkRef<'_>) -> Result<()>;

    /// Complete the statement after the last chunk, e.g. commit the remote transaction. An error fails the statement.
    fn finish(self: Box<Self>, context: &Context) -> Result<()>;
}

/// The DELETE statement being served.
#[derive(Debug)]
pub struct DeleteInfo<'a> {
    info: ffi::duckdb_v2_storage_delete_info_handle,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl DeleteInfo<'_> {
    /// The schema of the target table, as [`list_schemas`](StorageExtensionCallbacks::list_schemas) reported it.
    pub fn schema(&self) -> Result<&str> {
        borrowed_str(check_api_call!(
            ffi::duckdb_v2_storage_delete_info_get_schema_name,
            self.info,
            RET
        )?)
    }

    /// The target table, as [`list_tables`](StorageExtensionCallbacks::list_tables) reported it.
    pub fn table(&self) -> Result<&str> {
        borrowed_str(check_api_call!(
            ffi::duckdb_v2_storage_delete_info_get_table_name,
            self.info,
            RET
        )?)
    }

    /// Portable SQL predicate over the table's columns; empty means all rows.
    ///
    /// Conditions are fully parenthesized comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`), `IS [NOT] NULL` and `IN`
    /// lists combined with `AND`, `OR` and `NOT`. Columns are double-quoted names; literals are `NULL`, `TRUE`, `FALSE`,
    /// integers, decimals and single-quoted strings, e.g. `(("id" = 7) AND ("note" IS NOT NULL))`.
    pub fn predicate(&self) -> Result<&str> {
        borrowed_str(check_api_call!(
            ffi::duckdb_v2_storage_delete_info_get_predicate,
            self.info,
            RET
        )?)
    }
}

/// A malformed string is an error, never empty: an empty DELETE predicate means every row.
fn borrowed_str<'a>(raw: ffi::duckdb_v2_str) -> Result<&'a str> {
    DuckDBStr::from_raw(raw)
        .as_str()
        .ok_or_else(|| Error::api_error("storage extension received a null string".to_owned()))
}

fn read_only(statement: &str) -> Error {
    Error {
        code: DuckDBError::QueryNotImplemented,
        message: format!("{statement} is not supported: this storage extension is read-only"),
    }
}

/// The callbacks behind a storage type.
///
/// Callbacks may run on several connections at once. `context` is the context of the statement that needed the
/// answer; it can read settings but must not run queries on this database.
pub trait StorageExtensionCallbacks: Send + Sync + 'static {
    /// Per-database state, created by [`Self::attach`] and dropped on DETACH.
    type Catalog: Send + Sync + 'static;

    /// Serve an ATTACH: validate the path and options, and return the database's state. An error fails the ATTACH.
    fn attach(&self, context: &Context, info: &AttachInfo<'_>) -> Result<Self::Catalog>;

    /// Report the schemas of an attached database.
    fn list_schemas(&self, context: &Context, catalog: &Self::Catalog, names: &NameList<'_>) -> Result<()>;

    /// Report the tables of one schema.
    fn list_tables(&self, context: &Context, catalog: &Self::Catalog, schema: &str, names: &NameList<'_>)
    -> Result<()>;

    /// Name the table function that reads `schema.table`, or return without naming one to make it unknown.
    fn bind_table(
        &self,
        context: &Context,
        catalog: &Self::Catalog,
        schema: &str,
        table: &str,
        bind: &TableBind<'_>,
    ) -> Result<()>;

    /// Whether the write callbacks are registered. A catalog of a type that leaves this `false` is read-only.
    const WRITABLE: bool = false;

    /// Start serving one INSERT into `info`'s table, before any row arrives. An error fails the statement.
    fn insert(&self, context: &Context, catalog: &Self::Catalog, info: &InsertInfo<'_>) -> Result<Box<dyn InsertSink>> {
        let _ = (context, catalog, info);
        Err(read_only("INSERT"))
    }

    /// Delete the rows of `info`'s table that match its predicate.
    ///
    /// Returns the number of rows deleted.
    fn delete(&self, context: &Context, catalog: &Self::Catalog, info: &DeleteInfo<'_>) -> Result<u64> {
        let _ = (context, catalog, info);
        Err(read_only("DELETE"))
    }
}

unsafe fn implementation<'a, T: StorageExtensionCallbacks>(user_data: *mut std::ffi::c_void) -> Result<&'a T> {
    unsafe { get_opaque_data_ref::<T>(user_data) }
        .ok_or_else(|| crate::error::Error::api_error("storage extension user data is missing".to_owned()))
}

unsafe fn catalog<'a, T: StorageExtensionCallbacks>(catalog_data: *mut std::ffi::c_void) -> Result<&'a T::Catalog> {
    unsafe { get_opaque_data_ref::<T::Catalog>(catalog_data) }
        .ok_or_else(|| crate::error::Error::api_error("storage extension catalog data is missing".to_owned()))
}

unsafe extern "C" fn attach_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_attach_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_attach_info_get_user_data, info, RET)?;
            let implementation = unsafe { implementation::<T>(user_data) }?;
            let attach = AttachInfo {
                info,
                _marker: std::marker::PhantomData,
            };
            let state = implementation.attach(&unsafe { Context::from_raw(context) }, &attach)?;
            check_api_call!(
                ffi::duckdb_v2_storage_attach_info_set_catalog_data,
                info,
                &mut into_opaque(state)
            )
        },
        err,
    );
}

unsafe extern "C" fn list_schemas_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_list_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_list_info_get_user_data, info, RET)?;
            let catalog_data = check_api_call!(ffi::duckdb_v2_storage_list_info_get_catalog_data, info, RET)?;
            let names = NameList {
                info,
                _marker: std::marker::PhantomData,
            };
            unsafe { implementation::<T>(user_data) }?.list_schemas(
                &unsafe { Context::from_raw(context) },
                unsafe { catalog::<T>(catalog_data) }?,
                &names,
            )
        },
        err,
    );
}

unsafe extern "C" fn list_tables_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_list_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_list_info_get_user_data, info, RET)?;
            let catalog_data = check_api_call!(ffi::duckdb_v2_storage_list_info_get_catalog_data, info, RET)?;
            let schema = check_api_call!(ffi::duckdb_v2_storage_list_info_get_schema_name, info, RET)?;
            let schema = DuckDBStr::from_raw(schema).as_str().unwrap_or_default();
            let names = NameList {
                info,
                _marker: std::marker::PhantomData,
            };
            unsafe { implementation::<T>(user_data) }?.list_tables(
                &unsafe { Context::from_raw(context) },
                unsafe { catalog::<T>(catalog_data) }?,
                schema,
                &names,
            )
        },
        err,
    );
}

unsafe extern "C" fn bind_table_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_bind_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_bind_info_get_user_data, info, RET)?;
            let catalog_data = check_api_call!(ffi::duckdb_v2_storage_bind_info_get_catalog_data, info, RET)?;
            let schema = check_api_call!(ffi::duckdb_v2_storage_bind_info_get_schema_name, info, RET)?;
            let table = check_api_call!(ffi::duckdb_v2_storage_bind_info_get_table_name, info, RET)?;
            let bind = TableBind {
                info,
                _marker: std::marker::PhantomData,
            };
            unsafe { implementation::<T>(user_data) }?.bind_table(
                &unsafe { Context::from_raw(context) },
                unsafe { catalog::<T>(catalog_data) }?,
                DuckDBStr::from_raw(schema).as_str().unwrap_or_default(),
                DuckDBStr::from_raw(table).as_str().unwrap_or_default(),
                &bind,
            )
        },
        err,
    );
}

/// The state of one INSERT statement; `finish` takes the sink, so the engine's destroy drops it only after a failure.
type InsertState = Option<Box<dyn InsertSink>>;

/// Destroys an [`InsertState`]. Dropping an unfinished sink typically rolls back remote work, and the engine calls this
/// through C, where an escaping panic would abort the process.
unsafe extern "C" fn drop_insert_state(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(ptr as *mut InsertState) })
        }));
    }
}

unsafe extern "C" fn insert_begin_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_insert_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_insert_info_get_user_data, info, RET)?;
            let catalog_data = check_api_call!(ffi::duckdb_v2_storage_insert_info_get_catalog_data, info, RET)?;
            let insert = InsertInfo {
                info,
                _marker: std::marker::PhantomData,
            };
            let sink = unsafe { implementation::<T>(user_data) }?.insert(
                &unsafe { Context::from_raw(context) },
                unsafe { catalog::<T>(catalog_data) }?,
                &insert,
            )?;
            let state: InsertState = Some(sink);
            let mut opaque = ffi::duckdb_v2_opaque {
                ptr: Box::into_raw(Box::new(state)) as *mut std::ffi::c_void,
                equals: None,
                destroy: Some(drop_insert_state),
            };
            let result = check_api_call!(ffi::duckdb_v2_storage_insert_info_set_state, info, &mut opaque);
            if result.is_err() {
                unsafe { drop_insert_state(opaque.ptr) };
            }
            result
        },
        err,
    );
}

/// The sink set by [`insert_begin_callback`].
///
/// # Safety
///
/// `info` must be the handle of an insert callback; the engine invokes them one at a time per statement, so the
/// returned borrow is exclusive.
unsafe fn insert_state<'a>(info: ffi::duckdb_v2_storage_insert_info_handle) -> Result<&'a mut InsertState> {
    let state = check_api_call!(ffi::duckdb_v2_storage_insert_info_get_state, info, RET)?;
    unsafe { get_opaque_data_ref_mut::<InsertState>(state) }
        .ok_or_else(|| Error::api_error("storage extension insert state is missing".to_owned()))
}

unsafe extern "C" fn insert_append_callback(
    info: ffi::duckdb_v2_storage_insert_info_handle,
    chunk: ffi::duckdb_v2_data_chunk_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let sink = unsafe { insert_state(info) }?
                .as_mut()
                .ok_or_else(|| Error::api_error("storage extension insert was already finished".to_owned()))?;
            let mut chunk = DataChunkRef::new(chunk, false)?;
            // The sink only gets a shared borrow, and vectors of kind `Other` (e.g. SEQUENCE) are unreadable until
            // flattened.
            for index in 0..chunk.col_count() {
                let [mut vector] = chunk.get_vector_array_mut([index])?;
                if vector.storage_kind() == StorageKind::Other {
                    vector.flatten()?;
                }
            }
            sink.append(&unsafe { Context::from_raw(context) }, &chunk)
        },
        err,
    );
}

unsafe extern "C" fn insert_finish_callback(
    info: ffi::duckdb_v2_storage_insert_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let sink = unsafe { insert_state(info) }?
                .take()
                .ok_or_else(|| Error::api_error("storage extension insert was already finished".to_owned()))?;
            sink.finish(&unsafe { Context::from_raw(context) })
        },
        err,
    );
}

unsafe extern "C" fn delete_callback<T: StorageExtensionCallbacks>(
    info: ffi::duckdb_v2_storage_delete_info_handle,
    context: ffi::duckdb_v2_context_handle,
    err: *mut ffi::duckdb_v2_error_info_handle,
) {
    handle_unwind(
        || {
            let user_data = check_api_call!(ffi::duckdb_v2_storage_delete_info_get_user_data, info, RET)?;
            let catalog_data = check_api_call!(ffi::duckdb_v2_storage_delete_info_get_catalog_data, info, RET)?;
            let delete = DeleteInfo {
                info,
                _marker: std::marker::PhantomData,
            };
            let count = unsafe { implementation::<T>(user_data) }?.delete(
                &unsafe { Context::from_raw(context) },
                unsafe { catalog::<T>(catalog_data) }?,
                &delete,
            )?;
            if count > i64::MAX as u64 {
                return Err(Error::invalid_input(format!(
                    "storage extension reported {count} deleted rows, more than a row count can hold"
                )));
            }
            check_api_call!(ffi::duckdb_v2_storage_delete_info_set_row_count, info, count)
        },
        err,
    );
}

/// Registers a storage type backed by a [`StorageExtensionCallbacks`] implementation.
///
/// Register before issuing ATTACH statements. The type name is matched case-insensitively and must not be taken.
#[derive(Debug)]
pub struct StorageExtensionBuilder<T> {
    implementation: T,
}

impl<T: StorageExtensionCallbacks> StorageExtensionBuilder<T> {
    /// Create a builder from its callback implementation.
    pub fn new(implementation: T) -> Self {
        Self { implementation }
    }

    /// Register under `type_name` through an instance or a loading extension, consuming the builder.
    #[allow(private_bounds)]
    pub fn register<L: StorageExtensionBuilderLink>(self, link: &L, type_name: &str) -> Result<()> {
        let data = OpaqueHandle::new(self.implementation);
        let handle = link.create_storage_extension_handle()?;

        check_api_call!(
            ffi::duckdb_v2_storage_extension_set_attach,
            handle.raw(),
            Some(attach_callback::<T>)
        )?;
        check_api_call!(
            ffi::duckdb_v2_storage_extension_set_list_schemas,
            handle.raw(),
            Some(list_schemas_callback::<T>)
        )?;
        check_api_call!(
            ffi::duckdb_v2_storage_extension_set_list_tables,
            handle.raw(),
            Some(list_tables_callback::<T>)
        )?;
        check_api_call!(
            ffi::duckdb_v2_storage_extension_set_bind_table,
            handle.raw(),
            Some(bind_table_callback::<T>)
        )?;
        if T::WRITABLE {
            check_api_call!(
                ffi::duckdb_v2_storage_extension_set_insert,
                handle.raw(),
                Some(insert_begin_callback::<T>),
                Some(insert_append_callback),
                Some(insert_finish_callback)
            )?;
            check_api_call!(
                ffi::duckdb_v2_storage_extension_set_delete,
                handle.raw(),
                Some(delete_callback::<T>)
            )?;
        }
        check_api_call!(
            ffi::duckdb_v2_storage_extension_set_user_data,
            handle.raw(),
            &mut data.to_handle()
        )?;

        link.register_storage_extension_handle(handle, type_name)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
