//! `BamlStream` — PyO3 type for `baml.llm.Stream`.
//!
//! Holds only a `Py<BamlPyHandle>` whose `HANDLE_TABLE` row is a
//! `CffiHandleTableEntry::Adt(BexExternalAdt::Stream(handle))`. The
//! `next` / `final` methods drive `bex.call_function` directly with a
//! single-entry `BexArgs` keyed `"self"`, then decode the result through
//! the existing Python `decode_call_result` so callers see the typed
//! Python value, not bytes. See plan 21b §"Phase 2".

use std::collections::HashMap;

use bex_project::{BexArgs, BexExternalAdt, BexExternalValue};
use bridge_ctypes::{
    CffiHandleTableEntry, CffiHandleTableOptions, HANDLE_TABLE,
    baml_core::cffi::BamlHandleType, external_to_baml_value,
};
use prost::Message;
use pyo3::{
    Bound, Py, PyAny, PyErr, PyResult, Python,
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::{PyModule, pyclass, pymethods},
    types::{PyAnyMethods, PyModuleMethods, PyType},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::{
    errors::{BamlInvalidArgumentError, bridge_error_to_py, runtime_error_to_py},
    py_handle::BamlPyHandle,
};

const STREAM_NEXT_FN: &str = "baml.llm.Stream.next";
const STREAM_FINAL_FN: &str = "baml.llm.Stream.final";

#[gen_stub_pyclass]
#[pyclass]
pub struct BamlStream {
    pub(crate) handle: Py<BamlPyHandle>,
}

#[gen_stub_pymethods]
#[pymethods]
impl BamlStream {
    fn next(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.invoke_sync(py, STREAM_NEXT_FN)
    }

    fn next_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.invoke_async(py, STREAM_NEXT_FN)
    }

    #[pyo3(name = "final")]
    fn final_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.invoke_sync(py, STREAM_FINAL_FN)
    }

    fn final_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.invoke_async(py, STREAM_FINAL_FN)
    }

    /// Internal: build a `BamlStream` from a `BamlPyHandle`. Used by
    /// `_decode_handle`. Validates the handle type tag matches `ADT_STREAM`.
    #[classmethod]
    fn _from_pyhandle(
        _cls: &Bound<'_, PyType>,
        pyhandle: Py<BamlPyHandle>,
    ) -> PyResult<Self> {
        Python::attach(|py| {
            let pyh = pyhandle.borrow(py);
            let expected = BamlHandleType::AdtStream as u64;
            if pyh.handle_type != expected {
                return Err(PyTypeError::new_err(format!(
                    "BamlPyHandle.handle_type is {}, expected {} for BamlStream",
                    pyh.handle_type, expected,
                )));
            }
            drop(pyh);
            Ok(Self { handle: pyhandle })
        })
    }

    /// Internal: expose the inner `BamlPyHandle` for inbound encode.
    fn _to_pyhandle(&self, py: Python<'_>) -> Py<BamlPyHandle> {
        self.handle.clone_ref(py)
    }

    /// Pydantic v2 hook so user models can declare `BamlStream`-typed fields.
    #[classmethod]
    fn __get_pydantic_core_schema__<'py>(
        cls: &Bound<'py, PyType>,
        _source_type: &Bound<'py, PyAny>,
        _handler: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let core_schema = cls.py().import("pydantic_core")?.getattr("core_schema")?;
        core_schema.call_method1("is_instance_schema", (cls.clone().into_any(),))
    }

    /// Subscript hook: `BamlStream[T, S]` is a no-op at runtime — the
    /// type parameters are erased on the Python side. Codegen still
    /// emits `Stream[X, Y]` annotations (21b §"Out of scope": type-
    /// parameter erasure UX), so this prevents `TypeError: 'type' object
    /// is not subscriptable` when generated `__init__.py` modules
    /// evaluate those annotations at import time.
    #[classmethod]
    fn __class_getitem__<'py>(
        cls: &Bound<'py, PyType>,
        _params: &Bound<'py, PyAny>,
    ) -> Py<PyType> {
        cls.clone().unbind()
    }
}

impl BamlStream {
    /// Build a `BexArgs` map with a single `"self"` entry pointing at the
    /// wrapped Stream handle on the engine heap. The underlying
    /// `bex_external_types::Handle` is `Arc`-shared, so cloning here keeps
    /// the GC root alive across the call without removing the Python-
    /// visible `HANDLE_TABLE` entry.
    fn build_self_args(&self, py: Python<'_>) -> PyResult<BexArgs> {
        let pyh = self.handle.borrow(py);
        let entry = HANDLE_TABLE.resolve(pyh.handle_key).ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "BamlStream handle key {} no longer in HANDLE_TABLE",
                pyh.handle_key
            ))
        })?;
        let value = match &*entry {
            CffiHandleTableEntry::Adt(BexExternalAdt::Stream(h)) => {
                BexExternalValue::Adt(BexExternalAdt::Stream(h.clone()))
            }
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "BamlStream handle no longer points to a Stream value: {:?}",
                    other.handle_type()
                )));
            }
        };
        let mut map: HashMap<String, BexExternalValue> = HashMap::new();
        map.insert("self".to_string(), value);
        Ok(BexArgs(map))
    }

    fn invoke_sync(&self, py: Python<'_>, fqn: &str) -> PyResult<Py<PyAny>> {
        let bex_args = self.build_self_args(py)?;
        let bex = bridge_cffi::engine::get_runtime().map_err(bridge_error_to_py)?;
        let rt = bridge_cffi::engine::get_tokio_runtime().map_err(bridge_error_to_py)?;

        let call_id = bex_project::CallId::next();
        let call_ctx = bex_project::FunctionCallContextBuilder::new(call_id).build();
        let fqn_owned = fqn.to_string();

        let result = py
            .detach(|| rt.block_on(bex.call_function(&fqn_owned, bex_args, call_ctx)))
            .map_err(runtime_error_to_py)?;

        let bytes = encode_result(&result)?;
        decode_via_proto(py, &bytes)
    }

    fn invoke_async<'py>(&self, py: Python<'py>, fqn: &str) -> PyResult<Bound<'py, PyAny>> {
        let bex_args = self.build_self_args(py)?;
        let bex = bridge_cffi::engine::get_runtime().map_err(bridge_error_to_py)?;

        let call_id = bex_project::CallId::next();
        let call_ctx = bex_project::FunctionCallContextBuilder::new(call_id).build();
        let fqn_owned = fqn.to_string();

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = bex
                .call_function(&fqn_owned, bex_args, call_ctx)
                .await
                .map_err(runtime_error_to_py)?;
            let bytes = encode_result(&result)?;
            Python::attach(|py| decode_via_proto(py, &bytes))
        })
    }
}

fn encode_result(result: &BexExternalValue) -> PyResult<Vec<u8>> {
    let baml_value = external_to_baml_value(result, &CffiHandleTableOptions::for_in_process())
        .map_err(|e| {
            PyErr::new::<BamlInvalidArgumentError, _>(format!(
                "Failed to encode BamlStream result: {e}"
            ))
        })?;
    Ok(baml_value.encode_to_vec())
}

fn decode_via_proto(py: Python<'_>, bytes: &[u8]) -> PyResult<Py<PyAny>> {
    let proto = py.import("baml_core.proto")?;
    let decoded = proto.call_method1("decode_call_result", (bytes,))?;
    Ok(decoded.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BamlStream>()?;
    Ok(())
}
