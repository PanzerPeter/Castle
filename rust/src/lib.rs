//! castle._core: move generation, feature encoding and the MCTS tree in Rust.
//!
//! Python drives the search loop: `gather` collects pending leaves of many trees
//! into one batch of features, the network evaluates it on the GPU, and `apply`
//! expands the leaves and backs the values up.

mod encode;
mod tree;

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use encode::{Encoded, N_GLOB, N_SQ, uci};
use tree::{Config, Pending};

fn config_from(kw: &Bound<'_, PyDict>) -> PyResult<Config> {
    fn get<'py, T: FromPyObjectOwned<'py>>(kw: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
        kw.get_item(k)?
            .ok_or_else(|| PyKeyError::new_err(format!("missing search option {k}")))?
            .extract()
            .map_err(Into::into)
    }
    Ok(Config {
        cpuct_init: get(kw, "cpuct_init")?,
        cpuct_base: get(kw, "cpuct_base")?,
        cpuct_factor: get(kw, "cpuct_factor")?,
        fpu_reduction: get(kw, "fpu_reduction")?,
        policy_temp: get(kw, "policy_temp")?,
        virtual_loss: get(kw, "virtual_loss")?,
        leaves_per_step: get(kw, "leaves_per_step")?,
        mlh_slope: get(kw, "mlh_slope")?,
        mlh_cap: get(kw, "mlh_cap")?,
        mlh_threshold: get(kw, "mlh_threshold")?,
    })
}

type Features<'py> = (
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<i64>>,
);

fn features<'py>(py: Python<'py>, enc: &Encoded) -> PyResult<Features<'py>> {
    let sq: Vec<u8> = enc.features.sq.iter().flatten().copied().collect();
    Ok((
        PyArray1::from_vec(py, sq).reshape([64, N_SQ])?,
        PyArray1::from_slice(py, &enc.features.glob),
        PyArray1::from_iter(py, enc.idx.iter().map(|&i| i64::from(i))),
    ))
}

type EncodedPy<'py> = (
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray1<u8>>,
    Vec<String>,
    Bound<'py, PyArray1<i64>>,
);

/// Features of a position given as a FEN plus the moves played from it (for repetitions):
/// (sq (64, 16) uint8, glob (29,) uint8, legal moves as UCI, policy indices int64).
#[pyfunction(name = "encode")]
fn encode_fen<'py>(py: Python<'py>, fen: &str, moves: Vec<String>) -> PyResult<EncodedPy<'py>> {
    let (pos, history) = tree::parse_position(fen, &moves).map_err(PyValueError::new_err)?;
    let enc = tree::encode_with_history(&pos, &history);
    let (sq, glob, idx) = features(py, &enc)?;
    Ok((sq, glob, enc.moves.iter().map(uci).collect(), idx))
}

#[pyclass(module = "castle._core")]
struct Tree {
    inner: tree::Tree,
}

#[pymethods]
impl Tree {
    #[new]
    #[pyo3(signature = (fen, moves, **config))]
    fn new(fen: &str, moves: Vec<String>, config: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kw = config.ok_or_else(|| PyKeyError::new_err("search options are required"))?;
        let (pos, history) = tree::parse_position(fen, &moves).map_err(PyValueError::new_err)?;
        Ok(Tree {
            inner: tree::Tree::new(pos, history, config_from(kw)?),
        })
    }

    #[pyo3(signature = (**config))]
    fn set_config(&mut self, config: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let kw = config.ok_or_else(|| PyKeyError::new_err("search options are required"))?;
        if !self.inner.pending.is_empty() {
            // Pending paths carry virtual loss sized by the old config.
            return Err(PyValueError::new_err(
                "cannot change options while leaves are pending",
            ));
        }
        self.inner.cfg = config_from(kw)?;
        Ok(())
    }

    /// Visits of the root node.
    #[getter]
    fn n(&self) -> u32 {
        self.inner.n()
    }

    /// Game-theoretic value of the root for the side to move, or None.
    #[getter]
    fn terminal(&self) -> Option<f64> {
        self.inner.terminal()
    }

    #[getter]
    fn expanded(&self) -> bool {
        self.inner.expanded()
    }

    #[getter]
    fn root_prepared(&self) -> bool {
        self.inner.root_prepared
    }

    #[setter]
    fn set_root_prepared(&mut self, v: bool) {
        self.inner.root_prepared = v;
    }

    /// Root moves as UCI, in the order of `idx` and `edges`.
    fn moves(&self) -> Vec<String> {
        self.inner.moves()
    }

    fn idx<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_iter(py, self.inner.idx().into_iter().map(i64::from))
    }

    /// Root edge visits and value sums (from the root mover's perspective).
    fn edges<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let (n, w) = self.inner.edges();
        (PyArray1::from_vec(py, n), PyArray1::from_vec(py, w))
    }

    fn root_wdl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.root_wdl())
    }

    fn root_features<'py>(&self, py: Python<'py>) -> PyResult<Features<'py>> {
        features(py, &self.inner.root_features())
    }

    fn mix_root_prior(&mut self, mix: PyReadonlyArray1<'_, f64>, eps: f64) -> PyResult<()> {
        let mix = mix.as_slice()?;
        if mix.len() != self.inner.moves().len() {
            return Err(PyValueError::new_err(
                "prior mix must have one entry per root move",
            ));
        }
        self.inner.mix_root_prior(mix, eps);
        Ok(())
    }

    fn principal_variation(&self, max_len: usize) -> Vec<String> {
        self.inner.principal_variation(max_len)
    }

    fn advance(&mut self, uci: &str) -> PyResult<()> {
        self.inner.advance(uci).map_err(PyValueError::new_err)
    }
}

type Batch<'py> = (
    Bound<'py, PyArray3<u8>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray2<i16>>,
    Bound<'py, PyArray1<u64>>,
);

/// Gathers each tree's leaves (its own `leaves_per_step`) into one batch:
/// sq (B, 64, 16), glob (B, 29), legal policy indices (B, L) padded with -1, cache keys (B,).
#[pyfunction]
fn gather<'py>(py: Python<'py>, trees: Vec<Bound<'py, Tree>>) -> PyResult<Batch<'py>> {
    // try_borrow_mut: a tree listed twice is a Python error, not a panic.
    let mut guards = trees
        .iter()
        .map(|t| t.try_borrow_mut())
        .collect::<Result<Vec<PyRefMut<'py, Tree>>, _>>()?;
    for t in guards.iter_mut() {
        let lps = t.inner.cfg.leaves_per_step;
        t.inner.gather(lps);
    }
    let pend: Vec<&Pending> = guards.iter().flat_map(|t| t.inner.pending.iter()).collect();
    let b = pend.len();
    let width = pend.iter().map(|p| p.enc.idx.len()).max().unwrap_or(0);
    let mut sq = Vec::with_capacity(b * 64 * N_SQ);
    let mut glob = Vec::with_capacity(b * N_GLOB);
    let mut legal = vec![-1i16; b * width];
    let mut keys = Vec::with_capacity(b);
    for (i, p) in pend.iter().enumerate() {
        sq.extend(p.enc.features.sq.iter().flatten());
        glob.extend_from_slice(&p.enc.features.glob);
        for (j, &ix) in p.enc.idx.iter().enumerate() {
            legal[i * width + j] = ix as i16;
        }
        keys.push(p.key);
    }
    Ok((
        PyArray1::from_vec(py, sq).reshape([b, 64, N_SQ])?,
        PyArray1::from_vec(py, glob).reshape([b, N_GLOB])?,
        PyArray1::from_vec(py, legal).reshape([b, width])?,
        PyArray1::from_vec(py, keys),
    ))
}

/// Expands the leaves from the last `gather` over the same trees, in the same order:
/// logits (B, L) over each leaf's legal moves, wdl (B, 3) probabilities, ml (B,) plies.
#[pyfunction]
fn apply(
    trees: Vec<Bound<'_, Tree>>,
    logits: PyReadonlyArray2<'_, f32>,
    wdl: PyReadonlyArray2<'_, f32>,
    ml: PyReadonlyArray1<'_, f32>,
) -> PyResult<()> {
    let (logits, wdl, ml) = (logits.as_array(), wdl.as_array(), ml.as_array());
    let mut guards = trees
        .iter()
        .map(|t| t.try_borrow_mut())
        .collect::<Result<Vec<PyRefMut<'_, Tree>>, _>>()?;
    let total: usize = guards.iter().map(|t| t.inner.pending.len()).sum();
    if logits.nrows() != total || wdl.nrows() != total || ml.len() != total {
        return Err(PyValueError::new_err(format!(
            "expected {total} rows of network output"
        )));
    }
    let mut row = 0;
    for t in guards.iter_mut() {
        let pending = std::mem::take(&mut t.inner.pending);
        for p in pending {
            let lg = logits.row(row);
            let lg = lg
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("logits must be C-contiguous"))?;
            t.inner.apply(
                p,
                lg,
                [wdl[[row, 0]], wdl[[row, 1]], wdl[[row, 2]]],
                ml[row],
            );
            row += 1;
        }
    }
    Ok(())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tree>()?;
    m.add_function(wrap_pyfunction!(encode_fen, m)?)?;
    m.add_function(wrap_pyfunction!(gather, m)?)?;
    m.add_function(wrap_pyfunction!(apply, m)?)?;
    Ok(())
}
