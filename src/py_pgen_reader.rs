//! Python-facing PGEN reader backed by the clean-room `pgen-codec` crate.
//!
//! Replaces `pgenlib.PgenReader` for `genoray.PGEN` and the SVAR1 `from_pgen` path. The API
//! mirrors the pgenlib methods genoray calls (`read_alleles_list`,
//! `read_alleles_and_phasepresent_list`, `read_dosages_list`, a sample subset, `close`), with
//! these differences, all visible only to genoray's own wrappers:
//!
//! * missing allele codes come back as `-1` and missing dosages as `NaN` (pgenlib: `-9`);
//! * the sample subset may be in any order and output follows it (pgenlib: sorted ascending);
//! * decoding runs with the GIL released.
//!
//! `phasepresent` follows the black-box findings (FINDINGS.md Q4): `True` for every
//! non-missing hom call and every phased het, `False` for missing and unphased hets.

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1};
use pgen_codec::PgenError;
use pgen_codec::reader::{DecodedVariant, PgenFile, SampleMap, Want};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// Two requested variants closer than this share one decoder (decoding the variants between
/// them is cheaper than re-priming LD state); farther apart start a fresh decoder.
const MAX_GAP: u32 = 8;

/// pgenlib raises `RuntimeError` for every failure (missing file, bad header, bad index);
/// keep that.
fn to_py(e: PgenError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Output buffers for one read. Row `i` of each is the `i`-th requested variant.
struct Out<'a> {
    /// `(n, 2 * n_out)` allele codes, sample-major, ploid-minor.
    genos: Option<&'a mut [i32]>,
    /// `(n, n_out)`.
    phase: Option<&'a mut [bool]>,
    /// `(n, n_out)`.
    dosage: Option<&'a mut [f32]>,
}

fn write_row(dv: &DecodedVariant, n_out: usize, row: usize, out: &mut Out<'_>) {
    if let Some(g) = out.genos.as_deref_mut() {
        let r = &mut g[row * 2 * n_out..(row + 1) * 2 * n_out];
        r.fill(0);
        for (&c, &a) in dv.hap_cols.iter().zip(&dv.alleles) {
            r[c as usize] = a;
        }
    }
    if let Some(p) = out.phase.as_deref_mut() {
        let r = &mut p[row * n_out..(row + 1) * n_out];
        r.fill(true);
        // Missing calls are emitted as a `-1` pair on the sample's two columns.
        for (&c, &a) in dv.hap_cols.iter().zip(&dv.alleles) {
            if a < 0 {
                r[c as usize / 2] = false;
            }
        }
        for &s in &dv.unphased_hets {
            r[s as usize] = false;
        }
    }
    if let Some(d) = out.dosage.as_deref_mut() {
        d[row * n_out..(row + 1) * n_out].copy_from_slice(&dv.dosage);
    }
}

/// Reads the variants `idxs` (any order, repeats allowed) into `out`.
fn read_list(file: &PgenFile, samples: &SampleMap, idxs: &[u32], mut out: Out<'_>) -> PyResult<()> {
    let n_out = samples.n_out() as usize;
    let want = Want {
        // Hap order of phased hets is only honoured with the phase track, and pgenlib
        // returns the stored order for plain allele reads too.
        phase: out.genos.is_some() || out.phase.is_some(),
        dosage: out.dosage.is_some(),
    };
    let n_vars = file.header().n_variants();
    if let Some(&bad) = idxs.iter().find(|&&v| v >= n_vars) {
        return Err(PyRuntimeError::new_err(format!(
            "variant index too large ({bad}; only {n_vars} in file)"
        )));
    }
    // Rows in ascending variant order; ties keep request order so repeats are adjacent.
    let mut order: Vec<usize> = (0..idxs.len()).collect();
    if !idxs.windows(2).all(|w| w[0] < w[1]) {
        order.sort_by_key(|&i| idxs[i]);
    }
    let mut dv = DecodedVariant::default();
    let mut k = 0;
    while k < order.len() {
        // One run: sorted variants whose consecutive gaps are <= MAX_GAP.
        let lo = idxs[order[k]];
        let mut end = k + 1;
        while end < order.len() && idxs[order[end]] - idxs[order[end - 1]] <= MAX_GAP {
            end += 1;
        }
        let hi = idxs[order[end - 1]] + 1;
        let mut dec = file
            .decoder(lo, hi, samples, want)
            .map_err(to_py)?
            .skip_calls(out.genos.is_none() && out.phase.is_none());
        let mut v = lo;
        while k < end {
            if !dec.next_variant(None, &mut dv).map_err(to_py)? {
                return Err(PyRuntimeError::new_err("PGEN decoder ended early"));
            }
            while k < end && idxs[order[k]] == v {
                write_row(&dv, n_out, order[k], &mut out);
                k += 1;
            }
            v += 1;
        }
    }
    Ok(())
}

#[pyclass(name = "PgenReader", module = "genoray._core")]
pub struct PyPgenReader {
    file: Option<Arc<PgenFile>>,
    n_file_samples: u32,
    samples: Arc<SampleMap>,
}

impl PyPgenReader {
    fn parts(&self) -> PyResult<(Arc<PgenFile>, Arc<SampleMap>)> {
        let f = self
            .file
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("PgenReader is closed"))?;
        Ok((Arc::clone(f), Arc::clone(&self.samples)))
    }
}

#[pymethods]
impl PyPgenReader {
    /// `PgenReader(path, n_samples)`: `n_samples` is the `.psam` row count.
    #[new]
    fn new(path: &str, n_samples: u32) -> PyResult<Self> {
        let file = PgenFile::open(Path::new(path), None, n_samples).map_err(to_py)?;
        if file
            .header()
            .needs_external_allele_counts()
            .map_err(to_py)?
        {
            return Err(PyRuntimeError::new_err(
                "PgenReader: multiallelic variants present, but allele_idx_offsets not provided",
            ));
        }
        Ok(Self {
            file: Some(Arc::new(file)),
            n_file_samples: n_samples,
            samples: Arc::new(SampleMap::identity(n_samples)),
        })
    }

    /// Number of variants in the file.
    fn get_variant_ct(&self) -> PyResult<u32> {
        Ok(self.parts()?.0.header().n_variants())
    }

    /// Number of samples currently selected.
    fn get_sample_ct(&self) -> u32 {
        self.samples.n_out()
    }

    /// Select output samples: `idx[o]` is the file row of output sample `o`, any order.
    /// `None` selects all samples in file order.
    #[pyo3(signature = (idx=None))]
    fn set_samples(&mut self, idx: Option<PyReadonlyArray1<'_, u32>>) -> PyResult<()> {
        self.samples = Arc::new(match idx {
            None => SampleMap::identity(self.n_file_samples),
            Some(a) => SampleMap::new(self.n_file_samples, a.as_slice()?).map_err(to_py)?,
        });
        Ok(())
    }

    /// Alleles for `var_idxs` into `out` `(n, 2 * n_samples)` int32; missing = -1.
    fn read_alleles_list<'py>(
        &self,
        py: Python<'py>,
        var_idxs: PyReadonlyArray1<'py, u32>,
        out: &Bound<'py, PyArray2<i32>>,
    ) -> PyResult<()> {
        let (file, samples) = self.parts()?;
        let mut out = out.try_readwrite()?;
        let idxs = var_idxs.as_slice()?;
        let g = out.as_slice_mut()?;
        check_len(g.len(), idxs.len(), 2 * samples.n_out() as usize)?;
        py.detach(|| {
            read_list(
                &file,
                &samples,
                idxs,
                Out {
                    genos: Some(g),
                    phase: None,
                    dosage: None,
                },
            )
        })
    }

    /// Alleles plus `phasepresent` `(n, n_samples)` bool.
    fn read_alleles_and_phasepresent_list<'py>(
        &self,
        py: Python<'py>,
        var_idxs: PyReadonlyArray1<'py, u32>,
        out: &Bound<'py, PyArray2<i32>>,
        phasepresent: &Bound<'py, PyArray2<bool>>,
    ) -> PyResult<()> {
        let (file, samples) = self.parts()?;
        let (mut out, mut ph) = (out.try_readwrite()?, phasepresent.try_readwrite()?);
        let idxs = var_idxs.as_slice()?;
        let (g, p) = (out.as_slice_mut()?, ph.as_slice_mut()?);
        let n_out = samples.n_out() as usize;
        check_len(g.len(), idxs.len(), 2 * n_out)?;
        check_len(p.len(), idxs.len(), n_out)?;
        py.detach(|| {
            read_list(
                &file,
                &samples,
                idxs,
                Out {
                    genos: Some(g),
                    phase: Some(p),
                    dosage: None,
                },
            )
        })
    }

    /// Dosages `(n, n_samples)` float32; missing = NaN. Falls back to the hard-call ALT1
    /// count where the file stores no dosage.
    fn read_dosages_list<'py>(
        &self,
        py: Python<'py>,
        var_idxs: PyReadonlyArray1<'py, u32>,
        out: &Bound<'py, PyArray2<f32>>,
    ) -> PyResult<()> {
        let (file, samples) = self.parts()?;
        let mut out = out.try_readwrite()?;
        let idxs = var_idxs.as_slice()?;
        let d = out.as_slice_mut()?;
        check_len(d.len(), idxs.len(), samples.n_out() as usize)?;
        py.detach(|| {
            read_list(
                &file,
                &samples,
                idxs,
                Out {
                    genos: None,
                    phase: None,
                    dosage: Some(d),
                },
            )
        })
    }

    /// One pass for any combination of outputs: `genos` `(n, 2 * n_samples)` int32,
    /// `phasepresent` `(n, n_samples)` bool, `dosages` `(n, n_samples)` float32. Each may be
    /// `None`; they are all filled from a single decode of the file.
    #[pyo3(signature = (var_idxs, genos=None, phasepresent=None, dosages=None))]
    fn read_list<'py>(
        &self,
        py: Python<'py>,
        var_idxs: PyReadonlyArray1<'py, u32>,
        genos: Option<&Bound<'py, PyArray2<i32>>>,
        phasepresent: Option<&Bound<'py, PyArray2<bool>>>,
        dosages: Option<&Bound<'py, PyArray2<f32>>>,
    ) -> PyResult<()> {
        let (file, samples) = self.parts()?;
        let n_out = samples.n_out() as usize;
        let idxs = var_idxs.as_slice()?;
        let mut g = genos.map(|a| a.try_readwrite()).transpose()?;
        let mut p = phasepresent.map(|a| a.try_readwrite()).transpose()?;
        let mut d = dosages.map(|a| a.try_readwrite()).transpose()?;
        let g = g.as_mut().map(|a| a.as_slice_mut()).transpose()?;
        let p = p.as_mut().map(|a| a.as_slice_mut()).transpose()?;
        let d = d.as_mut().map(|a| a.as_slice_mut()).transpose()?;
        if let Some(g) = &g {
            check_len(g.len(), idxs.len(), 2 * n_out)?;
        }
        if let Some(p) = &p {
            check_len(p.len(), idxs.len(), n_out)?;
        }
        if let Some(d) = &d {
            check_len(d.len(), idxs.len(), n_out)?;
        }
        py.detach(|| {
            read_list(
                &file,
                &samples,
                idxs,
                Out {
                    genos: g,
                    phase: p,
                    dosage: d,
                },
            )
        })
    }

    /// Release the file mapping. Further reads raise.
    fn close(&mut self) {
        self.file = None;
    }
}

fn check_len(got: usize, n: usize, width: usize) -> PyResult<()> {
    if got != n * width {
        return Err(PyRuntimeError::new_err(format!(
            "output buffer has {got} elements, expected {n} x {width}"
        )));
    }
    Ok(())
}
