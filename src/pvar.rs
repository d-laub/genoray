//! Streaming `.pvar` / `.pvar.zst` variant-metadata reader for the PGEN record
//! source. PGEN stores genotypes only; POS/REF/ALT live in the sibling `.pvar`.
//!
//! Written against the PLINK2 `.pvar` text format (a VCF-like TSV). Contains no
//! plink-ng code.
//!
//! `.bim` is intentionally unsupported: it only accompanies a PLINK1 `.bed`,
//! which SVAR2 does not read.

use crate::error::ConversionError;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Seek, SeekFrom};
use std::sync::Arc;

/// One `.pvar` row, reduced to what the conversion spine needs.
pub struct PvarRecord {
    /// 0-based start position (`.pvar` POS is 1-based on disk).
    pub pos: u32,
    pub reference: Vec<u8>,
    /// ALT alleles, comma-split. ALT1 is `alts[0]`. Empty when the `.pvar` ALT
    /// field is the bare `.` sentinel -- plink2's spelling of "no alternate
    /// allele" for a monomorphic site (all samples are REF).
    pub alts: Vec<Vec<u8>>,
}

pub struct PvarReader {
    lines: Box<dyn BufRead + Send>,
    path: String,
    pos_col: usize,
    ref_col: usize,
    alt_col: usize,
    /// Global variant index of the next row to be returned. Used for error
    /// messages and exposed via `current_vidx` for callers that need the
    /// absolute `.pvar` row index of the record about to be returned.
    vidx: usize,
    buf: String,
    /// Bytes consumed from the (decompressed) stream so far, header included.
    consumed: u64,
    /// Data rows read and discarded to reach the first requested row.
    rows_skipped: usize,
}

// Manual impl: `lines` is `Box<dyn BufRead + Send>`, which has no `Debug` impl,
// so `#[derive(Debug)]` isn't available. `Result::unwrap_err` (used in tests)
// requires the `Ok` type to be `Debug`.
impl std::fmt::Debug for PvarReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PvarReader")
            .field("path", &self.path)
            .field("pos_col", &self.pos_col)
            .field("ref_col", &self.ref_col)
            .field("alt_col", &self.alt_col)
            .field("vidx", &self.vidx)
            .finish_non_exhaustive()
    }
}

impl PvarReader {
    /// Open `path` (`.pvar` or `.pvar.zst`), consume the header, and skip forward
    /// to variant index `var_start` (0-based, counting data rows only).
    pub fn open(path: &str, var_start: usize) -> Result<Self, ConversionError> {
        if !std::path::Path::new(path).exists() {
            return Err(ConversionError::MissingFile {
                path: path.to_string(),
            });
        }
        let file = File::open(path).map_err(|e| ConversionError::Io {
            context: format!("opening pvar {path}"),
            source: e,
        })?;
        let lines: Box<dyn BufRead + Send> = if path.ends_with(".zst") {
            let dec = zstd::stream::read::Decoder::new(file).map_err(|e| ConversionError::Io {
                context: format!("opening zstd stream for {path}"),
                source: e,
            })?;
            Box::new(BufReader::new(dec))
        } else {
            Box::new(BufReader::new(file))
        };

        let mut me = Self {
            lines,
            path: path.to_string(),
            pos_col: 0,
            ref_col: 0,
            alt_col: 0,
            vidx: 0,
            buf: String::new(),
            consumed: 0,
            rows_skipped: 0,
        };

        // Header: skip `##` meta lines, then require the `#CHROM ...` column line.
        // plink2 --make-pgen always writes one; a headerless .pvar is rejected
        // rather than guessed at.
        loop {
            me.buf.clear();
            let n = me.read_line()?;
            if n == 0 {
                return Err(ConversionError::Input(format!(
                    "{path}: reached EOF without a '#CHROM' header line"
                )));
            }
            if me.buf.starts_with("##") {
                continue;
            }
            if !me.buf.starts_with("#CHROM") {
                return Err(ConversionError::Input(format!(
                    "{path}: expected a '#CHROM' header line, found '{}'. \
                     Headerless .pvar files are not supported.",
                    me.buf.trim_end()
                )));
            }
            let cols: Vec<&str> = me.buf.trim_end().split('\t').collect();
            let find = |name: &str| -> Result<usize, ConversionError> {
                cols.iter().position(|c| *c == name).ok_or_else(|| {
                    ConversionError::Input(format!("{path}: header is missing a '{name}' column"))
                })
            };
            me.pos_col = find("POS")?;
            me.ref_col = find("REF")?;
            me.alt_col = find("ALT")?;
            break;
        }

        for _ in 0..var_start {
            me.buf.clear();
            if me.read_line()? == 0 {
                return Err(ConversionError::Input(format!(
                    "{path}: ran out of variants while skipping to index {var_start}"
                )));
            }
            me.vidx += 1;
            me.rows_skipped += 1;
        }
        Ok(me)
    }

    /// Data rows this reader read and discarded to reach its first row (0 for readers
    /// made by [`PvarContig::reader_at`]).
    pub fn rows_skipped(&self) -> usize {
        self.rows_skipped
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Absolute `.pvar` row index of the NEXT row `next_variant` will return.
    pub fn current_vidx(&self) -> usize {
        self.vidx
    }

    fn read_line(&mut self) -> Result<usize, ConversionError> {
        let n = self
            .lines
            .read_line(&mut self.buf)
            .map_err(|e| ConversionError::Io {
                context: format!("reading pvar {}", self.path),
                source: e,
            })?;
        self.consumed += n as u64;
        Ok(n)
    }

    /// Next variant, or `None` at EOF.
    pub fn next_variant(&mut self) -> Result<Option<PvarRecord>, ConversionError> {
        self.next_variant_capturing(None)
    }

    /// As [`Self::next_variant`], also appending the raw row text to `capture`.
    fn next_variant_capturing(
        &mut self,
        capture: Option<&mut Vec<u8>>,
    ) -> Result<Option<PvarRecord>, ConversionError> {
        self.buf.clear();
        if self.read_line()? == 0 {
            return Ok(None);
        }
        if let Some(c) = capture {
            c.extend_from_slice(self.buf.as_bytes());
        }
        let line = self.buf.trim_end_matches(['\n', '\r']);
        let cols: Vec<&str> = line.split('\t').collect();
        let want = self.pos_col.max(self.ref_col).max(self.alt_col);
        if cols.len() <= want {
            return Err(ConversionError::Input(format!(
                "{}: variant {} has {} columns, need at least {}",
                self.path,
                self.vidx,
                cols.len(),
                want + 1
            )));
        }

        let pos_1based: u32 = cols[self.pos_col].parse().map_err(|_| {
            ConversionError::Input(format!(
                "{}: variant {} has a non-integer POS '{}'",
                self.path, self.vidx, cols[self.pos_col]
            ))
        })?;
        if pos_1based == 0 {
            return Err(ConversionError::Input(format!(
                "{}: variant {} has POS 0; .pvar POS is 1-based",
                self.path, self.vidx
            )));
        }

        let mut reference = cols[self.ref_col].as_bytes().to_vec();
        reference.make_ascii_uppercase();
        // A bare `.` ALT means "no alternate allele" (monomorphic site), not a
        // one-character allele literally spelled ".". Only the exact field
        // value `.` is the sentinel -- a real allele can never contain a
        // comma, so this can't misfire on a multiallelic ALT.
        let alt_field = cols[self.alt_col];
        let alts: Vec<Vec<u8>> = if alt_field == "." {
            Vec::new()
        } else {
            alt_field
                .split(',')
                .map(|a| {
                    let mut v = a.as_bytes().to_vec();
                    v.make_ascii_uppercase();
                    v
                })
                .collect()
        };

        self.vidx += 1;
        Ok(Some(PvarRecord {
            pos: pos_1based - 1,
            reference,
            alts,
        }))
    }
}

/// Owner of the bytes of an in-memory (decompressed) contig slice.
struct SharedBytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// Rows between recorded row-start checkpoints.
pub const CHECKPOINT_ROWS: usize = 1024;

/// A one-pass index of a contig's `.pvar` rows `[var_start, var_end)`: a row-start
/// checkpoint every [`CHECKPOINT_ROWS`] rows, so that shards of the contig open readers
/// near their first row instead of re-reading the file from the top. A reader skips at
/// most `CHECKPOINT_ROWS - 1` rows and never reads before its contig.
///
/// A plain `.pvar` records file byte offsets (readers seek). A `.pvar.zst` cannot
/// seek: when the caller asks for it (`buffer = true`, i.e. the contig will be
/// sharded) the contig's rows are decompressed once into shared memory and readers
/// cursor into that; otherwise no buffer is built and `reader_at` streams from the top
/// like the single-reader path.
pub struct PvarContig {
    path: String,
    pos_col: usize,
    ref_col: usize,
    alt_col: usize,
    var_start: usize,
    n_rows: usize,
    /// Start of rows `0, K, 2K, ...` (relative to `var_start`), plus the end offset when
    /// `n_rows` is a multiple of K. File offsets for plain files, offsets into `mem`
    /// for zstd.
    checkpoints: Vec<u64>,
    mem: Option<Arc<Vec<u8>>>,
}

/// Rows decompressed before a `.zst` contig buffer is reserved to its estimated size.
const RESERVE_AFTER_ROWS: usize = 4096;

impl PvarContig {
    /// Scan rows `[var_start, var_end)` of `path`, returning the index and the 0-based
    /// POS of each row found (shorter than the range if the file ends early).
    /// `buffer` only matters for `.zst` files.
    pub fn scan(
        path: &str,
        var_start: usize,
        var_end: usize,
        buffer: bool,
    ) -> Result<(Self, Vec<u32>), ConversionError> {
        let mut r = PvarReader::open(path, var_start)?;
        let zst = path.ends_with(".zst");
        let keep = zst && buffer;
        let base = if zst { r.consumed } else { 0 };
        let mut mem: Vec<u8> = Vec::new();
        let mut checkpoints = Vec::new();
        let mut positions = Vec::with_capacity(var_end.saturating_sub(var_start));
        for i in 0..var_end.saturating_sub(var_start) {
            if i % CHECKPOINT_ROWS == 0 {
                checkpoints.push(r.consumed - base);
            }
            if keep && i == RESERVE_AFTER_ROWS {
                // Size the buffer once from the rows seen so far (x1.1) rather than
                // letting it double: spare capacity would eat the priced margin.
                let total = var_end - var_start;
                let est = (mem.len() as f64 / i as f64 * total as f64 * 1.1) as usize;
                mem.reserve_exact(est.saturating_sub(mem.len()));
            }
            match r.next_variant_capturing(if keep { Some(&mut mem) } else { None })? {
                Some(rec) => positions.push(rec.pos),
                None => break,
            }
        }
        mem.shrink_to_fit();
        let n_rows = positions.len();
        if n_rows % CHECKPOINT_ROWS == 0 && checkpoints.len() == n_rows / CHECKPOINT_ROWS {
            checkpoints.push(r.consumed - base);
        }
        let me = Self {
            path: path.to_string(),
            pos_col: r.pos_col,
            ref_col: r.ref_col,
            alt_col: r.alt_col,
            var_start,
            n_rows,
            checkpoints,
            mem: keep.then(|| Arc::new(mem)),
        };
        Ok((me, positions))
    }

    /// Whether this index holds a decompressed copy of the contig.
    pub fn has_buffer(&self) -> bool {
        self.mem.is_some()
    }

    /// A reader whose next row is absolute row `abs_row` (within the scanned range, or
    /// one past its last row). Reads nothing before its contig and skips at most
    /// `CHECKPOINT_ROWS - 1` rows (a `.zst` contig without a buffer streams from the top
    /// of the file, as a single reader does).
    pub fn reader_at(&self, abs_row: usize) -> Result<PvarReader, ConversionError> {
        let idx = abs_row
            .checked_sub(self.var_start)
            .filter(|&i| i <= self.n_rows)
            .ok_or_else(|| {
                ConversionError::Input(format!(
                    "{}: row {abs_row} is outside the scanned contig rows",
                    self.path
                ))
            })?;
        if self.mem.is_none() && self.path.ends_with(".zst") {
            return PvarReader::open(&self.path, abs_row);
        }
        let ck = idx / CHECKPOINT_ROWS;
        let off = self.checkpoints[ck];
        let lines: Box<dyn BufRead + Send> = match &self.mem {
            Some(m) => {
                let mut c = Cursor::new(SharedBytes(Arc::clone(m)));
                c.set_position(off);
                Box::new(c)
            }
            None => {
                let io = |e| ConversionError::Io {
                    context: format!("seeking pvar {}", self.path),
                    source: e,
                };
                let mut f = File::open(&self.path).map_err(io)?;
                f.seek(SeekFrom::Start(off)).map_err(io)?;
                Box::new(BufReader::new(f))
            }
        };
        let mut r = PvarReader {
            lines,
            path: self.path.clone(),
            pos_col: self.pos_col,
            ref_col: self.ref_col,
            alt_col: self.alt_col,
            vidx: self.var_start + ck * CHECKPOINT_ROWS,
            buf: String::new(),
            consumed: off,
            rows_skipped: 0,
        };
        for _ in 0..idx - ck * CHECKPOINT_ROWS {
            r.buf.clear();
            if r.read_line()? == 0 {
                return Err(ConversionError::Input(format!(
                    "{}: ran out of variants while seeking to row {abs_row}",
                    self.path
                )));
            }
            r.vidx += 1;
            r.rows_skipped += 1;
        }
        Ok(r)
    }
}

/// Bytes the decompressed contig buffer can hold for the busiest contig of `max_records`
/// rows: `0` unless `path` is a `.pvar.zst` that may be sharded (`Pos` overlap).
pub fn buffer_bytes(
    path: &str,
    pos_overlap: bool,
    max_records: u64,
) -> Result<u64, ConversionError> {
    if !(pos_overlap && path.ends_with(".zst")) || max_records == 0 {
        return Ok(0);
    }
    let avg = avg_row_bytes(path)?;
    Ok(((avg as f64 * PVAR_BUFFER_MARGIN).ceil() as u64).saturating_mul(max_records))
}

/// Safety margin on the sampled row length. A `.zst` cannot seek, so the price is
/// taken from the file's first rows alone; contigs with longer lines further in
/// (large INFO, long indels) would otherwise be under-priced by that ratio.
pub const PVAR_BUFFER_MARGIN: f64 = 1.5;

/// Average bytes per data row of `path`'s decompressed text, measured over its first
/// rows (header excluded). Prices the `.pvar.zst` contig buffer. `0` for an empty file.
pub fn avg_row_bytes(path: &str) -> Result<u64, ConversionError> {
    const SAMPLE_ROWS: usize = 4096;
    let mut r = PvarReader::open(path, 0)?;
    let base = r.consumed;
    let mut n = 0u64;
    while (n as usize) < SAMPLE_ROWS {
        r.buf.clear();
        if r.read_line()? == 0 {
            break;
        }
        n += 1;
    }
    Ok(if n == 0 {
        0
    } else {
        (r.consumed - base).div_ceil(n)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_tmp(name: &str, body: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut f = std::fs::File::create(dir.path().join(name)).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        dir
    }

    const BODY: &str = "\
##fileformat=PVARv1.0
#CHROM\tPOS\tID\tREF\tALT
chr1\t3\t.\tA\tG
chr1\t7\t.\tC\tCAT
chr1\t12\t.\tGTA\tG,GT
";

    #[test]
    fn reads_pos_ref_alts_zero_based() {
        let dir = write_tmp("x.pvar", BODY);
        let p = dir.path().join("x.pvar");
        let mut r = PvarReader::open(p.to_str().unwrap(), 0).unwrap();

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 2); // 1-based 3 -> 0-based 2
        assert_eq!(v.reference, b"A");
        assert_eq!(v.alts, vec![b"G".to_vec()]);

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 6);
        assert_eq!(v.alts, vec![b"CAT".to_vec()]);

        // Multiallelic ALT is comma-separated.
        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 11);
        assert_eq!(v.reference, b"GTA");
        assert_eq!(v.alts, vec![b"G".to_vec(), b"GT".to_vec()]);

        assert!(r.next_variant().unwrap().is_none());
    }

    const BODY_WITH_MONO: &str = "\
##fileformat=PVARv1.0
#CHROM\tPOS\tID\tREF\tALT
chr1\t3\t.\tA\tG
chr1\t5\t.\tC\t.
chr1\t7\t.\tC\tCAT
";

    #[test]
    fn dot_alt_is_monomorphic_zero_alts() {
        // plink2 emits a bare `.` ALT for a monomorphic site (REF present, no
        // ALT observed). It must decode to zero alts, not the literal string
        // ".", and must not disturb the rows around it.
        let dir = write_tmp("mono.pvar", BODY_WITH_MONO);
        let p = dir.path().join("mono.pvar");
        let mut r = PvarReader::open(p.to_str().unwrap(), 0).unwrap();

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 2); // 1-based 3 -> 0-based 2
        assert_eq!(v.reference, b"A");
        assert_eq!(v.alts, vec![b"G".to_vec()]);

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 4); // 1-based 5 -> 0-based 4
        assert_eq!(v.reference, b"C");
        assert!(
            v.alts.is_empty(),
            "ALT '.' must decode to an empty alt list"
        );

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 6);
        assert_eq!(v.reference, b"C");
        assert_eq!(v.alts, vec![b"CAT".to_vec()]);

        assert!(r.next_variant().unwrap().is_none());
    }

    #[test]
    fn var_start_skips_leading_variants() {
        let dir = write_tmp("x.pvar", BODY);
        let p = dir.path().join("x.pvar");
        let mut r = PvarReader::open(p.to_str().unwrap(), 2).unwrap();
        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 11);
        assert!(r.next_variant().unwrap().is_none());
    }

    #[test]
    fn current_vidx_is_absolute_index_of_next_row() {
        // BODY has 3 data rows (absolute indices 0, 1, 2).
        let dir = write_tmp("x.pvar", BODY);
        let p = dir.path().join("x.pvar");
        let mut r = PvarReader::open(p.to_str().unwrap(), 0).unwrap();

        // Before any `next_variant`, the next row to be returned is row 0.
        assert_eq!(r.current_vidx(), 0);

        // The call that returns row 0's record leaves `current_vidx` at 1 --
        // the absolute index of the *next* row, not the one just returned.
        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 2); // row 0: 1-based POS 3 -> 0-based 2
        assert_eq!(r.current_vidx(), 1);

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 6); // row 1
        assert_eq!(r.current_vidx(), 2);

        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 11); // row 2
        assert_eq!(r.current_vidx(), 3);

        assert!(r.next_variant().unwrap().is_none());

        // With `var_start` skipping to index 2, the accessor reflects the
        // skip immediately -- i.e. the value captured BEFORE a `next_variant`
        // call equals the absolute row that call is about to return.
        let mut r2 = PvarReader::open(p.to_str().unwrap(), 2).unwrap();
        assert_eq!(r2.current_vidx(), 2);
        let v = r2.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 11); // row 2
        assert_eq!(r2.current_vidx(), 3);
    }

    #[test]
    fn missing_header_line_is_an_error() {
        let dir = write_tmp("x.pvar", "chr1\t3\t.\tA\tG\n");
        let p = dir.path().join("x.pvar");
        let err = PvarReader::open(p.to_str().unwrap(), 0).unwrap_err();
        assert!(format!("{err}").contains("#CHROM"));
    }

    #[test]
    fn reads_zstd_compressed_pvar() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.pvar.zst");
        let f = std::fs::File::create(&p).unwrap();
        let mut enc = zstd::stream::write::Encoder::new(f, 3).unwrap();
        enc.write_all(BODY.as_bytes()).unwrap();
        enc.finish().unwrap();

        let mut r = PvarReader::open(p.to_str().unwrap(), 0).unwrap();
        let v = r.next_variant().unwrap().unwrap();
        assert_eq!(v.pos, 2);
        assert_eq!(v.reference, b"A");
    }

    /// Two contigs; the second starts deep in the file (row 40) and is sharded into
    /// several readers. No reader may read any row before its own first row.
    fn two_contig_body() -> String {
        let mut b = String::from("##fileformat=PVARv1.0\n#CHROM\tPOS\tID\tREF\tALT\n");
        for i in 0..40 {
            b += &format!("1\t{}\t.\tA\tG\n", 100 + i);
        }
        for i in 0..30 {
            b += &format!("2\t{}\t.\tC\tT\n", 1000 + i);
        }
        b
    }

    fn check_sharded_second_contig(path: &str) {
        let (contig, positions) = PvarContig::scan(path, 40, 70, true).unwrap();
        assert_eq!(positions.len(), 30);
        assert_eq!(positions[0], 999);
        // 3 shards of 10 rows each, plus one empty reader at the end of the contig.
        for start in [40usize, 50, 60, 70] {
            let mut r = contig.reader_at(start).unwrap();
            assert!(r.rows_skipped() < CHECKPOINT_ROWS, "reader for row {start}");
            assert_eq!(
                r.rows_skipped(),
                start - 40,
                "skips from the contig's first row only"
            );
            assert_eq!(r.current_vidx(), start);
            if start < 70 {
                let v = r.next_variant().unwrap().unwrap();
                assert_eq!(v.pos, 999 + (start - 40) as u32);
                assert_eq!(v.reference, b"C");
                assert_eq!(r.current_vidx(), start + 1);
            } else {
                // End of the scanned range: nothing left (the file's last row is 69).
                assert!(r.next_variant().unwrap().is_none());
            }
        }
        // Rows before the contig are not addressable at all.
        assert!(contig.reader_at(39).is_err());
        assert!(contig.reader_at(72).is_err());
    }

    #[test]
    fn plain_pvar_shards_open_at_their_own_rows() {
        let dir = write_tmp("c.pvar", &two_contig_body());
        check_sharded_second_contig(dir.path().join("c.pvar").to_str().unwrap());
    }

    #[test]
    fn zst_pvar_shards_open_at_their_own_rows() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.pvar.zst");
        let mut enc =
            zstd::stream::write::Encoder::new(std::fs::File::create(&p).unwrap(), 3).unwrap();
        enc.write_all(two_contig_body().as_bytes()).unwrap();
        enc.finish().unwrap();
        check_sharded_second_contig(p.to_str().unwrap());
    }

    #[test]
    fn scan_of_short_pvar_truncates_positions() {
        let dir = write_tmp("s.pvar", BODY);
        let (c, pos) =
            PvarContig::scan(dir.path().join("s.pvar").to_str().unwrap(), 1, 10, false).unwrap();
        assert_eq!(pos, vec![6, 11]);
        assert!(c.reader_at(3).unwrap().next_variant().unwrap().is_none());
    }

    /// A deep, many-checkpoint second contig: every reader starts at its row, reads
    /// nothing before the contig and skips fewer than `CHECKPOINT_ROWS` rows.
    fn big_body() -> String {
        let mut b = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        for i in 0..1500 {
            b += &format!("1\t{}\t.\tA\tG\n", 1 + i);
        }
        for i in 0..3072 {
            b += &format!("2\t{}\t.\tC\tT\n", 5000 + i);
        }
        b
    }

    fn check_big(path: &str, buffer: bool) {
        let (c, pos) = PvarContig::scan(path, 1500, 1500 + 3072, buffer).unwrap();
        assert_eq!(pos.len(), 3072);
        assert_eq!(c.has_buffer(), buffer && path.ends_with(".zst"));
        for off in [0usize, 1, 1023, 1024, 1025, 2047, 2048, 3071, 3072] {
            let mut r = c.reader_at(1500 + off).unwrap();
            assert_eq!(r.current_vidx(), 1500 + off);
            if path.ends_with(".zst") && !buffer {
                // Streams from the top, as the single reader does.
                assert_eq!(r.rows_skipped(), 1500 + off);
            } else {
                assert!(r.rows_skipped() < CHECKPOINT_ROWS, "off {off}");
            }
            match r.next_variant().unwrap() {
                Some(v) => assert_eq!(v.pos, 4999 + off as u32),
                None => assert_eq!(off, 3072),
            }
        }
    }

    #[test]
    fn many_checkpoints_plain_and_zst() {
        let dir = write_tmp("big.pvar", &big_body());
        check_big(dir.path().join("big.pvar").to_str().unwrap(), true);
        let zdir = tempfile::tempdir().unwrap();
        let p = zdir.path().join("big.pvar.zst");
        let mut enc =
            zstd::stream::write::Encoder::new(std::fs::File::create(&p).unwrap(), 3).unwrap();
        enc.write_all(big_body().as_bytes()).unwrap();
        enc.finish().unwrap();
        check_big(p.to_str().unwrap(), true);
    }

    #[test]
    fn unsharded_zst_builds_no_buffer() {
        let zdir = tempfile::tempdir().unwrap();
        let p = zdir.path().join("big.pvar.zst");
        let mut enc =
            zstd::stream::write::Encoder::new(std::fs::File::create(&p).unwrap(), 3).unwrap();
        enc.write_all(big_body().as_bytes()).unwrap();
        enc.finish().unwrap();
        check_big(p.to_str().unwrap(), false);
    }

    #[test]
    fn zst_contig_buffer_carries_no_spare_capacity() {
        let mut body = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        for i in 0..20_000 {
            body += &format!("1\t{}\t.\tA\tG\n", 1 + i);
        }
        let zdir = tempfile::tempdir().unwrap();
        let p = zdir.path().join("u.pvar.zst");
        let mut enc =
            zstd::stream::write::Encoder::new(std::fs::File::create(&p).unwrap(), 3).unwrap();
        enc.write_all(body.as_bytes()).unwrap();
        enc.finish().unwrap();
        let (c, pos) = PvarContig::scan(p.to_str().unwrap(), 0, 20_000, true).unwrap();
        assert_eq!(pos.len(), 20_000);
        let mem = c.mem.as_ref().unwrap();
        assert_eq!(mem.capacity(), mem.len());
    }

    #[test]
    fn avg_row_bytes_measures_data_rows() {
        let dir = write_tmp("a.pvar", &big_body());
        let avg = avg_row_bytes(dir.path().join("a.pvar").to_str().unwrap()).unwrap();
        assert!((10..=20).contains(&avg), "{avg}");
    }

    #[test]
    fn buffer_bytes_carries_a_margin_over_the_sampled_average() {
        let zdir = tempfile::tempdir().unwrap();
        let p = zdir.path().join("big.pvar.zst");
        let mut enc =
            zstd::stream::write::Encoder::new(std::fs::File::create(&p).unwrap(), 3).unwrap();
        enc.write_all(big_body().as_bytes()).unwrap();
        enc.finish().unwrap();
        let path = p.to_str().unwrap();
        let avg = avg_row_bytes(path).unwrap();
        let priced = buffer_bytes(path, true, 1000).unwrap();
        assert!(
            priced as f64 >= 1.5 * avg as f64 * 1000.0,
            "{priced} < 1.5 x {avg} x 1000"
        );
        // Not a `.zst` or not sharded: nothing is buffered, nothing is priced.
        assert_eq!(buffer_bytes(path, false, 1000).unwrap(), 0);
    }
}
