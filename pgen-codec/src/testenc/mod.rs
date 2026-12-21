//! Spec-derived PGEN test encoder. Written from `/root/pgen-spec/spec.txt` §2 only and
//! deliberately independent of the decoder modules: it is the second, independent reading
//! of the spec that the decoder is cross-checked against.

pub mod encode;
pub mod model;
pub mod strategy;

pub use encode::{HEADER_AUTO, encode, encode_sparse, prov_flag};
pub use model::{
    DosageLayout, EncodeOpts, Encoded, MainChoice, ModelDosage, ModelVariant, normalize_phase,
};
pub use strategy::{arb_dataset, arb_dataset_with};
