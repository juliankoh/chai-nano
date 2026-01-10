pub mod error;
pub mod esm;
pub mod tokenizer;

pub use error::NanoFoldError;
pub use esm::{EsmConfig, EsmForMaskedLM, EsmModel};
pub use tokenizer::EsmTokenizer;

/// Atom coordinates in 3D space (x, y, z) for each residue
#[derive(Debug, Clone)]
pub struct AtomCoords {
    pub residue_index: usize,
    pub residue_name: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Main runner that holds loaded models
pub struct Runner {
    pub esm: EsmModel,
}

impl Runner {
    /// Load models from raw bytes (safetensors format)
    pub fn load(
        backbone_bytes: &[u8],
        device: &candle_core::Device,
    ) -> std::result::Result<Self, NanoFoldError> {
        let esm = EsmModel::load(backbone_bytes, device)?;
        Ok(Self { esm })
    }

    /// Generate embeddings for a sequence
    pub fn embed(&self, sequence: &str) -> std::result::Result<candle_core::Tensor, NanoFoldError> {
        let tokenizer = EsmTokenizer::new();
        let tokens = tokenizer.encode(sequence)?;
        self.esm.forward(&tokens)
    }
}
