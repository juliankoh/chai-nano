use thiserror::Error;

#[derive(Error, Debug)]
pub enum EsmError {
    #[error("Invalid amino acid: {0}")]
    InvalidAminoAcid(char),

    #[error("Sequence too long: {length} (max: {max})")]
    SequenceTooLong { length: usize, max: usize },

    #[error("Sequence too short: {length} (min: {min})")]
    SequenceTooShort { length: usize, min: usize },

    #[error("Model loading error: {0}")]
    ModelLoad(String),

    #[error("Model not loaded: {0}")]
    ModelNotLoaded(String),

    #[error("Inference error: {0}")]
    Inference(String),

    #[error("Candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("SafeTensors error: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}
