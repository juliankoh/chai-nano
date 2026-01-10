use crate::error::NanoFoldError;
use candle_core::{Device, Tensor};
use std::collections::HashMap;

/// ESM-2 tokenizer for amino acid sequences
///
/// ESM-2 uses a vocabulary of 33 tokens:
/// - Special tokens: <cls>, <pad>, <eos>, <unk>, <mask>
/// - Standard amino acids: A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V
/// - Non-standard: B (Asx), U (Sec), Z (Glx), O (Pyl), X (unknown)
pub struct EsmTokenizer {
    token_to_id: HashMap<char, u32>,
    id_to_token: HashMap<u32, char>,
    cls_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    unk_token_id: u32,
    mask_token_id: u32,
}

impl Default for EsmTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl EsmTokenizer {
    /// ESM-2 vocabulary in order (matches HuggingFace tokenizer)
    const VOCAB: &'static [char] = &[
        '<', // 0: <cls>
        '>', // 1: <pad>
        '!', // 2: <eos>
        '?', // 3: <unk>
        'L', // 4
        'A', // 5
        'G', // 6
        'V', // 7
        'S', // 8
        'E', // 9
        'R', // 10
        'T', // 11
        'I', // 12
        'D', // 13
        'P', // 14
        'K', // 15
        'Q', // 16
        'N', // 17
        'F', // 18
        'Y', // 19
        'M', // 20
        'H', // 21
        'W', // 22
        'C', // 23
        'X', // 24: Unknown
        'B', // 25: Asx (Asn or Asp)
        'U', // 26: Sec (Selenocysteine)
        'Z', // 27: Glx (Gln or Glu)
        'O', // 28: Pyl (Pyrrolysine)
        '.', // 29
        '-', // 30: Gap
        '#', // 31: <null_1>
        '*', // 32: <mask>
    ];

    pub fn new() -> Self {
        let mut token_to_id = HashMap::new();
        let mut id_to_token = HashMap::new();

        for (id, &token) in Self::VOCAB.iter().enumerate() {
            token_to_id.insert(token, id as u32);
            id_to_token.insert(id as u32, token);
        }

        Self {
            token_to_id,
            id_to_token,
            cls_token_id: 0,
            pad_token_id: 1,
            eos_token_id: 2,
            unk_token_id: 3,
            mask_token_id: 32,
        }
    }

    /// Encode an amino acid sequence into token IDs
    /// Returns a tensor with shape [1, seq_len + 2] (with CLS and EOS tokens)
    pub fn encode(&self, sequence: &str) -> Result<Tensor, NanoFoldError> {
        self.encode_to_device(sequence, &Device::Cpu)
    }

    /// Encode an amino acid sequence into token IDs on a specific device
    pub fn encode_to_device(
        &self,
        sequence: &str,
        device: &Device,
    ) -> Result<Tensor, NanoFoldError> {
        let sequence = sequence.to_uppercase();
        let mut token_ids = Vec::with_capacity(sequence.len() + 2);

        // Add CLS token at the beginning
        token_ids.push(self.cls_token_id);

        // Encode each amino acid
        for c in sequence.chars() {
            let token_id = self.token_to_id.get(&c).copied().unwrap_or_else(|| {
                if c.is_alphabetic() {
                    self.unk_token_id
                } else {
                    self.unk_token_id
                }
            });
            token_ids.push(token_id);
        }

        // Add EOS token at the end
        token_ids.push(self.eos_token_id);

        let len = token_ids.len();
        let tensor = Tensor::from_vec(token_ids, (1, len), device)?;
        Ok(tensor)
    }

    /// Encode a sequence with a custom mask character
    /// The mask_char will be encoded as the mask token ID
    pub fn encode_with_mask(&self, sequence: &str, mask_char: char) -> Result<Tensor, NanoFoldError> {
        self.encode_with_mask_to_device(sequence, mask_char, &Device::Cpu)
    }

    /// Encode a sequence with a custom mask character on a specific device
    pub fn encode_with_mask_to_device(
        &self,
        sequence: &str,
        mask_char: char,
        device: &Device,
    ) -> Result<Tensor, NanoFoldError> {
        let sequence = sequence.to_uppercase();
        let mask_char_upper = mask_char.to_ascii_uppercase();
        let mut token_ids = Vec::with_capacity(sequence.len() + 2);

        // Add CLS token at the beginning
        token_ids.push(self.cls_token_id);

        // Encode each amino acid, treating mask_char as mask token
        for c in sequence.chars() {
            let token_id = if c == mask_char || c == mask_char_upper {
                self.mask_token_id
            } else {
                self.token_to_id.get(&c).copied().unwrap_or(self.unk_token_id)
            };
            token_ids.push(token_id);
        }

        // Add EOS token at the end
        token_ids.push(self.eos_token_id);

        let len = token_ids.len();
        let tensor = Tensor::from_vec(token_ids, (1, len), device)?;
        Ok(tensor)
    }

    /// Decode token IDs back to sequence (excluding special tokens)
    pub fn decode(&self, token_ids: &[u32]) -> String {
        token_ids
            .iter()
            .filter_map(|&id| {
                let token = self.id_to_token.get(&id)?;
                // Skip special tokens
                if id <= 3 || id == 31 {
                    None
                } else {
                    Some(*token)
                }
            })
            .collect()
    }

    pub fn vocab_size(&self) -> usize {
        Self::VOCAB.len()
    }

    pub fn cls_token_id(&self) -> u32 {
        self.cls_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_simple_sequence() {
        let tokenizer = EsmTokenizer::new();
        let sequence = "MKTAY";
        let tokens = tokenizer.encode(sequence).unwrap();

        let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();

        // Should match HuggingFace: [0, 20, 15, 11, 5, 19, 2]
        // CLS=0, M=20, K=15, T=11, A=5, Y=19, EOS=2
        assert_eq!(token_vec, vec![0, 20, 15, 11, 5, 19, 2]);
    }

    #[test]
    fn test_encode_all_amino_acids() {
        let tokenizer = EsmTokenizer::new();
        let sequence = "ACDEFGHIKLMNPQRSTVWY";
        let tokens = tokenizer.encode(sequence).unwrap();

        let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();

        // Should match HuggingFace: [0, 5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 2]
        assert_eq!(
            token_vec,
            vec![0, 5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 2]
        );
    }

    #[test]
    fn test_decode() {
        let tokenizer = EsmTokenizer::new();
        let sequence = "MKTAY";
        let tokens = tokenizer.encode(sequence).unwrap();
        let token_vec: Vec<u32> = tokens.flatten_all().unwrap().to_vec1().unwrap();

        let decoded = tokenizer.decode(&token_vec);
        assert_eq!(decoded, sequence);
    }

    #[test]
    fn test_lowercase_handling() {
        let tokenizer = EsmTokenizer::new();
        let tokens_upper = tokenizer.encode("MKTAY").unwrap();
        let tokens_lower = tokenizer.encode("mktay").unwrap();

        let vec_upper: Vec<u32> = tokens_upper.flatten_all().unwrap().to_vec1().unwrap();
        let vec_lower: Vec<u32> = tokens_lower.flatten_all().unwrap().to_vec1().unwrap();

        assert_eq!(vec_upper, vec_lower);
    }
}
