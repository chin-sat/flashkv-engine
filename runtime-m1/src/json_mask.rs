use anyhow::Result;
//use candle_core::{Device, Tensor};
use candle_core::Tensor;
use tokenizers::Tokenizer;

/// Simple state machine tracking valid structural JSON transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonState {
    ExpectOpenBrace,   // Must start with '{'
    ExpectKeyOrClose,  // Inside object: '"' (key) or '}'
    InKey,             // Reading key characters until '"'
    ExpectColon,       // After key: ':'
    ExpectValue,       // After ':': '"', digit, '{', '[', 't', 'f', 'n'
    InStringValue,     // Reading string value until '"'
    InPrimitiveValue,  // Reading number/bool/null until ',' or '}'
    ExpectCommaOrClose,// After value: ',' or '}'
    Complete,          // Balanced root '}' reached -> force EOS
}

pub struct JsonLogitMasker {
    vocab_size: usize,
    /// Pre-decoded string piece for each token ID so masking per step takes microseconds.
    token_pieces: Vec<String>,
    eos_token_id: u32,
    state: JsonState,
    brace_depth: usize,
    escaped: bool,
}

impl JsonLogitMasker {
    pub fn new(tokenizer: &Tokenizer, eos_token_id: u32) -> Result<Self> {
        let vocab_size = tokenizer.get_vocab_size(true);
        let mut token_pieces = Vec::with_capacity(vocab_size);

        for id in 0..vocab_size as u32 {
            let piece = tokenizer
                .decode(&[id], false)
                .unwrap_or_default();
            token_pieces.push(piece);
        }

        Ok(Self {
            vocab_size,
            token_pieces,
            eos_token_id,
            state: JsonState::ExpectOpenBrace,
            brace_depth: 0,
            escaped: false,
        })
    }

    pub fn reset(&mut self) {
        self.state = JsonState::ExpectOpenBrace;
        self.brace_depth = 0;
        self.escaped = false;
    }

    pub fn is_complete(&self) -> bool {
        self.state == JsonState::Complete
    }

    /// Simulates feeding `piece` into the current JSON state. Returns `Some(next_state)`
    /// if every character in the token is valid, or `None` if it breaks JSON syntax.
    fn simulate_token(&self, piece: &str) -> Option<(JsonState, usize, bool)> {
        if piece.is_empty() {
            return None;
        }
        let mut st = self.state;
        let mut depth = self.brace_depth;
        let mut esc = self.escaped;

        for ch in piece.chars() {
            if st == JsonState::Complete {
                return None; // No trailing garbage after root '}'
            }

            match st {
                JsonState::ExpectOpenBrace => {
                    if ch.is_whitespace() {
                        continue;
                    } else if ch == '{' {
                        depth = 1;
                        st = JsonState::ExpectKeyOrClose;
                    } else {
                        return None;
                    }
                }
                JsonState::ExpectKeyOrClose => {
                    if ch.is_whitespace() {
                        continue;
                    } else if ch == '"' {
                        st = JsonState::InKey;
                    } else if ch == '}' {
                        depth -= 1;
                        st = if depth == 0 {
                            JsonState::Complete
                        } else {
                            JsonState::ExpectCommaOrClose
                        };
                    } else {
                        return None;
                    }
                }
                JsonState::InKey => {
                    if esc {
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        st = JsonState::ExpectColon;
                    } else if ch.is_control() {
                        return None;
                    }
                }
                JsonState::ExpectColon => {
                    if ch.is_whitespace() {
                        continue;
                    } else if ch == ':' {
                        st = JsonState::ExpectValue;
                    } else {
                        return None;
                    }
                }
                JsonState::ExpectValue => {
                    if ch.is_whitespace() {
                        continue;
                    } else if ch == '"' {
                        st = JsonState::InStringValue;
                    } else if ch == '{' {
                        depth += 1;
                        st = JsonState::ExpectKeyOrClose;
                    } else if ch.is_ascii_digit() || ch == '-' || "tfn".contains(ch) {
                        st = JsonState::InPrimitiveValue;
                    } else {
                        return None;
                    }
                }
                JsonState::InStringValue => {
                    if esc {
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        st = JsonState::ExpectCommaOrClose;
                    } else if ch.is_control() {
                        return None;
                    }
                }
                JsonState::InPrimitiveValue => {
                    if ch.is_ascii_alphanumeric() || ".+-".contains(ch) {
                        continue;
                    } else if ch.is_whitespace() {
                        st = JsonState::ExpectCommaOrClose;
                    } else if ch == ',' {
                        st = JsonState::ExpectKeyOrClose;
                    } else if ch == '}' {
                        depth -= 1;
                        st = if depth == 0 {
                            JsonState::Complete
                        } else {
                            JsonState::ExpectCommaOrClose
                        };
                    } else {
                        return None;
                    }
                }
                JsonState::ExpectCommaOrClose => {
                    if ch.is_whitespace() {
                        continue;
                    } else if ch == ',' {
                        st = JsonState::ExpectKeyOrClose;
                    } else if ch == '}' {
                        depth -= 1;
                        st = if depth == 0 {
                            JsonState::Complete
                        } else {
                            JsonState::ExpectCommaOrClose
                        };
                    } else {
                        return None;
                    }
                }
                JsonState::Complete => return None,
            }
        }

        Some((st, depth, esc))
    }

    /// Masks invalid token logits to `-inf` before argmax/sampling.
    pub fn apply_mask(&self, logits: &Tensor) -> Result<Tensor> {
        let model_vocab_dim = logits.dims1()?;
        let mut mask = vec![f32::NEG_INFINITY; model_vocab_dim];

        if self.state == JsonState::Complete {
            if (self.eos_token_id as usize) < model_vocab_dim {
                mask[self.eos_token_id as usize] = 0.0;
            }
        } else {
            let limit = self.vocab_size.min(model_vocab_dim);
            for id in 0..limit {
                if self.simulate_token(&self.token_pieces[id]).is_some() {
                    mask[id] = 0.0;
                }
            }
        }

        let mask_tensor = Tensor::from_vec(mask, model_vocab_dim, logits.device())?;
        Ok((logits + mask_tensor)?)
    }

    /// Advances the FSM state once a token has been sampled.
    pub fn advance(&mut self, token_id: u32) {
        if token_id == self.eos_token_id {
            self.state = JsonState::Complete;
            return;
        }
        if let Some(piece) = self.token_pieces.get(token_id as usize) {
            if let Some((next_state, next_depth, next_esc)) = self.simulate_token(piece) {
                self.state = next_state;
                self.brace_depth = next_depth;
                self.escaped = next_esc;
            }
        }
    }
}
