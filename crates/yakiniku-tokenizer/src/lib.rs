//! 日本語主体 Byte-level BPE 独自トークナイザー（学習・エンコード・デコード・効率計測）。

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SPECIAL_PAD: u32 = 0;
pub const SPECIAL_BOS: u32 = 1;
pub const SPECIAL_EOS: u32 = 2;
pub const SPECIAL_UNK: u32 = 3;
pub const NUM_SPECIAL_TOKENS: usize = 4;
pub const BASE_VOCAB_SIZE: usize = NUM_SPECIAL_TOKENS + 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ByteBpeTokenizer {
    pub vocab_size: usize,
    /// 各トークン ID のバイト列（0..4 は特殊トークン、4..260 は単一バイト 0x00..=0xFF）
    pub id_to_bytes: Vec<Vec<u8>>,
    /// 学習されたマージ規則: ((left_id, right_id), merged_id) を優先順位順に保持
    pub merges: Vec<((u32, u32), u32)>,
    #[serde(skip)]
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizationStats {
    pub num_chars: usize,
    pub num_bytes: usize,
    pub num_tokens: usize,
    pub chars_per_token: f64,
    pub bytes_per_token: f64,
}

impl ByteBpeTokenizer {
    /// 特殊トークン + 256 バイトのみの初期トークナイザーを生成する。
    pub fn byte_only() -> Self {
        let mut id_to_bytes = Vec::with_capacity(BASE_VOCAB_SIZE);
        id_to_bytes.push(b"<|pad|>".to_vec());
        id_to_bytes.push(b"<|bos|>".to_vec());
        id_to_bytes.push(b"<|eos|>".to_vec());
        id_to_bytes.push(b"<|unk|>".to_vec());
        for b in 0u8..=255u8 {
            id_to_bytes.push(vec![b]);
        }
        Self {
            vocab_size: BASE_VOCAB_SIZE,
            id_to_bytes,
            merges: Vec::new(),
            merge_ranks: HashMap::new(),
        }
    }

    /// コーパスから Byte-level BPE 語彙を学習する。
    pub fn train(texts: &[&str], target_vocab_size: usize) -> Self {
        assert!(
            target_vocab_size >= BASE_VOCAB_SIZE,
            "target_vocab_size must be >= {}",
            BASE_VOCAB_SIZE
        );

        let mut tok = Self::byte_only();
        // テキストを空白・句読点境界でチャンク分割して頻度集計（メモリ・速度効率化）
        let mut word_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for text in texts {
            for chunk in pretokenize_japanese(text) {
                let ids: Vec<u32> = chunk
                    .as_bytes()
                    .iter()
                    .map(|&b| NUM_SPECIAL_TOKENS as u32 + b as u32)
                    .collect();
                if !ids.is_empty() {
                    *word_counts.entry(ids).or_insert(0) += 1;
                }
            }
        }

        let mut seqs: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();

        while tok.id_to_bytes.len() < target_vocab_size {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (seq, freq) in &seqs {
                for w in seq.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }

            let best = pair_counts
                .into_iter()
                .filter(|&(_, c)| c >= 2)
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some(((left, right), _count)) = best else {
                break;
            };

            let new_id = tok.id_to_bytes.len() as u32;
            let mut merged_bytes = tok.id_to_bytes[left as usize].clone();
            merged_bytes.extend_from_slice(&tok.id_to_bytes[right as usize]);
            tok.id_to_bytes.push(merged_bytes);
            let rank = tok.merges.len();
            tok.merges.push(((left, right), new_id));
            tok.merge_ranks.insert((left, right), (rank, new_id));

            for (seq, _) in &mut seqs {
                merge_pair_in_place(seq, left, right, new_id);
            }
        }

        tok.vocab_size = tok.id_to_bytes.len();
        tok
    }

    pub fn rebuild_index(&mut self) {
        self.merge_ranks.clear();
        for (rank, &(pair, new_id)) in self.merges.iter().enumerate() {
            self.merge_ranks.insert(pair, (rank, new_id));
        }
    }

    /// テキストをトークン ID 列へエンコードする（未知語ゼロ）。
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(SPECIAL_BOS);
        }

        for chunk in pretokenize_japanese(text) {
            let mut ids: Vec<u32> = chunk
                .as_bytes()
                .iter()
                .map(|&b| NUM_SPECIAL_TOKENS as u32 + b as u32)
                .collect();

            loop {
                if ids.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_pair = None;
                let mut best_new_id = 0u32;

                for w in ids.windows(2) {
                    if let Some(&(rank, new_id)) = self.merge_ranks.get(&(w[0], w[1]))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_pair = Some((w[0], w[1]));
                        best_new_id = new_id;
                    }
                }

                if let Some((l, r)) = best_pair {
                    merge_pair_in_place(&mut ids, l, r, best_new_id);
                } else {
                    break;
                }
            }

            out.extend_from_slice(&ids);
        }

        if add_eos {
            out.push(SPECIAL_EOS);
        }
        out
    }

    /// トークン ID 列を UTF-8 文字列へデコードする（特殊トークンはスキップ）。
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if (id as usize) < NUM_SPECIAL_TOKENS {
                continue;
            }
            if let Some(b) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// 日本語・多言語テキストに対するトークン化効率を計測する。
    pub fn measure_efficiency(&self, texts: &[&str]) -> TokenizationStats {
        let mut num_chars = 0usize;
        let mut num_bytes = 0usize;
        let mut num_tokens = 0usize;
        for t in texts {
            num_chars += t.chars().count();
            num_bytes += t.len();
            num_tokens += self.encode(t, false, false).len();
        }
        let denom = num_tokens.max(1) as f64;
        TokenizationStats {
            num_chars,
            num_bytes,
            num_tokens,
            chars_per_token: num_chars as f64 / denom,
            bytes_per_token: num_bytes as f64 / denom,
        }
    }

    /// トークナイザーの決定論的ハッシュ（`.ybin` 整合性検証用）。
    pub fn fingerprint_sha256(&self) -> String {
        let json = serde_json::to_vec(self).expect("tokenizer serialization must succeed");
        let mut hasher = Sha256::new();
        hasher.update(json);
        hex::encode(hasher.finalize())
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)
    }

    pub fn load_json(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let s = fs::read_to_string(path)?;
        let mut tok: Self = serde_json::from_str(&s)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        tok.rebuild_index();
        Ok(tok)
    }
}

/// 日本語・英語・コード混在テキスト向けの軽量プリトークナイザー。
/// 句読点・改行・空白・ASCII 数字（1 桁単位）で分割しつつロスレスに復元可能。
fn pretokenize_japanese(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut prev_kind: Option<u8> = None;

    for (idx, ch) in text.char_indices() {
        let kind = if ch.is_ascii_digit() {
            1 // 数字は1桁ごと分割するため常に区切る
        } else if ch.is_whitespace() {
            2
        } else if matches!(ch, '。' | '、' | '！' | '？' | '「' | '」' | '（' | '）' | ',' | '.' | '!' | '?') {
            3
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            4
        } else {
            5 // 日本語文字（ひらがな・カタカナ・漢字等）
        };

        let should_split = match prev_kind {
            None => false,
            Some(1) => true,
            Some(3) => true,
            Some(pk) => pk != kind || kind == 1 || kind == 3,
        };

        if should_split && idx > start {
            chunks.push(&text[start..idx]);
            start = idx;
        }
        prev_kind = Some(kind);
    }

    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

fn merge_pair_in_place(seq: &mut Vec<u32>, left: u32, right: u32, new_id: u32) {
    let mut i = 0;
    let mut out_idx = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == left && seq[i + 1] == right {
            seq[out_idx] = new_id;
            i += 2;
        } else {
            seq[out_idx] = seq[i];
            i += 1;
        }
        out_idx += 1;
    }
    seq.truncate(out_idx);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_japanese_bpe_roundtrip_and_compression() {
        let corpus = [
            "日本語の大規模言語モデルをRustで開発する。",
            "日本語の小型モデルYakinikuは高速な推論を目指す。",
            "日本語のトークナイザーは圧縮効率が重要である。",
            "RustとBurnとCubeCLで学習と推論を統一する。",
        ];
        let tok = ByteBpeTokenizer::train(&corpus, 320);
        assert!(tok.vocab_size > BASE_VOCAB_SIZE);

        let sample = "日本語の小型モデルYakinikuをRustで開発する。123";
        let ids = tok.encode(sample, true, true);
        assert_eq!(ids.first(), Some(&SPECIAL_BOS));
        assert_eq!(ids.last(), Some(&SPECIAL_EOS));

        let decoded = tok.decode(&ids);
        assert_eq!(decoded, sample);

        let stats = tok.measure_efficiency(&[sample]);
        assert!(stats.bytes_per_token > 1.5, "expected BPE compression > 1.5 B/tok, got {}", stats.bytes_per_token);
    }
}
