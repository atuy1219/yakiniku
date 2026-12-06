//! バイナリトークン形式 (.ybin)・memmap2 ゼロコピー読込・非同期プリフェッチ・データクレンジング。

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"YKBIN001";
const HEADER_LEN: usize = 8 + 4 + 8 + 32; // magic(8) + version(4) + num_tokens(8) + sha256(32) = 52 bytes
const VERSION: u32 = 1;

/// 学習再開時に保存するデータ読み込み位置。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataCursor {
    pub token_offset: usize,
    pub epoch: usize,
}

impl Default for DataCursor {
    fn default() -> Self {
        Self {
            token_offset: 0,
            epoch: 0,
        }
    }
}

/// トークン列 (`u16`) を整合性ハッシュ付き `.ybin` バイナリとして書き出す。
pub fn write_ybin(path: impl AsRef<Path>, tokens: &[u16]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;

    let raw_bytes: &[u8] = bytemuck::cast_slice(tokens);
    let mut hasher = Sha256::new();
    hasher.update(raw_bytes);
    let digest = hasher.finalize();

    file.write_all(MAGIC)?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&(tokens.len() as u64).to_le_bytes())?;
    file.write_all(&digest)?;
    file.write_all(raw_bytes)?;
    file.sync_all()?;
    Ok(())
}

/// `memmap2` を用いた `.ybin` ゼロコピーリーダー。
pub struct MmapTokenDataset {
    mmap: Mmap,
    num_tokens: usize,
}

impl MmapTokenDataset {
    pub fn open(path: impl AsRef<Path>, verify_hash: bool) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: 読み取り専用でマッピングし、外部変更しない前提の学習コーパスファイル。
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ybin file smaller than header",
            ));
        }
        if &mmap[0..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ybin magic",
            ));
        }
        let ver = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if ver != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ybin version: {ver}"),
            ));
        }
        let num_tokens = u64::from_le_bytes(mmap[12..20].try_into().unwrap()) as usize;
        let expected_len = HEADER_LEN + num_tokens * std::mem::size_of::<u16>();
        if mmap.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ybin size mismatch: got {}, expected {}", mmap.len(), expected_len),
            ));
        }

        if verify_hash {
            let expected_hash = &mmap[20..52];
            let mut hasher = Sha256::new();
            hasher.update(&mmap[HEADER_LEN..]);
            let actual_hash = hasher.finalize();
            if actual_hash.as_slice() != expected_hash {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ybin payload SHA-256 mismatch",
                ));
            }
        }

        Ok(Self { mmap, num_tokens })
    }

    pub fn len(&self) -> usize {
        self.num_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.num_tokens == 0
    }

    /// 指定範囲のトークンをゼロコピー参照からコピー取得する。
    pub fn read_slice(&self, start: usize, len: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(len);
        let payload = &self.mmap[HEADER_LEN..];
        for i in 0..len {
            let idx = (start + i) % self.num_tokens;
            let off = idx * 2;
            out.push(u16::from_le_bytes([payload[off], payload[off + 1]]));
        }
        out
    }
}

/// 1 バッチ分の入力トークン `(x)` と教師トークン `(y)`。
#[derive(Debug, Clone)]
pub struct TokenBatch {
    pub inputs: Vec<i32>,
    pub targets: Vec<i32>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub next_cursor: DataCursor,
}

/// バックグラウンドスレッドで先読みを行う非同期プリフェッチデータローダー。
pub struct AsyncPrefetchLoader {
    rx: Receiver<TokenBatch>,
    _worker: JoinHandle<()>,
}

impl AsyncPrefetchLoader {
    pub fn spawn(
        path: impl AsRef<Path>,
        batch_size: usize,
        seq_len: usize,
        start_cursor: DataCursor,
        prefetch_depth: usize,
        max_batches: Option<usize>,
    ) -> io::Result<Self> {
        let dataset = MmapTokenDataset::open(path, true)?;
        let (tx, rx) = mpsc::sync_channel::<TokenBatch>(prefetch_depth.max(1));

        let worker = thread::spawn(move || {
            let mut cursor = start_cursor;
            let tokens_per_batch = batch_size * seq_len;
            let mut produced = 0usize;

            loop {
                if let Some(limit) = max_batches
                    && produced >= limit
                {
                    break;
                }

                let mut inputs = Vec::with_capacity(tokens_per_batch);
                let mut targets = Vec::with_capacity(tokens_per_batch);

                for _ in 0..batch_size {
                    let window = dataset.read_slice(cursor.token_offset, seq_len + 1);
                    for i in 0..seq_len {
                        inputs.push(window[i] as i32);
                        targets.push(window[i + 1] as i32);
                    }
                    let next_off = cursor.token_offset + seq_len;
                    if next_off >= dataset.len() {
                        cursor.epoch += 1;
                        cursor.token_offset = next_off % dataset.len();
                    } else {
                        cursor.token_offset = next_off;
                    }
                }

                let batch = TokenBatch {
                    inputs,
                    targets,
                    batch_size,
                    seq_len,
                    next_cursor: cursor,
                };
                if tx.send(batch).is_err() {
                    break;
                }
                produced += 1;
            }
        });

        Ok(Self {
            rx,
            _worker: worker,
        })
    }

    pub fn next_batch(&self) -> Option<TokenBatch> {
        self.rx.recv().ok()
    }
}

/// 簡易クレンジング（完全一致重複除去 + 基本 PII マスキング）。
pub fn deduplicate_and_clean(docs: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for doc in docs {
        let cleaned = mask_basic_pii(doc.trim());
        if cleaned.chars().count() < 8 {
            continue;
        }
        let mut hasher = Sha256::new();
        hasher.update(cleaned.as_bytes());
        let hash: [u8; 32] = hasher.finalize().into();
        if seen.insert(hash) {
            out.push(cleaned);
        }
    }
    out
}

/// メールアドレスおよび国内電話番号形式の簡易マスキング。
pub fn mask_basic_pii(text: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    for part in text.split(' ') {
        if part.contains('@') && part.contains('.') && part.len() >= 5 {
            tokens.push("[EMAIL]".to_string());
        } else if looks_like_phone(part) {
            tokens.push("[PHONE]".to_string());
        } else {
            tokens.push(part.to_string());
        }
    }
    tokens.join(" ")
}

fn looks_like_phone(s: &str) -> bool {
    let digits = s.chars().filter(|c| c.is_ascii_digit()).count();
    let allowed = s
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '-' | '(' | ')' | '+'));
    allowed && (10..=13).contains(&digits) && s.contains('-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ybin_mmap_and_async_prefetch() {
        let path = std::env::temp_dir().join("yakiniku_test_data.ybin");
        let tokens: Vec<u16> = (0..1024).map(|i| (i % 200) as u16).collect();
        write_ybin(&path, &tokens).unwrap();

        let ds = MmapTokenDataset::open(&path, true).unwrap();
        assert_eq!(ds.len(), 1024);

        let loader = AsyncPrefetchLoader::spawn(&path, 2, 16, DataCursor::default(), 2, Some(3))
            .unwrap();
        let b1 = loader.next_batch().unwrap();
        assert_eq!(b1.inputs.len(), 32);
        assert_eq!(b1.targets[0], b1.inputs[1]);
        assert_eq!(b1.next_cursor.token_offset, 32);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_dedup_and_pii() {
        let docs = vec![
            "連絡先は test@example.com または 090-1234-5678 です。".to_string(),
            "連絡先は test@example.com または 090-1234-5678 です。".to_string(),
        ];
        let cleaned = deduplicate_and_clean(&docs);
        assert_eq!(cleaned.len(), 1);
        assert!(cleaned[0].contains("[EMAIL]"));
        assert!(cleaned[0].contains("[PHONE]"));
    }
}
