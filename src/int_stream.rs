//! Self-contained `u32` stream wrapper around `pivco`'s `Pow2-Bin + PIVCO` integer codec.

use pivco::{
    BlockReader, DecodeWorkspace, FormatFeatures, IntTree, PivcoOptions, Validity,
    encode_primitive_slice,
};

/// Encodes a `u32` slice into a self-contained byte buffer using `Pow2-Bin + PIVCO`.
pub fn encode_u32_stream(values: &[u32], opts: PivcoOptions) -> Vec<u8> {
    let mut out = Vec::new();
    encode_u32_stream_into(values, opts, &mut out);
    out
}

/// Encodes a `u32` slice into `out` (appended).
pub fn encode_u32_stream_into(values: &[u32], opts: PivcoOptions, out: &mut Vec<u8>) {
    let enc = encode_primitive_slice(values, false, Validity::AllValid, opts)
        .expect("pivco integer encode failed");
    let tree_bytes = enc.tree.tree().to_bytes();

    // Layout:
    //   len: u32
    //   block_shift: u8
    //   last_block_len: u16
    //   features: u64
    //   tree_len: u32
    //   headers_words: u32
    //   payload_len: u32
    //   raw_words: u32
    //   tree bytes
    //   block_headers (u32 LE)
    //   tree_payload
    //   raw_bits (u64 LE)
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    out.push(enc.block_shift);
    out.extend_from_slice(&enc.last_block_len.to_le_bytes());
    out.extend_from_slice(&enc.features.bits().to_le_bytes());
    out.extend_from_slice(&(tree_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(enc.block_headers.len() as u32).to_le_bytes());
    out.extend_from_slice(&(enc.tree_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(enc.raw_bits.len() as u32).to_le_bytes());

    out.extend_from_slice(&tree_bytes);
    for &w in &enc.block_headers {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&enc.tree_payload);
    for &w in &enc.raw_bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Decodes a `u32` stream written by [`encode_u32_stream_into`] into `out`.
pub fn decode_u32_stream_into(src: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
    if src.len() < 31 {
        return Err("truncated u32 stream header".into());
    }
    let len = u32::from_le_bytes(src[0..4].try_into().unwrap()) as usize;
    let block_shift = src[4];
    let last_block_len = u16::from_le_bytes(src[5..7].try_into().unwrap());
    let features_bits = u64::from_le_bytes(src[7..15].try_into().unwrap());
    let tree_len = u32::from_le_bytes(src[15..19].try_into().unwrap()) as usize;
    let headers_words = u32::from_le_bytes(src[19..23].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(src[23..27].try_into().unwrap()) as usize;
    let raw_words = u32::from_le_bytes(src[27..31].try_into().unwrap()) as usize;

    out.clear();
    if len == 0 {
        return Ok(());
    }

    let mut pos = 31;
    let tree_bytes = src
        .get(pos..pos + tree_len)
        .ok_or("truncated tree bytes")?;
    pos += tree_len;

    let headers_bytes = src
        .get(pos..pos + headers_words * 4)
        .ok_or("truncated block headers")?;
    pos += headers_words * 4;

    let tree_payload = src
        .get(pos..pos + payload_len)
        .ok_or("truncated tree payload")?;
    pos += payload_len;

    let raw_bytes = src
        .get(pos..pos + raw_words * 8)
        .ok_or("truncated raw bits")?;

    let _features =
        FormatFeatures::from_bits(features_bits).map_err(|e| format!("invalid features: {e}"))?;
    let tree = IntTree::from_bytes(tree_bytes).map_err(|e| format!("invalid tree: {e}"))?;

    let reader = BlockReader {
        tree: &tree,
        headers_bytes,
        tree_payload,
        raw_bits: raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift,
        offset: 0,
        len,
        last_block_len,
    };

    out.reserve(len);
    let block_size = 1usize << block_shift;
    let mut ws = DecodeWorkspace::for_tree(tree.tree(), block_size);
    let num_blocks = reader.num_blocks();
    let spare = &mut out.spare_capacity_mut()[..len];
    let mut dst_pos = 0usize;
    for b in 0..num_blocks {
        let blen = reader.block_len(b);
        reader
            .decode_range_into(
                b,
                0,
                blen,
                &mut ws,
                &mut spare[dst_pos..dst_pos + blen],
                |v| v as u32,
            )
            .map_err(|e| format!("decode_range_into failed: {e}"))?;
        dst_pos += blen;
    }
    unsafe {
        out.set_len(len);
    }
    Ok(())
}

/// Decodes a `u32` stream into a newly allocated `Vec<u32>`.
pub fn decode_u32_stream(src: &[u8]) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    decode_u32_stream_into(src, &mut out)?;
    Ok(out)
}
