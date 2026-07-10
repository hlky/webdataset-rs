use webdataset::{DType, Result, Tensor, decode_tenbin, encode_tenbin};

const TENBIN_MAGIC: &[u8; 8] = b"~TenBin~";
const TENBIN_CHUNK_ALIGNMENT: usize = 64;
const TENBIN_CHUNK_PREFIX: usize = 16;

#[test]
fn tenbin_chunks_are_length_prefixed_and_payload_padded() -> Result<()> {
    let tensors = [0usize, 1, 63, 64, 65]
        .into_iter()
        .map(|len| {
            Tensor::new(
                DType::Uint8,
                [u64::try_from(len).expect("test length fits u64")],
                bytes(len),
                format!("n{len}"),
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let encoded = encode_tenbin(&tensors)?;
    let chunks = parse_chunks(&encoded);

    assert_eq!(chunks.len(), tensors.len() * 2);
    for (index, tensor) in tensors.iter().enumerate() {
        let data_chunk = &chunks[index * 2 + 1];

        assert_eq!(data_chunk.payload_len, tensor.data().len());
        assert_eq!(data_chunk.payload, tensor.data());
        assert!(
            data_chunk.padding.iter().all(|&byte| byte == 0),
            "data chunk padding must be zero-filled for payload length {}",
            tensor.data().len()
        );
        assert_eq!(
            data_chunk.next_offset - data_chunk.offset,
            TENBIN_CHUNK_PREFIX + rounded_to_tenbin_alignment(tensor.data().len())
        );
    }

    assert_eq!(decode_tenbin(&encoded)?, tensors);
    Ok(())
}

#[derive(Debug)]
struct ParsedChunk<'a> {
    offset: usize,
    next_offset: usize,
    payload_len: usize,
    payload: &'a [u8],
    padding: &'a [u8],
}

fn parse_chunks(encoded: &[u8]) -> Vec<ParsedChunk<'_>> {
    let mut chunks = Vec::new();
    let mut offset = 0usize;

    while offset < encoded.len() {
        assert!(
            encoded.len() - offset >= TENBIN_CHUNK_PREFIX,
            "truncated TenBin chunk header at byte {offset}"
        );
        assert_eq!(&encoded[offset..offset + 8], TENBIN_MAGIC);

        let mut length_bytes = [0u8; 8];
        length_bytes.copy_from_slice(&encoded[offset + 8..offset + TENBIN_CHUNK_PREFIX]);
        let payload_len =
            usize::try_from(i64::from_ne_bytes(length_bytes)).expect("non-negative chunk length");
        let payload_start = offset + TENBIN_CHUNK_PREFIX;
        let padded_len = rounded_to_tenbin_alignment(payload_len);
        let payload_end = payload_start + payload_len;
        let next_offset = payload_start + padded_len;

        assert!(
            encoded.len() >= next_offset,
            "truncated TenBin chunk payload at byte {payload_start}"
        );
        chunks.push(ParsedChunk {
            offset,
            next_offset,
            payload_len,
            payload: &encoded[payload_start..payload_end],
            padding: &encoded[payload_end..next_offset],
        });
        offset = next_offset;
    }

    chunks
}

fn rounded_to_tenbin_alignment(len: usize) -> usize {
    TENBIN_CHUNK_ALIGNMENT * len.div_ceil(TENBIN_CHUNK_ALIGNMENT)
}

fn bytes(len: usize) -> Vec<u8> {
    (0..len)
        .map(|value| u8::try_from(value % 251).expect("value is less than 251"))
        .collect()
}
