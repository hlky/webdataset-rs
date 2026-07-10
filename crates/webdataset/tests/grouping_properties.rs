use std::io::{Cursor, Write as _};

use webdataset::{Result, Suffix, read_samples_from_reader};

#[test]
fn grouping_preserves_key_boundaries_and_suffix_rules() -> Result<()> {
    let tar = tar_bytes([
        ("nested/sample.name.JPG", b"image".as_slice()),
        ("nested/sample.CLS", b"7".as_slice()),
        ("other.JSON", br#"{"ok":true}"#.as_slice()),
        ("nested/sample.TXT", b"late".as_slice()),
    ])?;

    let samples = read_samples_from_reader(Cursor::new(tar), "memory.tar")?;
    let suffix_name_jpg = Suffix::new("name.jpg")?;
    let suffix_cls = Suffix::new("cls")?;
    let suffix_json = Suffix::new("json")?;
    let suffix_txt = Suffix::new("txt")?;

    assert_eq!(samples.len(), 3);
    assert_eq!(samples[0].key().as_str(), "nested/sample");
    assert_eq!(
        samples[0]
            .suffixes()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        ["cls", "name.jpg"]
    );
    assert_eq!(
        samples[0].field(&suffix_name_jpg),
        Some(b"image".as_slice())
    );
    assert_eq!(samples[0].field(&suffix_cls), Some(b"7".as_slice()));

    assert_eq!(samples[1].key().as_str(), "other");
    assert_eq!(
        samples[1].field(&suffix_json),
        Some(br#"{"ok":true}"#.as_slice())
    );

    assert_eq!(samples[2].key().as_str(), "nested/sample");
    assert_eq!(samples[2].field(&suffix_txt), Some(b"late".as_slice()));
    Ok(())
}

#[test]
fn grouping_rejects_duplicate_suffixes_after_lowercasing() -> Result<()> {
    let tar = tar_bytes([
        ("sample.JPG", b"upper".as_slice()),
        ("sample.jpg", b"lower".as_slice()),
    ])?;

    let error = read_samples_from_reader(Cursor::new(tar), "memory.tar")
        .expect_err("case-insensitive duplicate suffix should fail");

    assert!(error.to_string().contains("duplicate suffix `jpg`"));
    Ok(())
}

fn tar_bytes<'a>(entries: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> Result<Vec<u8>> {
    let mut archive = tar::Builder::new(Vec::new());
    for (name, data) in entries {
        let mut header = tar::Header::new_ustar();
        header
            .set_path(name)
            .map_err(|source| webdataset::Error::io("setting tar entry path", source))?;
        header.set_size(u64::try_from(data.len()).expect("test payload fits u64"));
        header.set_mode(0o444);
        header.set_mtime(0);
        header.set_cksum();
        archive
            .append(&header, data)
            .map_err(|source| webdataset::Error::io("writing tar entry", source))?;
    }
    archive
        .finish()
        .map_err(|source| webdataset::Error::io("finishing tar", source))?;

    let mut output = archive
        .into_inner()
        .map_err(|source| webdataset::Error::io("extracting tar bytes", source))?;
    output
        .flush()
        .map_err(|source| webdataset::Error::io("flushing tar bytes", source))?;
    Ok(output)
}
