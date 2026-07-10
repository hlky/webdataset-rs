mod common;

#[cfg(any(feature = "bzip2", feature = "gzip", feature = "xz"))]
use std::fs;
#[cfg(any(feature = "bzip2", feature = "gzip", feature = "xz"))]
use std::path::Path;

use webdataset::TarWriter;
#[cfg(any(feature = "bzip2", feature = "gzip", feature = "xz"))]
use webdataset::{Compression, Result, Suffix, WriteSample, read_samples};

#[cfg(feature = "gzip")]
#[test]
fn tar_writer_round_trips_gzip_auto_compression_suffixes() -> Result<()> {
    for extension in ["tgz", "tar.gz", "gz"] {
        let path = common::temp_path("webdataset-rs-gzip", extension);

        write_sample(&path, Compression::Auto)?;
        assert_sample_round_trip(&path)?;

        fs::remove_file(&path).expect("remove temp gzip tar");
    }

    Ok(())
}

#[cfg(not(feature = "gzip"))]
#[test]
fn gzip_auto_compression_requires_feature() {
    for extension in ["tgz", "tar.gz", "gz"] {
        let path = common::temp_path("webdataset-rs-gzip-disabled", extension);
        let error = TarWriter::builder(&path)
            .build()
            .expect_err("gzip feature should be required");

        assert!(error.to_string().contains("gzip"));
    }
}

#[cfg(feature = "bzip2")]
#[test]
fn tar_writer_round_trips_bzip2_auto_compression_suffixes() -> Result<()> {
    for extension in ["tbz", "tbz2", "tar.bz2", "bz2"] {
        let path = common::temp_path("webdataset-rs-bzip2", extension);

        write_sample(&path, Compression::Auto)?;
        assert_sample_round_trip(&path)?;

        fs::remove_file(&path).expect("remove temp bzip2 tar");
    }
    Ok(())
}

#[cfg(not(feature = "bzip2"))]
#[test]
fn bzip2_auto_compression_requires_feature() {
    for extension in ["tbz", "tbz2", "tar.bz2", "bz2"] {
        let path = common::temp_path("webdataset-rs-bzip2-disabled", extension);
        let error = TarWriter::builder(&path)
            .build()
            .expect_err("bzip2 feature should be required");

        assert!(error.to_string().contains("bzip2"));
    }
}

#[cfg(feature = "xz")]
#[test]
fn tar_writer_round_trips_xz_auto_compression_suffixes() -> Result<()> {
    for extension in ["txz", "tar.xz", "xz"] {
        let path = common::temp_path("webdataset-rs-xz", extension);

        write_sample(&path, Compression::Auto)?;
        assert_sample_round_trip(&path)?;

        fs::remove_file(&path).expect("remove temp xz tar");
    }
    Ok(())
}

#[cfg(not(feature = "xz"))]
#[test]
fn xz_auto_compression_requires_feature() {
    for extension in ["txz", "tar.xz", "xz"] {
        let path = common::temp_path("webdataset-rs-xz-disabled", extension);
        let error = TarWriter::builder(&path)
            .build()
            .expect_err("xz feature should be required");

        assert!(error.to_string().contains("xz"));
    }
}

#[cfg(any(feature = "bzip2", feature = "gzip", feature = "xz"))]
fn write_sample(path: &Path, compression: Compression) -> Result<()> {
    let mut sample = WriteSample::new("compressed")?;
    sample.insert("txt", "hello compressed shard")?;
    sample.insert("cls", "7")?;

    let mut writer = TarWriter::builder(path)
        .compression(compression)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()
}

#[cfg(any(feature = "bzip2", feature = "gzip", feature = "xz"))]
fn assert_sample_round_trip(path: &Path) -> Result<()> {
    let samples = read_samples(path.to_string_lossy())?;
    let text = Suffix::new("txt")?;
    let class = Suffix::new("cls")?;

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "compressed");
    assert_eq!(
        samples[0].field(&text),
        Some(&b"hello compressed shard"[..])
    );
    assert_eq!(samples[0].field(&class), Some(&b"7"[..]));

    Ok(())
}
