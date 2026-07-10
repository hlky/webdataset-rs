#![cfg(feature = "gzip")]

mod common;

use webdataset::{Suffix, read_samples};

#[test]
fn reads_python_sample_tgz_with_raw_key_parity() {
    let sample_tgz = common::python_testdata_path("sample.tgz");
    let samples = read_samples(sample_tgz.to_string_lossy()).expect("sample.tgz should read");

    assert_eq!(samples.len(), 90);
    assert_eq!(samples.first().expect("first sample").key().as_str(), "10");
    assert_eq!(samples.last().expect("last sample").key().as_str(), "99");

    let cls = Suffix::new("cls").expect("valid suffix");
    let png = Suffix::new("png").expect("valid suffix");
    for sample in samples {
        let suffixes = sample
            .suffixes()
            .map(ToString::to_string)
            .collect::<Vec<_>>();

        assert_eq!(suffixes, ["cls", "png"]);
        assert!(sample.field(&cls).is_some());
        assert!(sample.field(&png).is_some());
    }
}
