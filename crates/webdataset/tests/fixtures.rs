mod common;

#[test]
fn python_sample_fixture_is_available() {
    let sample = common::python_testdata_path("sample.tgz");

    assert!(sample.is_file(), "expected fixture at {sample:?}");
}
