use webdataset::{Result, expand_urls, url_to_cache_name};

#[test]
fn brace_expansion_handles_cartesian_and_stepped_ranges() -> Result<()> {
    let expanded = expand_urls("split-{train,val}/shard-{0004..0000..2}.tar")?;

    assert_eq!(
        expanded,
        [
            "split-train/shard-0004.tar",
            "split-train/shard-0002.tar",
            "split-train/shard-0000.tar",
            "split-val/shard-0004.tar",
            "split-val/shard-0002.tar",
            "split-val/shard-0000.tar",
        ]
    );
    Ok(())
}

#[test]
fn url_cache_names_ignore_authority_for_common_remote_schemes() {
    for scheme in ["http", "https", "ftp", "ftps", "gs", "s3", "ais"] {
        let url = format!("{scheme}://bucket.example/datasets/train/shard-000.tar");

        assert_eq!(
            url_to_cache_name(&url, 1),
            "train/shard-000.tar",
            "cache name should use path components for {scheme}"
        );
    }
}

#[test]
fn unknown_url_cache_names_are_filesystem_safe_and_bounded() {
    let long_unknown_url = format!("custom+scheme://host/{}", "segment/".repeat(40));
    let cache_name = url_to_cache_name(long_unknown_url, 0);

    assert!(cache_name.len() <= 128);
    assert!(!cache_name.contains('/'));
    assert!(!cache_name.contains(':'));
    assert!(cache_name.contains("%2F"));
}
