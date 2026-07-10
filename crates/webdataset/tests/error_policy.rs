use std::io;

use webdataset::{Error, ErrorPolicy, Result, handle_errors_with};

#[test]
fn handle_errors_with_logs_and_skips_errors() {
    let items: Vec<Result<i32>> = vec![
        Ok(1),
        Err(test_error("first")),
        Ok(2),
        Err(test_error("second")),
    ];
    let mut logged = Vec::new();

    let handled = handle_errors_with(items, ErrorPolicy::SkipErrors, |error| {
        logged.push(error.to_string());
    })
    .collect::<Result<Vec<_>>>()
    .expect("logged errors should be skipped");

    assert_eq!(handled, [1, 2]);
    assert_eq!(logged, ["test error: first", "test error: second"]);
}

#[test]
fn handle_errors_with_logs_before_stopping() {
    let items: Vec<Result<i32>> = vec![Ok(1), Err(test_error("bad")), Ok(2)];
    let mut logged = Vec::new();

    let mut handled = handle_errors_with(items, ErrorPolicy::StopOnError, |error| {
        logged.push(error.to_string());
    });

    assert_eq!(
        handled.next().expect("first item exists").expect("ok item"),
        1
    );
    let error = handled
        .next()
        .expect("error should be yielded")
        .expect_err("stop policy yields the error");
    assert_eq!(error.to_string(), "test error: bad");
    assert!(handled.next().is_none());
    drop(handled);
    assert_eq!(logged, ["test error: bad"]);
}

fn test_error(message: &'static str) -> Error {
    Error::io("test error", io::Error::other(message))
}
