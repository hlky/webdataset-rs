//! URL-list expansion utilities.

use std::env;

use crate::{Error, Result};

const ENV_LIMIT: usize = 10;
const EMPTY_BRACE: &str = "brace expression must contain at least one option";
const MISSING_BRACE: &str = "opening brace has no matching closing brace";
const ZERO_STEP: &str = "numeric range step must not be zero";

/// Expands a `WebDataset` URL pattern into concrete shard URLs.
///
/// The expansion matches the common Python behavior: split on `::`, substitute
/// `${NAME}` from `WDS_NAME`, and recursively expand brace ranges or option
/// sets.
///
/// # Errors
///
/// Returns [`Error::MissingEnvironment`] when a `${NAME}` reference has no
/// matching `WDS_NAME` variable. Returns [`Error::InvalidBrace`] when a brace
/// range is malformed.
pub fn expand_urls(urls: impl AsRef<str>) -> Result<Vec<String>> {
    let mut expanded = Vec::new();

    for part in urls.as_ref().split("::") {
        let substituted = substitute_environment(part)?;
        expanded.extend(expand_braces(&substituted)?);
    }

    Ok(expanded)
}

fn substitute_environment(input: &str) -> Result<String> {
    substitute_environment_with(input, |name| env::var(name).ok())
}

fn substitute_environment_with(
    input: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<String> {
    let mut current = input.to_owned();

    for _ in 0..ENV_LIMIT {
        let (next, changed) = substitute_environment_once(&current, &lookup)?;
        current = next;

        if !changed {
            break;
        }
    }

    Ok(current)
}

fn substitute_environment_once(
    input: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<(String, bool)> {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    let mut changed = false;

    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];

        let Some(end) = after_open.find('}') else {
            output.push_str(&rest[start..]);
            return Ok((output, changed));
        };

        let name = &after_open[..end];
        if is_environment_name(name) {
            let env_name = format!("WDS_{name}");
            let value =
                lookup(&env_name).ok_or_else(|| Error::missing_environment(env_name.clone()))?;
            output.push_str(&value);
            changed = true;
            rest = &after_open[end + 1..];
        } else {
            output.push_str(&rest[start..start + end + 3]);
            rest = &after_open[end + 1..];
        }
    }

    output.push_str(rest);
    Ok((output, changed))
}

fn is_environment_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn expand_braces(pattern: &str) -> Result<Vec<String>> {
    let Some((open, close)) = find_brace(pattern)? else {
        return Ok(vec![pattern.to_owned()]);
    };

    let before = &pattern[..open];
    let expression = &pattern[open + 1..close];
    let after = &pattern[close + 1..];
    let options = brace_options(expression)?;
    let suffixes = expand_braces(after)?;

    let mut result = Vec::with_capacity(options.len() * suffixes.len());
    for option in &options {
        for suffix in &suffixes {
            result.push(format!("{before}{option}{suffix}"));
        }
    }

    Ok(result)
}

fn find_brace(pattern: &str) -> Result<Option<(usize, usize)>> {
    let Some(open) = pattern.find('{') else {
        return Ok(None);
    };

    let mut depth = 0usize;
    for (offset, ch) in pattern[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(Some((open, open + offset)));
                }
            }
            _ => {}
        }
    }

    Err(Error::invalid_brace(pattern, MISSING_BRACE))
}

fn brace_options(expression: &str) -> Result<Vec<String>> {
    if expression.is_empty() {
        return Err(Error::invalid_brace(expression, EMPTY_BRACE));
    }

    if let Some(range) = numeric_range(expression)? {
        return Ok(range);
    }

    let options = split_top_level(expression, ',');
    if options.len() > 1 {
        return Ok(options.into_iter().map(ToOwned::to_owned).collect());
    }

    Ok(vec![format!("{{{expression}}}")])
}

fn numeric_range(expression: &str) -> Result<Option<Vec<String>>> {
    let parts = split_top_level_string(expression, "..");
    if !(2..=3).contains(&parts.len()) {
        return Ok(None);
    }

    let Ok(start) = parts[0].parse::<isize>() else {
        return Ok(None);
    };
    let Ok(end) = parts[1].parse::<isize>() else {
        return Ok(None);
    };

    let step = if parts.len() == 3 {
        parts[2]
            .parse::<isize>()
            .map_err(|_source| Error::invalid_brace(expression, "range step must be an integer"))?
    } else if start <= end {
        1
    } else {
        -1
    };

    if step == 0 {
        return Err(Error::invalid_brace(expression, ZERO_STEP));
    }

    let step = if start <= end {
        step.abs()
    } else {
        -step.abs()
    };
    let width = range_width(parts[0], parts[1]);
    let padded = parts[0].starts_with('0') || parts[1].starts_with('0');
    let mut values = Vec::new();
    let mut current = start;

    if step > 0 {
        while current <= end {
            values.push(format_range_value(current, width, padded));
            current += step;
        }
    } else {
        while current >= end {
            values.push(format_range_value(current, width, padded));
            current += step;
        }
    }

    Ok(Some(values))
}

fn range_width(start: &str, end: &str) -> usize {
    start
        .trim_start_matches('-')
        .len()
        .max(end.trim_start_matches('-').len())
}

fn format_range_value(value: isize, width: usize, padded: bool) -> String {
    if !padded {
        return value.to_string();
    }

    if value < 0 {
        format!("-{:0width$}", value.abs(), width = width)
    } else {
        format!("{value:0width$}")
    }
}

fn split_top_level(input: &str, delimiter: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;

    for (index, ch) in input.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if ch == delimiter && depth == 0 => {
                parts.push(&input[start..index]);
                start = index + ch.len_utf8();
            }
            _ => {}
        }
    }

    parts.push(&input[start..]);
    parts
}

fn split_top_level_string<'a>(input: &'a str, delimiter: &str) -> Vec<&'a str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut index = 0usize;

    while index < input.len() {
        let Some(ch) = input[index..].chars().next() else {
            break;
        };

        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 && input[index..].starts_with(delimiter) => {
                parts.push(&input[start..index]);
                index += delimiter.len();
                start = index;
                continue;
            }
            _ => {}
        }

        index += ch.len_utf8();
    }

    parts.push(&input[start..]);
    parts
}

#[cfg(test)]
mod tests {
    use super::{expand_urls, substitute_environment_with};

    #[test]
    fn expands_numeric_braces_with_padding() {
        let urls = expand_urls("shard-{000001..000003}.tar").expect("valid pattern");

        assert_eq!(
            urls,
            ["shard-000001.tar", "shard-000002.tar", "shard-000003.tar"]
        );
    }

    #[test]
    fn expands_url_lists() {
        let urls = expand_urls("a.tar::b.tar").expect("valid URL list");

        assert_eq!(urls, ["a.tar", "b.tar"]);
    }

    #[test]
    fn substitutes_wds_environment_variables() {
        let expanded = substitute_environment_with("${TESTDATA}/sample.tgz", |name| {
            (name == "WDS_TESTDATA").then(|| "testdata".to_owned())
        })
        .expect("valid environment reference");

        assert_eq!(expanded, "testdata/sample.tgz");
    }
}
