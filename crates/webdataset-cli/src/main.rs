use std::collections::{BTreeMap, btree_map::Entry};
use std::error::Error as StdError;
use std::fs;
use std::io::{self, ErrorKind, Write};
use std::path::{Component, Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use serde_json::json;
use webdataset::{
    Sample, SecurityOptions, StreamingOpen, TarReadOptions, TarWriter, WriteSample, base_plus_ext,
    read_samples_from_opened_stream_with_options,
};

type CliError = Box<dyn StdError>;
type CliResult<T> = std::result::Result<T, CliError>;

#[derive(Debug, Parser)]
#[command(
    name = "webdataset",
    about = "Inspect, validate, convert, and create WebDataset shards"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Summarize the samples and fields in a shard.
    Inspect(InspectArgs),
    /// Validate that one or more shards can be read.
    Validate(ValidateArgs),
    /// Copy samples from one shard into a new shard.
    Convert(ConvertArgs),
    /// Create a shard from a directory of key.suffix files.
    Create(CreateArgs),
}

#[derive(Debug, Args)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI switch structs naturally model independent flags as booleans"
)]
struct InspectArgs {
    /// Shard URL or local path to inspect.
    url: String,
    /// Emit a machine-readable JSON summary.
    #[arg(long)]
    json: bool,
    /// Include Python-style metadata entries.
    #[arg(long)]
    keep_meta: bool,
    /// Allow explicitly unsafe `pipe:` command inputs.
    #[arg(long)]
    allow_pipe: bool,
    /// Allow URL rewriting from `GOPEN_REWRITE`.
    #[arg(long)]
    allow_url_rewrite: bool,
    /// Limit the number of per-sample summaries.
    #[arg(long)]
    max_samples: Option<usize>,
}

#[derive(Debug, Args)]
struct ValidateArgs {
    /// Shard URLs or local paths to validate.
    #[arg(required = true)]
    urls: Vec<String>,
    /// Include Python-style metadata entries.
    #[arg(long)]
    keep_meta: bool,
    /// Allow explicitly unsafe `pipe:` command inputs.
    #[arg(long)]
    allow_pipe: bool,
    /// Allow URL rewriting from `GOPEN_REWRITE`.
    #[arg(long)]
    allow_url_rewrite: bool,
}

#[derive(Debug, Args)]
struct ConvertArgs {
    /// Input shard URL or local path.
    input: String,
    /// Output shard path.
    output: PathBuf,
    /// Include and write Python-style metadata entries.
    #[arg(long)]
    keep_meta: bool,
    /// Allow explicitly unsafe `pipe:` command input.
    #[arg(long)]
    allow_pipe: bool,
    /// Allow URL rewriting from `GOPEN_REWRITE`.
    #[arg(long)]
    allow_url_rewrite: bool,
    /// Fixed tar entry modification time.
    #[arg(long)]
    mtime: Option<u64>,
}

#[derive(Debug, Args)]
struct CreateArgs {
    /// Directory containing WebDataset-style key.suffix files.
    input_dir: PathBuf,
    /// Output shard path.
    output: PathBuf,
    /// Include fields whose suffix starts with an underscore.
    #[arg(long)]
    keep_meta: bool,
    /// Fixed tar entry modification time.
    #[arg(long)]
    mtime: Option<u64>,
    /// Only read files directly under `INPUT_DIR`.
    #[arg(long = "no-recursive", default_value_t = true, action = clap::ArgAction::SetFalse)]
    recursive: bool,
}

fn main() -> CliResult<()> {
    match Cli::parse().command {
        Command::Inspect(args) => inspect(&args),
        Command::Validate(args) => validate(&args),
        Command::Convert(args) => convert(&args),
        Command::Create(args) => create(&args),
    }
}

fn inspect(args: &InspectArgs) -> CliResult<()> {
    let samples = read_url(
        &args.url,
        args.keep_meta,
        args.allow_pipe,
        args.allow_url_rewrite,
    )?;
    let summary = summarize_samples(&samples);

    if args.json {
        let shown = shown_samples(&samples, args.max_samples);
        let value = json!({
            "url": args.url,
            "samples": samples.len(),
            "fields": summary.fields,
            "bytes": summary.bytes,
            "suffixes": summary.suffixes,
            "shown_samples": shown,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        print_text_summary(&args.url, &samples, &summary, args.max_samples);
    }

    Ok(())
}

fn validate(args: &ValidateArgs) -> CliResult<()> {
    let mut failures = 0usize;
    for url in &args.urls {
        match read_url(url, args.keep_meta, args.allow_pipe, args.allow_url_rewrite) {
            Ok(samples) => println!("{url}: ok ({} samples)", samples.len()),
            Err(error) => {
                failures = failures.saturating_add(1);
                eprintln!("{url}: error: {error}");
            }
        }
    }

    if failures == 0 {
        Ok(())
    } else {
        Err(invalid_data(format!(
            "{failures} shard(s) failed validation"
        )))
    }
}

fn convert(args: &ConvertArgs) -> CliResult<()> {
    let samples = read_url(
        &args.input,
        args.keep_meta,
        args.allow_pipe,
        args.allow_url_rewrite,
    )?;
    let mut writer = build_writer(&args.output, args.keep_meta, args.mtime)?;
    for sample in &samples {
        writer.write_raw(sample)?;
    }
    writer.finish()?;

    write_status(
        &args.output,
        format_args!(
            "converted {} samples from {} to {}",
            samples.len(),
            args.input,
            args.output.display()
        ),
    )?;
    Ok(())
}

fn create(args: &CreateArgs) -> CliResult<()> {
    let samples = collect_samples_from_directory(&args.input_dir, args.recursive)?;
    if samples.is_empty() {
        return Err(invalid_input(format!(
            "no files found under {}",
            args.input_dir.display()
        )));
    }

    let mut writer = build_writer(&args.output, args.keep_meta, args.mtime)?;
    for sample in samples.values() {
        writer.write(sample)?;
    }
    writer.finish()?;

    write_status(
        &args.output,
        format_args!(
            "created {} with {} samples",
            args.output.display(),
            samples.len()
        ),
    )?;
    Ok(())
}

fn read_url(
    url: &str,
    keep_meta: bool,
    allow_pipe: bool,
    allow_url_rewrite: bool,
) -> CliResult<Vec<Sample>> {
    let options = TarReadOptions::new().skip_meta(!keep_meta);
    let opened = StreamingOpen::with_security(SecurityOptions {
        allow_pipe_commands: allow_pipe,
        allow_url_rewrites: allow_url_rewrite,
        ..SecurityOptions::default()
    })
    .open(url)?;
    Ok(read_samples_from_opened_stream_with_options(
        opened, options,
    )?)
}

fn build_writer(
    path: &Path,
    keep_meta: bool,
    mtime: Option<u64>,
) -> webdataset::Result<TarWriter<Box<dyn Write>>> {
    let mut builder = TarWriter::builder(path).keep_meta(keep_meta);
    if let Some(mtime) = mtime {
        builder = builder.mtime(mtime);
    }
    builder.build_boxed()
}

fn write_status(path: &Path, message: std::fmt::Arguments<'_>) -> io::Result<()> {
    if path == Path::new("-") {
        writeln!(io::stderr(), "{message}")
    } else {
        writeln!(io::stdout(), "{message}")
    }
}

#[derive(Debug)]
struct Summary {
    fields: usize,
    bytes: u64,
    suffixes: BTreeMap<String, usize>,
}

fn summarize_samples(samples: &[Sample]) -> Summary {
    let mut suffixes: BTreeMap<String, usize> = BTreeMap::new();
    let mut fields = 0usize;
    let mut bytes = 0u64;

    for sample in samples {
        for (suffix, data) in sample.fields() {
            fields = fields.saturating_add(1);
            bytes = bytes.saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
            suffixes
                .entry(suffix.as_str().to_owned())
                .and_modify(|count| *count = count.saturating_add(1))
                .or_insert(1usize);
        }
    }

    Summary {
        fields,
        bytes,
        suffixes,
    }
}

fn shown_samples(samples: &[Sample], max_samples: Option<usize>) -> Vec<serde_json::Value> {
    samples
        .iter()
        .take(max_samples.unwrap_or(samples.len()))
        .map(|sample| {
            let fields = sample
                .fields()
                .map(|(suffix, data)| {
                    json!({
                        "suffix": suffix.as_str(),
                        "bytes": data.len(),
                    })
                })
                .collect::<Vec<_>>();
            json!({
                "key": sample.key().as_str(),
                "url": sample.url(),
                "local_path": sample.local_path().map(|path| path.display().to_string()),
                "fields": fields,
            })
        })
        .collect()
}

fn print_text_summary(
    url: &str,
    samples: &[Sample],
    summary: &Summary,
    max_samples: Option<usize>,
) {
    println!("{url}");
    println!("  samples: {}", samples.len());
    println!("  fields: {}", summary.fields);
    println!("  bytes: {}", summary.bytes);
    println!("  suffixes: {}", suffix_summary(&summary.suffixes));

    let shown = max_samples.unwrap_or(samples.len()).min(samples.len());
    for sample in samples.iter().take(shown) {
        println!("  sample {} ({} fields)", sample.key(), sample.len());
        for (suffix, data) in sample.fields() {
            println!("    {}: {} bytes", suffix.as_str(), data.len());
        }
    }

    if shown < samples.len() {
        println!("  ... {} more samples", samples.len() - shown);
    }
}

fn suffix_summary(suffixes: &BTreeMap<String, usize>) -> String {
    if suffixes.is_empty() {
        return "-".to_owned();
    }

    suffixes
        .iter()
        .map(|(suffix, count)| format!("{suffix}:{count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn collect_samples_from_directory(
    input_dir: &Path,
    recursive: bool,
) -> CliResult<BTreeMap<String, WriteSample>> {
    if !input_dir.is_dir() {
        return Err(invalid_input(format!(
            "input path is not a directory: {}",
            input_dir.display()
        )));
    }

    let mut samples: BTreeMap<String, WriteSample> = BTreeMap::new();
    for path in collect_files(input_dir, recursive)? {
        let relative = path.strip_prefix(input_dir).map_err(|error| {
            invalid_input(format!(
                "failed to relativize {} against {}: {error}",
                path.display(),
                input_dir.display()
            ))
        })?;
        let entry_name = slash_path(relative)?;
        let Some((key, suffix)) = base_plus_ext(&entry_name)? else {
            return Err(invalid_input(format!(
                "input file does not contain a WebDataset suffix: {}",
                relative.display()
            )));
        };

        let key = key.as_str().to_owned();
        let suffix = suffix.as_str().to_owned();
        let data = fs::read(&path)?;

        match samples.entry(key.clone()) {
            Entry::Occupied(mut entry) => entry.get_mut().insert(&suffix, data)?,
            Entry::Vacant(entry) => {
                let mut sample = WriteSample::new(&key)?;
                sample.insert(&suffix, data)?;
                entry.insert(sample);
            }
        }
    }

    Ok(samples)
}

fn collect_files(input_dir: &Path, recursive: bool) -> CliResult<Vec<PathBuf>> {
    let mut files = Vec::new();
    collect_files_into(input_dir, recursive, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_files_into(dir: &Path, recursive: bool, files: &mut Vec<PathBuf>) -> CliResult<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            if recursive {
                collect_files_into(&entry.path(), recursive, files)?;
            }
        } else if file_type.is_file() {
            files.push(entry.path());
        }
    }

    Ok(())
}

fn slash_path(path: &Path) -> CliResult<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(invalid_input(format!(
                    "unsupported relative path: {}",
                    path.display()
                )));
            }
        }
    }

    if parts.is_empty() {
        Err(invalid_input("empty relative path"))
    } else {
        Ok(parts.join("/"))
    }
}

fn invalid_input(message: impl Into<String>) -> CliError {
    io::Error::new(ErrorKind::InvalidInput, message.into()).into()
}

fn invalid_data(message: impl Into<String>) -> CliError {
    io::Error::new(ErrorKind::InvalidData, message.into()).into()
}
