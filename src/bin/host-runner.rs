use std::error::Error as StdError;
use std::io::{self, BufWriter, Write};

use bare_metal_llm_kernel::{
    llama::{Session, greedy},
    zappm::Model,
};

fn row(
    out: &mut impl Write,
    label: &str,
    position: usize,
    index: usize,
    values: &[f32],
) -> io::Result<()> {
    write!(out, "{label}\t{position}\t{index}")?;
    for value in values {
        write!(out, "\t{value}")?;
    }
    writeln!(out)
}

fn main() -> Result<(), Box<dyn StdError>> {
    let mut args = std::env::args().skip(1).peekable();
    let trace = args.next_if_eq("--trace").is_some();
    let path = args
        .next()
        .ok_or("usage: host-runner [--trace] MODEL TOKEN_ID ...")?;
    let tokens = args
        .map(|value| value.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let bytes = std::fs::read(path)?;
    let model = Model::parse(&bytes).map_err(|e| format!("model: {e:?}"))?;
    let mut session = Session::new(&model, tokens.len()).map_err(|e| format!("session: {e:?}"))?;
    let mut out = BufWriter::new(io::stdout().lock());
    for (position, token) in tokens.into_iter().enumerate() {
        let mut io_status = Ok(());
        let logits = session
            .step_traced(token, |layer, hidden| {
                if trace && io_status.is_ok() {
                    io_status = row(&mut out, "layer", position, layer, hidden);
                }
            })
            .map_err(|e| format!("step {position}: {e:?}"))?;
        io_status?;
        let next = greedy(logits).ok_or("invalid logits")?;
        if trace {
            row(&mut out, "logits", position, next, logits)?;
        } else {
            writeln!(out, "{position}\t{token}\t{next}")?;
        }
    }
    out.flush()?;
    Ok(())
}
