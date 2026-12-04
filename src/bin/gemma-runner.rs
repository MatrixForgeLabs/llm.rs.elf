//! Hosted Gemma text generation and token-ID parity entry points.

use bare_metal_llm_kernel::{
    gemma::Session, gemma_tokenizer::Tokenizer, gguf::Model, llama::greedy,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    let entry = Instant::now();
    let mut args = std::env::args().skip(1);
    let usage = "usage: gemma-runner MODEL [--encode PROMPT | [--benchmark] TOKEN_LIMIT (--prompt PROMPT | PROMPT_ID ...)]";
    let path = args.next().ok_or(usage)?;
    let mode = args.next().ok_or(usage)?;
    let benchmark = mode == "--benchmark";
    let mode = if benchmark {
        args.next().ok_or(usage)?
    } else {
        mode
    };

    #[cfg(target_os = "linux")]
    let bytes = {
        let file = std::fs::File::open(path)?;
        // The runner requires an immutable input file throughout inference.
        unsafe { memmap2::Mmap::map(&file)? }
    };
    #[cfg(not(target_os = "linux"))]
    let bytes = std::fs::read(path)?;
    let model = Model::parse(&bytes).map_err(|err| format!("GGUF: {err:?}"))?;
    let model_ready = entry.elapsed();
    let tokenizer = Tokenizer::new(&model).map_err(|err| format!("tokenizer: {err:?}"))?;
    let encode = |prompt| {
        tokenizer
            .encode_chat(prompt)
            .map_err(|err| format!("prompt: {err:?}"))
    };
    if mode == "--encode" {
        for id in encode(&args.next().ok_or(usage)?)? {
            println!("{id}");
        }
        return Ok(());
    }
    let limit: usize = mode.parse()?;
    let first = args.next().ok_or(usage)?;
    let text = first == "--prompt";
    let tokens = if text {
        encode(&args.next().ok_or(usage)?)?
    } else {
        std::iter::once(first)
            .chain(args)
            .map(|value| value.parse())
            .collect::<Result<_, _>>()?
    };
    let (&last, prefix) = tokens.split_last().ok_or(usage)?;
    let capacity = tokens
        .len()
        .checked_add(limit)
        .filter(|&n| n <= 512)
        .ok_or("prompt and output must fit in 512 tokens")?;
    if limit == 0 {
        return Err("output limit must be positive".into());
    }

    let model_error = |err| format!("Gemma: {err:?}");
    let capacity = if benchmark {
        if capacity > 128 {
            return Err("benchmark context is 128 positions".into());
        }
        128
    } else {
        capacity
    };
    let mut session = Session::new(&model, capacity).map_err(model_error)?;
    let session_ready = entry.elapsed();
    let prefill_start = Instant::now();
    for &token in prefix {
        session.prefill(token).map_err(model_error)?;
    }
    let prefix_time = prefill_start.elapsed();
    let mut input = last;
    let mut output = Vec::new();
    let mut first_token = None;
    let mut last_token = None;
    let mut visible = 0;
    for _ in 0..limit {
        let token = greedy(session.step(input).map_err(model_error)?).ok_or("invalid logits")?;
        if !text {
            println!("{token}");
        }
        if tokenizer.is_stop(token) {
            break;
        }
        let stamp = prefill_start.elapsed();
        first_token.get_or_insert(stamp);
        last_token = Some(stamp);
        visible += 1;
        if text {
            tokenizer
                .append_piece(token, &mut output)
                .map_err(|err| format!("piece: {err:?}"))?;
        }
        input = token;
    }
    if text {
        println!("{}", String::from_utf8_lossy(&output));
    }
    if benchmark {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        let decode = first_token
            .zip(last_token)
            .filter(|_| visible > 1)
            .map(|(first, last)| ms(last - first));
        let rss_kib = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                status.lines().find_map(|line| {
                    line.strip_prefix("VmHWM:")
                        .and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
                })
            });
        eprintln!(
            "benchmark context={capacity} prompt_tokens={} prefix_tokens={} output_tokens={visible} gguf_parse_ms={:.3} session_ready_ms={:.3} prefix_ms={:.3} ttft_ms={:.3} decode_ms={:.3} peak_rss_kib={}",
            tokens.len(),
            prefix.len(),
            ms(model_ready),
            ms(session_ready),
            ms(prefix_time),
            first_token.map(ms).unwrap_or(-1.0),
            decode.unwrap_or(-1.0),
            rss_kib.unwrap_or(0)
        );
    }
    Ok(())
}
