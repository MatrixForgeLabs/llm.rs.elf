use std::io::{self, BufRead, Write};

use bare_metal_llm_kernel::chat::{Chat, Event, REPLY_TOKENS, encode_turn};
use bare_metal_llm_kernel::tokenizer::Tokenizer;
use bare_metal_llm_kernel::zappm::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: chat-runner MODEL [TOKEN_LIMIT | --encode PROMPT]")?;
    let mode = args.next();
    let bytes = std::fs::read(path)?;
    let model = Model::parse(&bytes).map_err(|e| format!("model: {e:?}"))?;
    if mode.as_deref() == Some("--encode") {
        let mut tokens = [0; 128];
        let message = args.next().ok_or("missing prompt")?;
        let tokenizer = Tokenizer::new(&model).map_err(|e| format!("tokenizer: {e:?}"))?;
        let length = encode_turn(tokenizer, true, &message, &mut tokens)
            .map_err(|e| format!("tokenizer: {e:?}"))?;
        for (i, id) in tokens[..length].iter().enumerate() {
            if i != 0 {
                print!(" ");
            }
            print!("{id}");
        }
        println!();
        return Ok(());
    }
    let limit = mode
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(REPLY_TOKENS);
    let mut chat = Chat::new(&model).map_err(|e| format!("chat: {e:?}"))?;
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let message = line?;
        if message == "/reset" {
            chat.reset();
            continue;
        }
        let result = chat.reply(&message, limit, |event| {
            if let Event::Piece(_, bytes) = event {
                for &byte in bytes {
                    if (byte >= 32 && byte != 127 || byte == b'\n' || byte == b'\t')
                        && output.write_all(&[byte]).is_err()
                    {
                        return false;
                    }
                }
                return output.flush().is_ok();
            }
            true
        });
        writeln!(output)?;
        eprintln!("{result:?}");
    }
    Ok(())
}
