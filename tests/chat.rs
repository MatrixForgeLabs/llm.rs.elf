use bare_metal_llm_kernel::{
    chat::{Chat, Event, Finish},
    zappm::{Error, Model},
};

const WEIGHTS: &[u8] = include_bytes!("fixtures/tiny-chat.zappm");

fn reply(chat: &mut Chat<'_, '_>, prompt: &str) -> Result<Vec<u8>, Error> {
    let mut text = Vec::new();
    let finish = chat.reply(prompt, 16, |event| {
        if let Event::Piece(_, bytes) = event {
            text.extend_from_slice(bytes);
        }
        true
    })?;
    assert_eq!(finish, Finish::End);
    Ok(text)
}

#[test]
fn cancelled_prefill_and_reply_rollback_and_reset_releases_context() {
    let model = Model::parse(WEIGHTS).unwrap();
    let mut chat = Chat::new(&model).unwrap();
    let mut polls = 0;
    assert_eq!(
        chat.reply("Hi", 16, |_| {
            polls += 1;
            polls < 3
        }),
        Ok(Finish::Cancelled)
    );
    assert_eq!(reply(&mut chat, "Hi"), Ok(b"OK".to_vec()));

    assert_eq!(
        chat.reply("Hi", 16, |event| !matches!(event, Event::Piece(..))),
        Ok(Finish::Cancelled)
    );
    assert_eq!(reply(&mut chat, "Hi"), Ok(b"OK".to_vec()));
    assert_eq!(reply(&mut chat, "Hi"), Ok(b"OK".to_vec()));
    assert_eq!(reply(&mut chat, "Hi"), Err(Error::Context));
    chat.reset();
    assert_eq!(reply(&mut chat, "Hi"), Ok(b"OK".to_vec()));
}

#[test]
fn rejects_blank_and_non_ascii_without_consuming_context() {
    let model = Model::parse(WEIGHTS).unwrap();
    let mut chat = Chat::new(&model).unwrap();
    assert_eq!(reply(&mut chat, "  "), Err(Error::Token));
    assert_eq!(reply(&mut chat, "café"), Err(Error::Token));
    assert_eq!(reply(&mut chat, "Hi"), Ok(b"OK".to_vec()));
}

#[test]
fn malformed_tokenizer_payload_fails_when_used() {
    use bare_metal_llm_kernel::tokenizer::Tokenizer;

    let at = |offset| u64::from_le_bytes(WEIGHTS[offset..offset + 8].try_into().unwrap()) as usize;
    let mut bytes = WEIGHTS.to_vec();
    let bad_byte = at(88) + 4 * usize::from(b'A');
    bytes[bad_byte..bad_byte + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let bad_piece = at(96) + 4 * 6;
    bytes[bad_piece..bad_piece + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let model = Model::parse(&bytes).unwrap();
    let tokenizer = Tokenizer::new(&model).unwrap();
    assert_eq!(tokenizer.encode_ascii(b"A", &mut [0; 8]), Err(Error::Token));
    assert_eq!(tokenizer.piece(6), Err(Error::Bounds));
}
