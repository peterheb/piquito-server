//! The answers. piquito_json is piquito-c --json's document, piquito/1, byte
//! for byte (core/cli.c, json_doc), so that an answer here compares with
//! the CLI's (tests/api.rs holds it to libpiquito's tests/data/test.v2.json,
//! test.cohere-nano.json and the rest), and srt and vtt are piquito-c --srt's
//! and --vtt's: the same words, times, cues and characters. json, text and
//! verbose_json are OpenAI's. Their text is the transcript's sentences
//! (pk_sentences), the lines piquito-c prints, with a space between them;
//! verbose_json's segments are those sentences.
//!
//! Everything here works on words, a chunk's text and times as any model
//! gives them (pk_twords), never on tokens: a Cohere model's tokens have no
//! times of their own, and may be less than a character (docs/API-1.0.md).

use crate::ffi::{self, Chunk, Model, Opts, PkSeg, PkTok, Style, TWord, PK_CUE_PAUSE};
use serde_json::{json, Value};
use std::fmt::Write;

/// A word of a chunk: its text and times as pk_twords gives them, in
/// milliseconds of the recording; where the document and the subtitles end
/// it; and its tokens' ids
#[derive(Clone, Debug)]
pub struct Word {
    pub tw: TWord,
    /// Its end as piquito-c writes it (core/cli.c, word_ends): at its last
    /// token's, but no later than its chunk's, nor the next word's start,
    /// and no earlier than its own start
    pub wend: i64,
    pub ids: Vec<i32>,
}

impl Word {
    /// The word as the captions and the marks take it, ending at wend
    fn cap(&self) -> TWord {
        TWord {
            end: self.wend,
            said: self.wend,
            ..self.tw.clone()
        }
    }
}

/// A chunk as the answers need it
pub struct Heard {
    /// Its samples in the recording
    pub at: PkSeg,
    /// The last of the recording's chunks: its sentences run to the end
    pub last: bool,
    pub retried: i32,
    pub words: Vec<Word>,
    /// Its tokens, times in samples from at.start
    pub toks: Vec<PkTok>,
    /// Silero's speech segments that meet it, in the recording's samples
    pub speech: Vec<PkSeg>,
}

/// A sample of the recording in milliseconds, a half rounded up, as
/// pk_twords and piquito-c's ms_of reckon it
fn ms_of(sample: i64, rate: u32) -> i64 {
    let rate = rate as i64;
    (sample * 1000 + rate / 2) / rate
}

/// A chunk as piquito-c keeps it (core/cli.c, print_chunk): its words with
/// their times in the recording, and where each ends
pub fn heard(m: &Model, c: &Chunk) -> Heard {
    let h = &c.heard;
    let tw = h.twords(c.at.start, m.rate);
    let stop = c.at.end - c.at.start;
    let words = h
        .words
        .iter()
        .zip(tw)
        .enumerate()
        .map(|(k, (w, tw))| {
            let mut e = (w.end as i64).min(stop);
            if let Some(next) = h.words.get(k + 1) {
                e = e.min(next.start as i64);
            }
            let e = e.max(w.start as i64);
            let toks = (w.tok.max(0) as usize).min(h.toks.len())
                ..((w.tok + w.ntok).max(0) as usize).min(h.toks.len());
            Word {
                tw,
                wend: ms_of(c.at.start + e, m.rate),
                ids: h.toks[toks].iter().map(|t| t.id).collect(),
            }
        })
        .collect();
    Heard {
        at: c.at,
        last: c.i + 1 == c.n,
        retried: c.retried,
        words,
        toks: h.toks.clone(),
        speech: c.speech.clone(),
    }
}

/// A recording's transcript, its chunks in order
pub struct Transcript<'a> {
    pub model: &'a Model,
    pub fast: bool,
    /// The upload's name, as the document names its file
    pub file: String,
    /// Its length in the model's samples
    pub samples: usize,
    /// What it was transcribed with, as asked of the model
    pub opts: Opts,
    /// The language the request named: asked of a model that takes one
    /// (opts.ask), and the transcript's either way, as piquito-c --language
    /// is where it chose a model that is not told one
    pub language: Option<String>,
    pub chunks: Vec<Heard>,
}

impl Transcript<'_> {
    pub fn seconds(&self) -> f64 {
        self.samples as f64 / self.model.rate as f64
    }

    /// Its sentences, its chunks given in order. None if memory runs out
    pub fn sentences(&self) -> Option<Vec<Sentence>> {
        self.sentences_with(Sentences::new(self.model, self.language.as_deref()))
    }

    fn sentences_with(&self, mut s: Sentences) -> Option<Vec<Sentence>> {
        let mut out = Vec::new();
        for c in &self.chunks {
            out.extend(s.add(c)?);
        }
        out.extend(s.finish()?);
        Some(out)
    }

    /// Its sentences' texts, a space between them. None if memory runs out
    pub fn text(&self) -> Option<String> {
        Some(text_of(&self.sentences()?))
    }

    fn words(&self) -> impl Iterator<Item = &Word> {
        self.chunks.iter().flat_map(|c| c.words.iter())
    }

    /// Every word as the captions and the marks take it
    fn cap_words(&self) -> Vec<TWord> {
        self.words().map(Word::cap).collect()
    }

    /// Its language's two-letter code: the request's, the English model's,
    /// or what all its words say (pk_language_guess), None when they say
    /// too little (core/cli.c, file_language)
    pub fn language(&self) -> Option<String> {
        if let Some(l) = &self.language {
            return Some(l.clone());
        }
        if self.model.english {
            return Some("en".into());
        }
        ffi::language_guess(&self.cap_words())
    }
}

/// A sentence: its words, and its text
pub struct Sentence {
    pub words: Vec<Word>,
    pub text: String,
}

/// Sentences' texts, a space between them
pub fn text_of(sentences: &[Sentence]) -> String {
    let texts: Vec<&str> = sentences.iter().map(|s| s.text.as_str()).collect();
    texts.join(" ")
}

/// Words' texts as one, a space between two but where the second is glued
/// to the first or either has none (core/cli.c, tail_text)
fn joined<'a>(words: impl Iterator<Item = &'a TWord>) -> String {
    let mut s = String::new();
    for w in words {
        let t = w.str();
        if !s.is_empty() && !t.is_empty() && !w.glued {
            s.push(' ');
        }
        s.push_str(&t);
    }
    s
}

/// A recording's sentences as its chunks come, as piquito-c prints them
/// (core/cli.c, print_sentences). A sentence that runs on into the next
/// chunk waits for it. The language is the request's, the English
/// model's, or what the words so far say once they say it.
pub struct Sentences {
    lang: Option<String>,
    /// The words so far, while the language is not known
    seen: Vec<TWord>,
    /// The words in no sentence yet
    tail: Vec<Word>,
    /// A sentence with no text is one too: the document's, where the
    /// lines piquito-c prints leave it out
    empty: bool,
}

impl Sentences {
    pub fn new(m: &Model, language: Option<&str>) -> Sentences {
        Sentences {
            lang: language
                .map(String::from)
                .or_else(|| m.english.then(|| "en".to_string())),
            seen: Vec::new(),
            tail: Vec::new(),
            empty: false,
        }
    }

    /// The sentences that end in a chunk, all of them in the last. None if
    /// memory runs out
    pub fn add(&mut self, c: &Heard) -> Option<Vec<Sentence>> {
        self.tail.extend_from_slice(&c.words);
        if self.lang.is_none() && !c.words.is_empty() {
            self.seen.extend(c.words.iter().map(|w| w.tw.clone()));
            self.lang = ffi::language_guess(&self.seen);
        }
        self.take(c.last)
    }

    /// The sentences the recording's end ends, of words a last chunk did
    /// not have. None if memory runs out
    pub fn finish(&mut self) -> Option<Vec<Sentence>> {
        self.take(true)
    }

    fn take(&mut self, done: bool) -> Option<Vec<Sentence>> {
        if self.tail.is_empty() {
            return Some(Vec::new());
        }
        let all: Vec<TWord> = self.tail.iter().map(|w| w.tw.clone()).collect();
        let found = ffi::sentences(&all, self.lang.as_deref(), done)?;
        let mut out = Vec::new();
        for s in &found {
            let r = s.first as usize..(s.first + s.n) as usize;
            let text = joined(all[r.clone()].iter());
            if self.empty || !text.is_empty() {
                out.push(Sentence {
                    words: self.tail[r].to_vec(),
                    text,
                });
            }
        }
        if let Some(s) = found.last() {
            self.tail.drain(..(s.first + s.n) as usize);
        }
        Some(out)
    }
}

/// piquito-c's sb_str: '"', '\' and the control characters JSON names
/// escaped by name, the other control characters as \u00XX, the rest as it
/// is
fn json_str(s: &mut String, t: &str) {
    s.push('"');
    for ch in t.chars() {
        match ch {
            '"' | '\\' => {
                s.push('\\');
                s.push(ch);
            }
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{8}' => s.push_str("\\b"),
            '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

/// piquito-c's sb_time: seconds to the millisecond, in the fewest digits
/// that read back the same ("60", "0.5", "21.793")
fn time(s: &mut String, x: f64) {
    let mut ms = (x * 1000.0).round() as i64;
    if ms < 0 {
        s.push('-');
        ms = -ms;
    }
    let _ = write!(s, "{}", ms / 1000);
    if ms % 1000 != 0 {
        let d = format!(".{:03}", ms % 1000);
        s.push_str(d.trim_end_matches('0'));
    }
}

/// Milliseconds as sb_time writes their seconds
fn time_ms(s: &mut String, ms: i64) {
    time(s, ms as f64 / 1000.0);
}

/// A recording's end in milliseconds, which no cue may pass, as piquito-c
/// rounds it
fn media_end(t: &Transcript) -> i64 {
    (t.seconds() * 1000.0).round() as i64
}

/// Whether bytes are whole characters of UTF-8, as a piece of text is and
/// a byte piece of a character's later bytes is not (core/cli.c,
/// utf8_whole, whose test this is: lead bytes and continuations alone)
fn utf8_whole(s: &[u8]) -> bool {
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        let k = if c < 0x80 {
            1
        } else if c & 0xE0 == 0xC0 {
            2
        } else if c & 0xF0 == 0xE0 {
            3
        } else if c & 0xF8 == 0xF0 {
            4
        } else {
            0
        };
        if k == 0 || k > s.len() - i {
            return false;
        }
        if s[i + 1..i + k].iter().any(|&b| b & 0xC0 != 0x80) {
            return false;
        }
        i += k;
    }
    true
}

/// A token's piece as the document writes it: "piece", its text cut at 255
/// bytes, or where it is no text alone (a byte of a character), "bytes",
/// its first 127 in hex (core/cli.c, json_doc)
fn piece(s: &mut String, p: &[u8]) {
    if utf8_whole(p) {
        let cut = &p[..p.len().min(255)];
        let cut = &cut[..cut.iter().position(|&b| b == 0).unwrap_or(cut.len())];
        s.push_str("\"piece\": ");
        json_str(s, &String::from_utf8_lossy(cut));
    } else {
        let hex: String = p.iter().take(127).map(|b| format!("{b:02x}")).collect();
        s.push_str("\"bytes\": ");
        json_str(s, &hex);
    }
}

/// The document's "asked": every option that shaped the transcript, as it
/// was in force, null where the model was left to itself (core/cli.c,
/// json_asked)
fn asked(s: &mut String, o: &Opts, fast: bool) {
    s.push_str("\"asked\": {\"language\": ");
    match &o.ask.language {
        Some(l) => json_str(s, l),
        None => s.push_str("null"),
    }
    s.push_str(", \"style\": ");
    s.push_str(match o.ask.style {
        Style::Default => "null",
        Style::Verbatim => "\"verbatim\"",
        Style::Clean => "\"clean\"",
    });
    s.push_str(", \"context\": null, \"max_chunk\": ");
    time(s, o.max_chunk_s);
    let _ = write!(
        s,
        ", \"retry\": {}, \"context_cut\": {}, \"fast\": {}}}",
        o.retry, o.context, fast
    );
}

/// piquito-c --json of one file (core/cli.c, json_doc), the document
/// piquito/1 (libpiquito's docs/API-1.0.md): the engine and the model that
/// made it, with its file's digest; the file and its length; what was
/// asked; the words' language; how fine the times are; the sentences, each
/// with its words; the subtitles' cues, each with its lines; the marks,
/// where the model likely failed; and the chunks the recording was cut
/// into, each with its tokens. None if memory runs out.
pub fn piquito_json(t: &Transcript) -> Option<String> {
    let m = t.model;
    let lang = t.language();
    let mut s = String::from("{\n  \"format\": \"piquito/1\",\n  \"engine\": {\"version\": ");
    json_str(&mut s, &ffi::version());
    s.push_str("},\n  \"models\": {\"recognizer\": {\"name\": ");
    json_str(&mut s, &m.name);
    s.push_str(", \"id\": ");
    json_str(&mut s, &m.caps.id);
    s.push_str(", \"family\": ");
    json_str(&mut s, &m.caps.family);
    s.push_str("}},\n  \"file\": ");
    json_str(&mut s, &t.file);
    s.push_str(",\n  \"duration\": ");
    time(&mut s, t.seconds());
    s.push_str(",\n  ");
    asked(&mut s, &t.opts, t.fast);
    s.push_str(",\n  \"language\": ");
    match &lang {
        Some(l) => json_str(&mut s, l),
        None => s.push_str("null"),
    }
    // what every time is a multiple of, and whose they are
    s.push_str(",\n  \"times\": {\"step\": ");
    time(&mut s, m.caps.time_step_s);
    s.push_str(", \"from\": ");
    s.push_str(if m.caps.word_times {
        "\"recognizer\"}"
    } else {
        "null}"
    });

    let mut all = Sentences::new(m, t.language.as_deref());
    all.empty = true;
    let sentences = t.sentences_with(all)?;
    s.push_str(",\n  \"segments\": [");
    for (k, sent) in sentences.iter().enumerate() {
        s.push_str(if k > 0 { ",\n" } else { "\n" });
        let w = &sent.words;
        s.push_str("    {\"start\": ");
        time_ms(&mut s, w.first().map_or(0, |w| w.tw.start));
        s.push_str(", \"end\": ");
        time_ms(&mut s, w.last().map_or(0, |w| w.wend));
        s.push_str(", \"text\": ");
        json_str(&mut s, &sent.text);
        s.push_str(", \"words\": [\n");
        for (i, w) in w.iter().enumerate() {
            s.push_str(if i > 0 { ",\n" } else { "" });
            s.push_str("      {\"word\": ");
            json_str(&mut s, &w.tw.str());
            s.push_str(", \"start\": ");
            time_ms(&mut s, w.tw.start);
            s.push_str(", \"end\": ");
            time_ms(&mut s, w.wend);
            s.push('}');
        }
        s.push_str("\n    ]}");
    }
    s.push_str(if sentences.is_empty() { "]" } else { "\n  ]" });

    let words = t.cap_words();
    let cues = ffi::captions(&words, lang.as_deref(), media_end(t))?;
    s.push_str(",\n  \"captions\": [");
    for (k, cue) in cues.iter().enumerate() {
        s.push_str(if k > 0 { ",\n" } else { "\n" });
        s.push_str("    {\"start\": ");
        time_ms(&mut s, cue.start);
        s.push_str(", \"end\": ");
        time_ms(&mut s, cue.end);
        s.push_str(", \"lines\": [");
        for (n, line) in lines(&words, cue).iter().enumerate() {
            s.push_str(if n > 0 { ", " } else { "" });
            json_str(&mut s, line);
        }
        s.push_str("]}");
    }
    s.push_str(if cues.is_empty() { "]" } else { "\n  ]" });

    // the speech of every chunk, a segment that meets two of them once
    let mut speech: Vec<PkSeg> = Vec::new();
    for sg in t.chunks.iter().flat_map(|c| &c.speech) {
        if speech.last().is_none_or(|last| sg.start >= last.end) {
            speech.push(*sg);
        }
    }
    let marks = ffi::marks(&words, &speech, m.rate, lang.as_deref())?;
    s.push_str(",\n  \"marks\": [");
    for (i, mk) in marks.iter().enumerate() {
        s.push_str(if i > 0 {
            ",\n    {\"start\": "
        } else {
            "\n    {\"start\": "
        });
        time_ms(&mut s, mk.start);
        s.push_str(", \"end\": ");
        time_ms(&mut s, mk.end);
        s.push_str(", \"kinds\": [");
        let kinds: Vec<&str> = ["\"gap\"", "\"sparse\"", "\"loop\""]
            .iter()
            .enumerate()
            .filter(|(k, _)| mk.kinds & (1 << k) != 0)
            .map(|(_, name)| *name)
            .collect();
        s.push_str(&kinds.join(", "));
        s.push_str("], \"unheard\": ");
        time_ms(&mut s, mk.unheard);
        s.push('}');
    }
    s.push_str(if marks.is_empty() { "]" } else { "\n  ]" });

    let rate = m.rate as f64;
    let mut first_word = 0;
    for (k, c) in t.chunks.iter().enumerate() {
        s.push_str(if k > 0 { ",\n" } else { ",\n  \"chunks\": [\n" });
        let end = c.at.end as f64 / rate;
        s.push_str("    {\"start\": ");
        time(&mut s, c.at.start as f64 / rate);
        s.push_str(", \"end\": ");
        time(&mut s, end);
        s.push_str(", \"gap\": "); // the silence to the next
        match t.chunks.get(k + 1) {
            Some(next) => time(&mut s, next.at.start as f64 / rate - end),
            None => s.push_str("null"),
        }
        let _ = write!(
            s,
            ", \"first_word\": {first_word}, \"words\": {}",
            c.words.len()
        );
        first_word += c.words.len();
        if c.retried != 0 {
            let _ = write!(s, ", \"retried\": {}", c.retried);
        }
        s.push_str(", \"tokens\": [");
        for (i, tk) in c.toks.iter().enumerate() {
            s.push_str(if i > 0 { ", " } else { "" });
            let _ = write!(s, "{{\"id\": {}, ", tk.id);
            piece(&mut s, &m.piece(tk.id));
            s.push_str(", \"start\": ");
            time_ms(&mut s, ms_of(c.at.start + tk.start as i64, m.rate));
            s.push_str(", \"end\": ");
            time_ms(&mut s, ms_of(c.at.start + tk.end as i64, m.rate));
            s.push('}');
        }
        s.push_str("]}");
    }
    if !t.chunks.is_empty() {
        s.push_str("\n  ]");
    }
    s.push_str("\n}\n");
    Some(s)
}

/// A cue's lines, as the SRT has them: its words, a space before each that
/// is not glued, the second line from line2, and an ellipsis after a cue
/// cut at a pause in mid-sentence
fn lines(words: &[TWord], cue: &ffi::PkCue) -> Vec<String> {
    let mut out = vec![String::new()];
    for i in cue.first..cue.first + cue.n {
        let w = &words[i as usize];
        if i > cue.first && i == cue.line2 {
            out.push(String::new());
        } else if i > cue.first && !w.glued {
            out.last_mut().unwrap().push(' ');
        }
        out.last_mut().unwrap().push_str(&w.str());
    }
    if cue.flags & PK_CUE_PAUSE != 0 {
        out.last_mut().unwrap().push('\u{2026}');
    }
    out
}

fn sub_time(s: &mut String, ms: i64, sep: char) {
    let _ = write!(
        s,
        "{:02}:{:02}:{:02}{sep}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    );
}

/// piquito-c --srt or --vtt: pk_captions' cues of every word. None if
/// memory runs out.
pub fn subtitles(t: &Transcript, vtt: bool) -> Option<String> {
    let words = t.cap_words();
    let cues = ffi::captions(&words, t.language().as_deref(), media_end(t))?;
    let sep = if vtt { '.' } else { ',' };
    let mut s = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (k, cue) in cues.iter().enumerate() {
        let _ = writeln!(s, "{}", k + 1);
        sub_time(&mut s, cue.start, sep);
        s.push_str(" --> ");
        sub_time(&mut s, cue.end, sep);
        s.push('\n');
        let text = lines(&words, cue).join("\n");
        if vtt {
            // WebVTT reads & < > as markup
            s.push_str(
                &text
                    .replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('>', "&gt;"),
            );
        } else {
            s.push_str(&text);
        }
        s.push_str("\n\n");
    }
    Some(s)
}

/// OpenAI's json. None if memory runs out
pub fn json(t: &Transcript) -> Option<Value> {
    Some(json!({ "text": t.text()? }))
}

/// The English names OpenAI's verbose_json gives the languages: Whisper's,
/// for every language a model here writes
fn language_name(code: &str) -> &str {
    match code {
        "ar" => "arabic",
        "bg" => "bulgarian",
        "cs" => "czech",
        "da" => "danish",
        "de" => "german",
        "el" => "greek",
        "en" => "english",
        "es" => "spanish",
        "et" => "estonian",
        "fi" => "finnish",
        "fr" => "french",
        "hr" => "croatian",
        "hu" => "hungarian",
        "it" => "italian",
        "ja" => "japanese",
        "ko" => "korean",
        "lt" => "lithuanian",
        "lv" => "latvian",
        "mt" => "maltese",
        "nl" => "dutch",
        "pl" => "polish",
        "pt" => "portuguese",
        "ro" => "romanian",
        "ru" => "russian",
        "sk" => "slovak",
        "sl" => "slovenian",
        "sv" => "swedish",
        "uk" => "ukrainian",
        "vi" => "vietnamese",
        "zh" => "chinese",
        other => other,
    }
}

/// x to so many decimal places, as a JSON number prints it
fn round(x: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (x * k).round() / k
}

/// OpenAI's verbose_json: segments (the sentences), words, or both, as
/// timestamp_granularities asks. A segment's times are its first word's
/// start and its last word's end, as piquito_json's are, and its tokens its
/// words'. The fields a model here has no counterpart for (Whisper's
/// avg_logprob, compression_ratio, no_speech_prob, seek, temperature) are
/// left out, not made up. None if memory runs out.
pub fn verbose_json(t: &Transcript, segments: bool, words: bool) -> Option<Value> {
    let language = t.language();
    let sentences = t.sentences()?;
    let mut v = json!({
        "task": "transcribe",
        "language": language.as_ref().map(|l| language_name(l).to_string()),
        "duration": round(t.seconds(), 3),
        "text": text_of(&sentences),
    });
    let seconds = |ms: i64| round(ms as f64 / 1000.0, 3);
    if segments {
        let segs: Vec<Value> = sentences
            .iter()
            .enumerate()
            .map(|(id, s)| {
                let w = &s.words;
                json!({
                    "id": id,
                    "start": seconds(w.first().map_or(0, |w| w.tw.start)),
                    "end": seconds(w.last().map_or(0, |w| w.wend)),
                    "text": s.text,
                    "tokens": w.iter().flat_map(|w| w.ids.iter().copied()).collect::<Vec<_>>(),
                })
            })
            .collect();
        v["segments"] = Value::Array(segs);
    }
    if words {
        let ws: Vec<Value> = t
            .words()
            .map(|w| json!({ "word": w.tw.str(), "start": seconds(w.tw.start), "end": seconds(w.wend) }))
            .collect();
        v["words"] = Value::Array(ws);
    }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// time is piquito-c's sb_time: llround of the milliseconds, a half
    /// away from zero, and no zero left at the end
    #[test]
    fn time_is_piquito_cs() {
        let of = |x: f64| {
            let mut s = String::new();
            time(&mut s, x);
            s
        };
        assert_eq!(of(60.0), "60");
        assert_eq!(of(0.5), "0.5");
        assert_eq!(of(21.793), "21.793");
        assert_eq!(of(2.0004), "2");
        assert_eq!(of(0.0625), "0.063"); // a tie, exact in binary: up
        assert_eq!(of(1.9996), "2");
        assert_eq!(of(0.01), "0.01");
        assert_eq!(of(-0.25), "-0.25");
        assert_eq!(of(0.0), "0");
    }

    #[test]
    fn json_str_is_piquito_cs() {
        let mut s = String::new();
        json_str(&mut s, "a\"b\\c\n\t\u{1}\u{7f}é…");
        assert_eq!(s, "\"a\\\"b\\\\c\\n\\t\\u0001\u{7f}é…\"");
    }

    /// A piece that is whole characters is text; a byte of a kana's three
    /// (a Cohere model's 0xE3) is bytes, in hex
    #[test]
    fn a_piece_is_text_or_bytes_as_piquito_c_writes_it() {
        let of = |p: &[u8]| {
            let mut s = String::new();
            piece(&mut s, p);
            s
        };
        assert_eq!(of("\u{2581}the".as_bytes()), "\"piece\": \"\u{2581}the\"");
        assert_eq!(of("の".as_bytes()), "\"piece\": \"の\"");
        assert_eq!(of(&[0xE3]), "\"bytes\": \"e3\"");
        assert_eq!(of(&[0x81, 0xAE]), "\"bytes\": \"81ae\"");
    }

    #[test]
    fn ms_are_pk_twords() {
        assert_eq!(ms_of(1280, 16000), 80);
        assert_eq!(ms_of(8, 16000), 1); // 0.5 ms: a half up
        assert_eq!(ms_of(7, 16000), 0);
    }
}
